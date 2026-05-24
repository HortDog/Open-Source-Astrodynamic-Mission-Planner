// Spaceport launch-site library and helpers for "launch from spaceport" IC
// form.  Each port is fixed in ECEF (lat, lon, alt); the helpers below
// produce a J2000 (Earth-centric inertial) initial state at the given epoch
// that the canonical editor pipeline can propagate.

import type { Vec3 } from "./api";
import { ecefToJ2000 } from "./kepler";
import { gmstFromTdb } from "./render/gmst";

export type Spaceport = {
  id: string;
  name: string;
  lat_deg: number;       // geodetic
  lon_deg: number;       // east-positive
  altitude_m: number;
  country: string;
  inclinations_deg: [number, number];   // typical launchable azimuth range
};

export const SPACEPORTS: readonly Spaceport[] = [
  { id: "ksc-39a",   name: "Kennedy LC-39A",     lat_deg:  28.6082, lon_deg:  -80.6041, altitude_m:    3, country: "USA",            inclinations_deg: [28.5, 57] },
  { id: "vafb-4e",   name: "Vandenberg SLC-4E",  lat_deg:  34.6321, lon_deg: -120.6106, altitude_m:  100, country: "USA",            inclinations_deg: [56, 145] },
  { id: "baikonur",  name: "Baikonur LC-1",      lat_deg:  45.9650, lon_deg:   63.3050, altitude_m:   90, country: "Kazakhstan",     inclinations_deg: [46, 99] },
  { id: "kourou",    name: "Kourou ELA-3",       lat_deg:   5.2390, lon_deg:  -52.7686, altitude_m:    8, country: "French Guiana",  inclinations_deg: [5.2, 100.5] },
  { id: "tanegashima", name: "Tanegashima",      lat_deg:  30.4011, lon_deg:  130.9686, altitude_m:    0, country: "Japan",          inclinations_deg: [27, 99] },
  { id: "wenchang",  name: "Wenchang LC-1",      lat_deg:  19.6140, lon_deg:  110.9510, altitude_m:    0, country: "China",          inclinations_deg: [19, 100] },
  { id: "sriharikota", name: "Sriharikota SHAR", lat_deg:  13.7330, lon_deg:   80.2350, altitude_m:    0, country: "India",          inclinations_deg: [10, 99] },
  { id: "plesetsk",  name: "Plesetsk 43/4",      lat_deg:  62.9270, lon_deg:   40.5740, altitude_m:  100, country: "Russia",         inclinations_deg: [63, 99] },
  { id: "wallops",   name: "Wallops LP-0A",      lat_deg:  37.8333, lon_deg:  -75.4880, altitude_m:    0, country: "USA",            inclinations_deg: [38, 60] },
  { id: "mahia",     name: "Rocket Lab LC-1",    lat_deg: -39.2620, lon_deg:  177.8650, altitude_m:    0, country: "New Zealand",    inclinations_deg: [39, 60] },
] as const;

export function findSpaceport(id: string): Spaceport | undefined {
  return SPACEPORTS.find((s) => s.id === id);
}

// WGS-84 ellipsoid for the geodetic -> ECEF conversion.  We don't need
// centimetre-level accuracy for launch planning -- the propagator's drag /
// atmosphere model itself is the dominant error -- but the oblate-spheroid
// model is cheap and gets the launch site within a few metres of truth.
const WGS84_A = 6_378_137.0;
const WGS84_F = 1 / 298.257_223_563;
const WGS84_E2 = WGS84_F * (2 - WGS84_F);

/** Convert geodetic (lat, lon, alt) to ECEF position in meters (WGS-84). */
export function geodeticToEcef(
  lat_deg: number,
  lon_deg: number,
  alt_m: number,
): Vec3 {
  const lat = lat_deg * Math.PI / 180;
  const lon = lon_deg * Math.PI / 180;
  const sinLat = Math.sin(lat), cosLat = Math.cos(lat);
  const N = WGS84_A / Math.sqrt(1 - WGS84_E2 * sinLat * sinLat);
  return [
    (N + alt_m) * cosLat * Math.cos(lon),
    (N + alt_m) * cosLat * Math.sin(lon),
    (N * (1 - WGS84_E2) + alt_m) * sinLat,
  ];
}

/** Produce the ECEF velocity for a vehicle sitting on the launch pad.
 *  The Earth-fixed velocity is zero (the pad is stationary in ECEF); the
 *  J2000 inertial velocity that comes out of ecefToJ2000 carries the
 *  Earth-rotation contribution = omega_E * r_eq. */
export function spaceportEcefVelocity(): Vec3 {
  return [0, 0, 0];
}

/** Compute a launch-azimuth-aligned local-horizontal velocity unit vector
 *  in ECEF.  Azimuth is measured clockwise from local North.  Use this to
 *  give the vehicle an initial launch-direction velocity at the pad. */
export function azimuthToEcefHorizontal(
  lat_deg: number,
  lon_deg: number,
  azimuth_deg: number,
): Vec3 {
  const lat = lat_deg * Math.PI / 180;
  const lon = lon_deg * Math.PI / 180;
  const az = azimuth_deg * Math.PI / 180;
  const sinLat = Math.sin(lat), cosLat = Math.cos(lat);
  const sinLon = Math.sin(lon), cosLon = Math.cos(lon);
  // Local ENU basis (East, North, Up).
  const east:  Vec3 = [-sinLon, cosLon, 0];
  const north: Vec3 = [-sinLat * cosLon, -sinLat * sinLon, cosLat];
  // Horizontal direction: east * sin(az) + north * cos(az).
  const sA = Math.sin(az), cA = Math.cos(az);
  return [
    east[0] * sA + north[0] * cA,
    east[1] * sA + north[1] * cA,
    east[2] * sA + north[2] * cA,
  ];
}

/** Build the J2000 initial state for a vehicle sitting on a spaceport pad
 *  at the given epoch.  Optional `azimuth_deg + speed_m_s` gives the pad an
 *  initial launch-direction velocity in the local horizontal plane (still
 *  expressed in ECEF before rotation to J2000). */
export function spaceportInitialState(
  port: Spaceport,
  t0_tdb: number,
  opts?: { azimuth_deg?: number; speed_m_s?: number },
): { r: Vec3; v: Vec3 } {
  const r_ecef = geodeticToEcef(port.lat_deg, port.lon_deg, port.altitude_m);
  let v_ecef: Vec3 = [0, 0, 0];
  if (opts && opts.azimuth_deg !== undefined && opts.speed_m_s) {
    const hat = azimuthToEcefHorizontal(port.lat_deg, port.lon_deg, opts.azimuth_deg);
    v_ecef = [hat[0] * opts.speed_m_s, hat[1] * opts.speed_m_s, hat[2] * opts.speed_m_s];
  }
  const gmst = gmstFromTdb(t0_tdb);
  return ecefToJ2000(r_ecef, v_ecef, gmst);
}
