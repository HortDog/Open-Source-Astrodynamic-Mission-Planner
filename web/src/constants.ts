// Physical constants mirrored from the backend (`oamp.bodies`,
// `oamp.dynamics.cr3bp`) plus a small palette of phase colours used by the
// trajectory renderer.

export const MU_EARTH = 3.986004418e14;
export const R_EARTH = 6_378_137;
export const R0 = 7_000_000;
export const INCLINATION_DEG = 51.6;

export type BodyName = "EARTH" | "MOON";

export type BodyConstants = {
  mu: number;
  radius: number;        // equatorial
  polar_radius: number;  // along the spin axis
  default_alt_m: number;
  label: string;
};

/** Body constants table for the central-body selector. Mirrors the canonical
 *  values in `backend/oamp/bodies.py` — used to seed the editor IC defaults
 *  and to render the body as an oblate spheroid where appropriate. */
export const BODY: Record<BodyName, BodyConstants> = {
  EARTH: {
    mu: 3.986004418e14,
    radius: 6_378_137,
    polar_radius: 6_356_752.314,  // WGS-84, 1/f = 298.257_223_563
    default_alt_m: 622_000,
    label: "Earth",
  },
  MOON: {
    mu: 4.9048695e12,
    radius: 1_737_400,
    polar_radius: 1_736_000,      // IAU 2009 — 1/f ~ 1240.6
    default_alt_m: 100_000,
    label: "Moon",
  },
};

// Earth--Moon system constants used by the EM_SYNODIC view-frame transform.
// Mirror of backend `oamp.dynamics.cr3bp.EM_MU` / `EM_LENGTH_M` / `EM_MEAN_MOTION_RAD_S`.
export const EM_MU_FRONTEND = BODY.MOON.mu / (BODY.EARTH.mu + BODY.MOON.mu);
export const EM_LENGTH_M = 384_400_000;
// Non-dim CR3BP time has units of 1/n (mean motion). For the Earth--Moon
// system n ~ 2.66e-6 rad/s, so one non-dim unit ~ 375 700 s ~ 4.35 days.
// Multiply non-dim t by EM_TIME_UNIT_S to get SI seconds before feeding it to
// the scrubber / playback engine.
export const EM_MEAN_MOTION_RAD_S = 2.661699e-6;
export const EM_TIME_UNIT_S = 1 / EM_MEAN_MOTION_RAD_S;

// Phase colours (phosphor palette + accents for distinct transfer phases).
export const C_DEPART:   [number, number, number] = [0.20, 1.00, 0.30]; // bright phosphor — initial orbit
export const C_TRANSFER: [number, number, number] = [1.00, 0.70, 0.10]; // amber — transfer arc
export const C_ARRIVE:   [number, number, number] = [0.30, 0.70, 1.00]; // cyan — destination orbit
export const C_BURN:     [number, number, number] = [1.00, 0.18, 0.08]; // phosphor red — finite burn
