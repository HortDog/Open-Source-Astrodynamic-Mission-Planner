"""Open-loop launch simulator.

A 3D ascent with site-aware initial conditions:

- pad placed at a (lat, lon, alt) on a WGS-84 oblate Earth
- vehicle starts at rest in ECEF (i.e. carrying Earth's surface spin in
  J2000 -- the +465 m/s eastward boost at the equator is real, not a
  budgeted line item) UNLESS ``use_earth_rotation=False``, in which case
  the J2000 velocity is zeroed (legacy non-rotating model)
- thrust direction at every step lives in the plane spanned by the pad's
  local vertical and the launch-azimuth horizontal direction
- pre-programmed pitch schedule: vertical until ``pitch_start_alt_m``,
  then linearly ramping toward ``pitch_target_deg`` (from local vertical)
  by the time we reach ``pitch_target_alt_m``
- exponential atmosphere rho(h) = rho_0 exp(-h / H) (Earth co-rotation
  baked into v_rel = v_inertial - omega_E x r)
- constant thrust at constant Isp until propellant exhausted

After burnout we coast to apoapsis, apply an instantaneous Delta-v to
circularize, and propagate one full orbit so the demo shows ascent ->
coast -> insertion -> orbit in a single trajectory.

Output is a J2000 (Earth-centric inertial) trajectory at the launch epoch
-- so the result drops straight into the rest of the OAMP pipeline.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, Field
from scipy.integrate import solve_ivp

from oamp.bodies import EARTH
from oamp.frames import EARTH_OMEGA_VEC, ecef_to_j2000, gmst_from_tdb

# Earth atmosphere — crude exponential model; good enough through ~80 km.
RHO_0 = 1.225  # kg/m^3 sea-level
SCALE_HEIGHT = 8500  # m
G0 = 9.80665  # standard gravity, used for Isp -> exhaust velocity


class Vehicle(BaseModel):
    dry_mass_kg: float
    prop_mass_kg: float
    thrust_n: float
    isp_s: float
    drag_area_m2: float = 10.0
    drag_cd: float = 0.30


# WGS-84 oblate-spheroid constants -- mirrors `web/src/spaceports.ts`.
_WGS84_A = 6_378_137.0
_WGS84_F = 1.0 / 298.257_223_563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    """WGS-84 geodetic -> ECEF position (m).  Mirror of the front-end helper."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    N = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    return np.array([
        (N + alt_m) * math.cos(lat) * math.cos(lon),
        (N + alt_m) * math.cos(lat) * math.sin(lon),
        (N * (1.0 - _WGS84_E2) + alt_m) * sin_lat,
    ])


class LaunchSite(BaseModel):
    """Spaceport / launch pad in WGS-84 geodetic coordinates."""

    id: str = "kennedy-39a"
    name: str = "Kennedy LC-39A"
    lat_deg: float = 28.6082
    lon_deg: float = -80.6041
    altitude_m: float = 3.0


# Built-in spaceport catalogue.  Mirror of `web/src/spaceports.ts` so picks
# from the front-end dropdown resolve to the same coordinates on the server.
SPACEPORTS: dict[str, LaunchSite] = {
    "ksc-39a":     LaunchSite(id="ksc-39a",     name="Kennedy LC-39A",     lat_deg= 28.6082, lon_deg= -80.6041, altitude_m=  3),
    "vafb-4e":     LaunchSite(id="vafb-4e",     name="Vandenberg SLC-4E",  lat_deg= 34.6321, lon_deg=-120.6106, altitude_m=100),
    "baikonur":    LaunchSite(id="baikonur",    name="Baikonur LC-1",      lat_deg= 45.9650, lon_deg=  63.3050, altitude_m= 90),
    "kourou":      LaunchSite(id="kourou",      name="Kourou ELA-3",       lat_deg=  5.2390, lon_deg= -52.7686, altitude_m=  8),
    "tanegashima": LaunchSite(id="tanegashima", name="Tanegashima",        lat_deg= 30.4011, lon_deg= 130.9686, altitude_m=  0),
    "wenchang":    LaunchSite(id="wenchang",    name="Wenchang LC-1",      lat_deg= 19.6140, lon_deg= 110.9510, altitude_m=  0),
    "sriharikota": LaunchSite(id="sriharikota", name="Sriharikota SHAR",   lat_deg= 13.7330, lon_deg=  80.2350, altitude_m=  0),
    "plesetsk":    LaunchSite(id="plesetsk",    name="Plesetsk 43/4",      lat_deg= 62.9270, lon_deg=  40.5740, altitude_m=100),
    "wallops":     LaunchSite(id="wallops",     name="Wallops LP-0A",      lat_deg= 37.8333, lon_deg= -75.4880, altitude_m=  0),
    "mahia":       LaunchSite(id="mahia",       name="Rocket Lab LC-1",    lat_deg=-39.2620, lon_deg= 177.8650, altitude_m=  0),
}


class LaunchConfig(BaseModel):
    vehicle: Vehicle
    # Where to launch from.  Defaults to KSC LC-39A.  Pass `site_id` (e.g.
    # "ksc-39a") to use a built-in spaceport without supplying the lat/lon
    # explicitly; if both are present, `site_id` wins.
    site: LaunchSite = LaunchSite()
    site_id: str | None = None
    # Launch azimuth, clockwise from local North.  90 = due East
    # (maximises Earth-rotation assist).  Default = due East from KSC.
    azimuth_deg: float = 90.0
    # When True (default) the pad sits at rest in ECEF and the resulting
    # J2000 IC carries Earth's surface-spin velocity (+465 m/s at the
    # equator).  Set False to recover the legacy non-rotating model.
    use_earth_rotation: bool = True
    # Launch epoch -- determines the J2000 orientation of the ECEF
    # axes via GMST.  Defaults to 0 (== J2000.0 TDB).
    t0_tdb: float = 0.0
    # Below pitch_start_alt_m, thrust is purely vertical. Between that and
    # pitch_target_alt_m, thrust pitches linearly from 0 to pitch_target_deg
    # (measured from local vertical), in the launch-azimuth direction.
    pitch_start_alt_m: float = 1500.0
    pitch_target_alt_m: float = 100_000.0
    pitch_target_deg: float = 88.0
    coast_after_burnout_s: float = 200.0
    # Output sampling density -- bumped from 200 minimum so the resulting
    # trajectory is dense enough for high-res playback.
    min_samples: int = Field(default=800, ge=200, le=20_000)


class LaunchResult(BaseModel):
    t: list[float]
    states: list[list[float]]  # [x, y, z, vx, vy, vz, mass] per row
    burnout_index: int  # index in t/states where main engine cut off
    circularization_index: int  # index where the apoapsis Δv was applied
    burnout_time_s: float
    circularization_dv_m_s: float
    final_apoapsis_km: float
    final_periapsis_km: float
    final_speed_m_s: float


def _atmospheric_density(altitude_m: float) -> float:
    if altitude_m < 0:
        return RHO_0
    if altitude_m > 1.5e5:
        return 0.0
    return RHO_0 * math.exp(-altitude_m / SCALE_HEIGHT)


def _orbit_apsides(r_vec: np.ndarray, v_vec: np.ndarray, mu: float) -> tuple[float, float]:
    """Return (apoapsis, periapsis) in m from a Cartesian state."""
    r = float(np.linalg.norm(r_vec))
    v2 = float(np.dot(v_vec, v_vec))
    energy = 0.5 * v2 - mu / r
    if energy >= 0:
        return float("inf"), float("inf")
    a = -mu / (2 * energy)
    h_vec = np.cross(r_vec, v_vec)
    e_vec = np.cross(v_vec, h_vec) / mu - r_vec / r
    e = float(np.linalg.norm(e_vec))
    return a * (1 + e), a * (1 - e)


def _kepler_rhs(_t: float, y: np.ndarray, mu: float) -> np.ndarray:
    r = y[:3]
    v = y[3:6]
    r_norm = float(np.linalg.norm(r))
    a = -mu * r / r_norm**3
    return np.concatenate((v, a, [0.0]))  # mass constant during coast


def _time_to_apoapsis(r_vec: np.ndarray, v_vec: np.ndarray, mu: float) -> float:
    """Closed-form time from current state to apoapsis on the bound orbit."""
    r = float(np.linalg.norm(r_vec))
    v2 = float(np.dot(v_vec, v_vec))
    energy = 0.5 * v2 - mu / r
    if energy >= 0:
        return math.inf
    a = -mu / (2 * energy)
    h_vec = np.cross(r_vec, v_vec)
    e_vec = np.cross(v_vec, h_vec) / mu - r_vec / r
    e = float(np.linalg.norm(e_vec))
    if e < 1e-9:
        return 0.0  # already circular — pick "now" as the apoapsis
    # True anomaly from r_vec, e_vec (sign from radial velocity).
    cos_nu = float(np.clip(np.dot(e_vec, r_vec) / (e * r), -1.0, 1.0))
    nu = math.acos(cos_nu)
    if float(np.dot(r_vec, v_vec)) < 0:
        nu = 2 * math.pi - nu
    # Eccentric anomaly, then mean anomaly.
    E = 2 * math.atan2(math.sqrt(1 - e) * math.sin(nu / 2), math.sqrt(1 + e) * math.cos(nu / 2))
    M = E - e * math.sin(E)
    n = math.sqrt(mu / a**3)  # mean motion
    # Apoapsis is at M = π.
    dt = (math.pi - M) / n
    if dt < 0:
        dt += 2 * math.pi / n
    return dt


def simulate_launch(config: LaunchConfig, max_time_s: float = 1500.0) -> LaunchResult:
    """Simulate liftoff from a configured launch site.

    Pad is built from `config.site` (or `config.site_id` if supplied), giving
    a J2000 inertial IC: ECEF pad position, ECEF zero velocity (== Earth-
    rotation-assisted velocity in J2000), and a launch-azimuth-aligned
    horizontal direction.  Open-loop pitch program rises through the
    atmosphere; after burnout we coast to apoapsis, apply an instantaneous
    circularization, and propagate one full orbit.

    Output is a J2000 (Earth-centric inertial) trajectory at the launch
    epoch.  The result drops straight into the rest of the OAMP pipeline.
    """
    body = EARTH
    R = body.radius
    mu = body.mu

    # --- Resolve launch site + initial state ---
    site = SPACEPORTS.get(config.site_id) if config.site_id else config.site

    # Pad position in ECEF; convert to J2000 at the launch epoch.
    r_ecef = geodetic_to_ecef(site.lat_deg, site.lon_deg, site.altitude_m)
    v_ecef = np.zeros(3)  # pad is at rest relative to the rotating Earth
    r_eci, v_eci = ecef_to_j2000(r_ecef, v_ecef, config.t0_tdb)
    if not config.use_earth_rotation:
        v_eci = np.zeros(3)  # legacy non-rotating model

    # Local up + local-horizontal launch direction, both in ECEF, rotated to
    # J2000 once at t=0.  We freeze them at the pad geometry -- the open-loop
    # pitch program is defined in the pad's local frame, so we don't recompute
    # these along the trajectory.  This is the standard "instantaneous pad
    # frame" model used by every open-loop ascent simulator.
    lat = math.radians(site.lat_deg)
    lon = math.radians(site.lon_deg)
    az = math.radians(config.azimuth_deg)
    cos_lat, sin_lat = math.cos(lat), math.sin(lat)
    cos_lon, sin_lon = math.cos(lon), math.sin(lon)
    east_ecef  = np.array([-sin_lon, cos_lon, 0.0])
    north_ecef = np.array([-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat])
    up_ecef    = np.array([ cos_lat * cos_lon,  cos_lat * sin_lon, sin_lat])
    horiz_ecef = math.sin(az) * east_ecef + math.cos(az) * north_ecef

    # Rotate the pad-frame basis vectors to J2000 (= R_z(theta) applied as
    # pure rotation since they have zero magnitude in velocity space).
    theta_g = gmst_from_tdb(config.t0_tdb)
    c, s = math.cos(theta_g), math.sin(theta_g)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    up_eci    = Rz @ up_ecef
    horiz_eci = Rz @ horiz_ecef

    v_e = config.vehicle.isp_s * G0
    m_dot = config.vehicle.thrust_n / v_e
    initial_mass = config.vehicle.dry_mass_kg + config.vehicle.prop_mass_kg
    burnout_t = config.vehicle.prop_mass_kg / m_dot if m_dot > 0 else math.inf
    end_t = min(max_time_s, burnout_t + config.coast_after_burnout_s)

    pitch_target_rad = math.radians(config.pitch_target_deg)
    h_start = config.pitch_start_alt_m
    h_target = config.pitch_target_alt_m

    def pitch_from_altitude(altitude: float) -> float:
        if altitude <= h_start:
            return 0.0
        if altitude >= h_target:
            return pitch_target_rad
        return pitch_target_rad * (altitude - h_start) / (h_target - h_start)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        r_vec = y[:3]
        v_vec = y[3:6]
        m = y[6]

        r_norm = float(np.linalg.norm(r_vec))
        altitude = r_norm - R

        # --- thrust ---
        # Thrust direction lives in the (up_eci, horiz_eci) plane fixed at
        # the pad.  cos(pitch) along up, sin(pitch) along the chosen
        # azimuth horizontal.  Real launchers gimbal beyond this; the open
        # loop is fine for trade studies.
        if t < burnout_t and m > config.vehicle.dry_mass_kg:
            pitch = pitch_from_altitude(altitude)
            thrust_dir = math.cos(pitch) * up_eci + math.sin(pitch) * horiz_eci
            thrust_acc = thrust_dir * (config.vehicle.thrust_n / m)
            mass_dot = -m_dot
        else:
            thrust_acc = np.zeros(3)
            mass_dot = 0.0

        # --- gravity ---
        grav_acc = -mu * r_vec / r_norm**3

        # --- drag: relative to the co-rotating atmosphere (v_rel = v - omega x r) ---
        v_rel = v_vec - np.cross(EARTH_OMEGA_VEC, r_vec)
        rel_speed = float(np.linalg.norm(v_rel))
        rho = _atmospheric_density(altitude)
        if rho > 0 and rel_speed > 0:
            cd_a = config.vehicle.drag_cd * config.vehicle.drag_area_m2
            drag_force = 0.5 * rho * rel_speed * rel_speed * cd_a
            drag_acc = -drag_force / m * (v_rel / rel_speed)
        else:
            drag_acc = np.zeros(3)

        return np.concatenate((v_vec, thrust_acc + grav_acc + drag_acc, [mass_dot]))

    def crashed(_t: float, y: np.ndarray) -> float:
        # Stop on impact: r drops below body radius. Skip the first second so
        # the integrator doesn't trip on the initial r == R state.
        r_norm = float(np.linalg.norm(y[:3]))
        return r_norm - R - 1.0

    crashed.terminal = True  # type: ignore[attr-defined]
    crashed.direction = -1  # type: ignore[attr-defined]

    y0 = np.array([r_eci[0], r_eci[1], r_eci[2],
                   v_eci[0], v_eci[1], v_eci[2], initial_mass])
    t_eval = np.linspace(0.0, end_t, max(config.min_samples, int(end_t / 2)))
    sol = solve_ivp(
        rhs,
        (0.0, end_t),
        y0,
        t_eval=t_eval,
        events=crashed,
        method="DOP853",
        rtol=1e-8,
        atol=1e-6,
        first_step=0.05,
        max_step=2.0,
    )

    ascent_states = sol.y.T  # (N, 7)
    ascent_times = sol.t

    # Find the index nearest to burnout time.
    burnout_idx = int(np.argmin(np.abs(ascent_times - min(burnout_t, ascent_times[-1]))))

    # Coast to apoapsis on a Kepler arc (no drag, no thrust).
    coast_start_t = float(ascent_times[-1])
    coast_start_state = ascent_states[-1].copy()
    apo_radius, _ = _orbit_apsides(coast_start_state[:3], coast_start_state[3:6], mu)

    if not math.isfinite(apo_radius) or apo_radius <= R:
        # Sub-orbital — return what we have without circularization.
        final_r = ascent_states[-1, :3]
        final_v = ascent_states[-1, 3:6]
        apo, peri = _orbit_apsides(final_r, final_v, mu)
        return LaunchResult(
            t=[float(x) for x in ascent_times],
            states=[[float(v) for v in row] for row in ascent_states],
            burnout_index=burnout_idx,
            circularization_index=len(ascent_times) - 1,
            burnout_time_s=float(burnout_t),
            circularization_dv_m_s=0.0,
            final_apoapsis_km=(apo - R) / 1000 if math.isfinite(apo) else float("inf"),
            final_periapsis_km=(peri - R) / 1000 if math.isfinite(peri) else float("inf"),
            final_speed_m_s=float(np.linalg.norm(final_v)),
        )

    dt_to_apo = _time_to_apoapsis(coast_start_state[:3], coast_start_state[3:6], mu)
    coast_t_eval = np.linspace(0.0, dt_to_apo, max(400, int(dt_to_apo / 5.0)))
    coast_sol = solve_ivp(
        _kepler_rhs,
        (0.0, dt_to_apo),
        coast_start_state,
        t_eval=coast_t_eval,
        args=(mu,),
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    coast_states = coast_sol.y.T
    coast_times = coast_sol.t + coast_start_t

    # Circularize at apoapsis: replace velocity magnitude with v_circ along
    # the same direction (which is purely tangential at apoapsis).
    apo_state = coast_states[-1].copy()
    r_apo = apo_state[:3]
    v_apo = apo_state[3:6]
    v_apo_mag = float(np.linalg.norm(v_apo))
    v_circ = math.sqrt(mu / float(np.linalg.norm(r_apo)))
    dv = v_circ - v_apo_mag
    if v_apo_mag > 0:
        apo_state[3:6] = v_apo * (v_circ / v_apo_mag)

    # Propagate one full circular orbit.
    period = 2 * math.pi * math.sqrt(float(np.linalg.norm(r_apo)) ** 3 / mu)
    orbit_t_eval = np.linspace(0.0, period, 1200)
    orbit_sol = solve_ivp(
        _kepler_rhs,
        (0.0, period),
        apo_state,
        t_eval=orbit_t_eval,
        args=(mu,),
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    orbit_states = orbit_sol.y.T
    orbit_times = orbit_sol.t + coast_times[-1]

    # Concatenate, dropping duplicate boundary samples.
    times = np.concatenate([ascent_times, coast_times[1:], orbit_times[1:]])
    states = np.vstack([ascent_states, coast_states[1:], orbit_states[1:]])
    circ_idx = len(ascent_times) + len(coast_times) - 2

    final_r = states[-1, :3]
    final_v = states[-1, 3:6]
    apo, peri = _orbit_apsides(final_r, final_v, mu)
    return LaunchResult(
        t=[float(x) for x in times],
        states=[[float(v) for v in row] for row in states],
        burnout_index=burnout_idx,
        circularization_index=circ_idx,
        burnout_time_s=float(burnout_t),
        circularization_dv_m_s=float(dv),
        final_apoapsis_km=(apo - R) / 1000 if math.isfinite(apo) else float("inf"),
        final_periapsis_km=(peri - R) / 1000 if math.isfinite(peri) else float("inf"),
        final_speed_m_s=float(np.linalg.norm(final_v)),
    )


def default_falcon9_like() -> LaunchConfig:
    """A toy Falcon-9-ish single-stage profile that just makes orbit.

    Numbers are tuned so the demo reaches a stable LEO without needing
    staging — they're not a real F9 model.
    """
    return LaunchConfig(
        vehicle=Vehicle(
            dry_mass_kg=12_000,
            prop_mass_kg=200_000,
            thrust_n=8_200_000,  # ~9 Merlin equivalents
            isp_s=320,
            drag_area_m2=10.5,
            drag_cd=0.30,
        ),
        pitch_start_alt_m=1500,
        pitch_target_alt_m=20_000,
        pitch_target_deg=89,
        coast_after_burnout_s=200,
    )
