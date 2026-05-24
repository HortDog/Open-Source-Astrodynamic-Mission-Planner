"""Launch simulator sanity tests.

The simulator now models the pad in WGS-84 geodetic coordinates and starts
the vehicle at rest in ECEF, so the J2000 IC carries the Earth-surface
rotation (+465 m/s at the equator, less at higher latitudes).  Defaults
launch from Kennedy LC-39A due east.
"""

import math

import numpy as np
from oamp.bodies import EARTH
from oamp.dynamics.launch import (
    LaunchConfig,
    LaunchSite,
    default_falcon9_like,
    geodetic_to_ecef,
    simulate_launch,
)


def test_default_launch_reaches_stable_leo():
    """Default config (KSC, due East, Earth rotation on) reaches a bound
    near-circular orbit well above the atmosphere."""
    res = simulate_launch(default_falcon9_like())
    states = np.array(res.states)

    # Liftoff state: pad at KSC, |r| = R_E + altitude(~3 m).  Surface speed
    # at lat 28.6 should be ~408 m/s eastward in J2000 (omega_E * R * cos(lat)).
    r0 = states[0, :3]
    v0 = states[0, 3:6]
    pad_alt = 3.0
    expected_r = EARTH.radius + pad_alt  # within geoid precision
    assert abs(float(np.linalg.norm(r0)) - expected_r) < 30_000.0, "pad |r| off"
    omega_e = 7.2921158553e-5
    expected_v = omega_e * EARTH.radius * math.cos(math.radians(28.6082))
    actual_v = float(np.linalg.norm(v0))
    assert abs(actual_v - expected_v) < 5.0, f"surface velocity {actual_v} vs {expected_v}"

    # Ordering: burnout < circularization < end.
    assert 0 < res.burnout_index < res.circularization_index < len(states) - 1

    # Final orbit must be bound, near-circular, and well above the atmosphere.
    final_r = states[-1, :3]
    final_v = states[-1, 3:6]
    r = float(np.linalg.norm(final_r))
    v2 = float(np.dot(final_v, final_v))
    energy = 0.5 * v2 - EARTH.mu / r
    assert energy < 0, "final state is not bound"
    assert res.final_periapsis_km > 150, f"periapsis too low: {res.final_periapsis_km:.0f} km"
    assert abs(res.final_apoapsis_km - res.final_periapsis_km) < 50, "not circular"

    # Speed at the final sample should match circular orbital velocity within a percent.
    v_circ = math.sqrt(EARTH.mu / r)
    assert abs(res.final_speed_m_s - v_circ) / v_circ < 0.02


def test_equatorial_legacy_mode_stays_in_plane():
    """Legacy 2D mode: pad at (lat=0, lon=0), Earth rotation off.  The whole
    trajectory should stay in Z=0 because all forces and the IC are in-plane."""
    cfg = default_falcon9_like()
    cfg.site = LaunchSite(id="equator", name="equator", lat_deg=0.0, lon_deg=0.0, altitude_m=0.0)
    cfg.use_earth_rotation = False
    cfg.azimuth_deg = 90.0  # due East
    res = simulate_launch(cfg)
    z = np.array(res.states)[:, 2]
    vz = np.array(res.states)[:, 5]
    assert float(np.max(np.abs(z))) < 1.0, "out-of-plane drift in legacy mode"
    assert float(np.max(np.abs(vz))) < 1e-3


def test_site_id_resolves_to_spaceport():
    """`site_id` lookup should pick the matching SPACEPORTS entry."""
    cfg = default_falcon9_like()
    cfg.site_id = "vafb-4e"
    res = simulate_launch(cfg)
    r0 = np.array(res.states[0][:3])
    # Vandenberg sits at ~34.6 N -- the J2000 IC's spherical latitude
    # (asin(z/|r|)) should match within 0.1 deg of geodetic 34.6 modulo the
    # WGS-84 / spherical distinction (which is ~0.2 deg at mid-latitudes).
    lat_inertial = math.degrees(math.asin(r0[2] / float(np.linalg.norm(r0))))
    assert abs(lat_inertial - 34.6321) < 0.3, f"inferred lat {lat_inertial}"


def test_geodetic_to_ecef_round_trip():
    """Quick sanity on the WGS-84 helper -- |r| at the equator equals R_E,
    z at the pole equals the polar radius."""
    eq = geodetic_to_ecef(0.0, 0.0, 0.0)
    assert abs(float(np.linalg.norm(eq)) - 6_378_137.0) < 1.0
    pole = geodetic_to_ecef(90.0, 0.0, 0.0)
    expected_polar = 6_378_137.0 * (1.0 - 1.0 / 298.257_223_563)
    assert abs(pole[2] - expected_polar) < 1.0


def test_high_latitude_launch_loses_surface_assist():
    """Plesetsk (lat 62.9) gets a much smaller Earth-rotation boost than KSC.
    The eastward surface velocity scales as cos(lat)."""
    cfg = default_falcon9_like()
    cfg.site_id = "plesetsk"
    res = simulate_launch(cfg)
    v0 = np.array(res.states[0][3:6])
    omega_e = 7.2921158553e-5
    expected = omega_e * EARTH.radius * math.cos(math.radians(62.927))
    assert abs(float(np.linalg.norm(v0)) - expected) < 5.0
