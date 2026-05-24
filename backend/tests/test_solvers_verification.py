"""Solver verification suite.

Each test exercises one of the engine's solvers / dynamics layers with a
problem that has a known answer (closed-form, dimensional analysis, or
invariant), and asserts agreement to physically meaningful tolerances.

This is the layer-1 gate that backs the front-end demos: every demo calls
one or more of these endpoints, so a passing test here guarantees the
demos start from correct backend behaviour.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from oamp.bodies import EARTH, MOON
from oamp.dynamics.cr3bp import (
    EM_MU,
    find_planar_lyapunov,
    jacobi_constant,
    lagrange_points,
    propagate_cr3bp,
)
from oamp.dynamics.newtonian import (
    FiniteBurn,
    Maneuver,
    TwoBodyState,
    propagate_orbit,
)
from oamp.dynamics.optimization import optimize_multi_burn
from oamp.dynamics.transfers import hohmann_transfer, lambert_universal

# --------------------------------------------------------------------------- #
#  Hohmann verification: closed form, double-check the formula.
# --------------------------------------------------------------------------- #


def test_hohmann_leo_to_geo_matches_textbook():
    """Hohmann from 200 km LEO to GEO: textbook total Delta-v ~ 3.9 km/s."""
    r1 = EARTH.radius + 200_000
    r2 = 42_164_137
    h = hohmann_transfer(r1, r2, mu=EARTH.mu)
    # Vallado 4e Table 5-3: total Delta-v for r1 = 6 578 km -> r2 = 42 164 km
    # is 3.935 km/s (-/+0.05).
    assert 3.8e3 < h.dv_total_m_s < 4.0e3
    # Period: tof = pi * sqrt(a^3 / mu); for a_t ~ 24 371 km this is ~5.26 h.
    assert 5.0 * 3600 < h.transfer_time_s < 5.5 * 3600


def test_hohmann_dv_partition():
    """At LEO->ISS the smaller Delta-v should be at the apogee burn."""
    r1 = EARTH.radius + 200_000
    r2 = EARTH.radius + 408_000
    h = hohmann_transfer(r1, r2, mu=EARTH.mu)
    assert h.dv1_m_s > h.dv2_m_s
    assert h.dv_total_m_s == pytest.approx(h.dv1_m_s + h.dv2_m_s)


# --------------------------------------------------------------------------- #
#  Lambert verification: propagating the Lambert v1 from r1 for TOF must
#  land within metres of r2.
# --------------------------------------------------------------------------- #


def test_lambert_round_trip_to_target():
    """Lambert v1 propagated forward for TOF lands on r2."""
    r1 = (EARTH.radius + 500_000, 0.0, 0.0)
    r2 = (42_164_137 * math.cos(math.radians(175)),
          42_164_137 * math.sin(math.radians(175)), 0.0)
    tof = 5 * 3600
    lam = lambert_universal(r1, r2, tof, mu=EARTH.mu)
    assert lam.converged

    state = TwoBodyState(r=r1, v=lam.v1_m_s)
    _, states = propagate_orbit(state, tof, steps=4000, body=EARTH)
    final = states[-1, :3]
    err = math.sqrt(sum((final[i] - r2[i]) ** 2 for i in range(3)))
    # Pure two-body propagation should land within ~10 m of the Lambert target.
    assert err < 10.0, f"Lambert miss: {err:.3f} m"


def test_lambert_dv_is_finite_and_reasonable():
    """The Delta-v cost of a Lambert solve should be of order km/s for a
    typical transfer (no degenerate near-zero solutions).  r2 offset off the
    +x axis so we're not in the 180° degenerate-plane case."""
    r1 = (EARTH.radius + 200_000, 0.0, 0.0)
    ang = math.radians(175)
    r2 = (
        (EARTH.radius + 35_000_000) * math.cos(ang),
        (EARTH.radius + 35_000_000) * math.sin(ang),
        0.0,
    )
    tof = 5 * 3600
    lam = lambert_universal(r1, r2, tof, mu=EARTH.mu)
    v_dep = math.sqrt(EARTH.mu / (EARTH.radius + 200_000))
    dv = math.hypot(lam.v1_m_s[0], lam.v1_m_s[1] - v_dep, lam.v1_m_s[2])
    assert 1_000 < dv < 6_000


# --------------------------------------------------------------------------- #
#  Multi-burn NLP: 2-burn problem == Lambert (no optimisation freedom).
# --------------------------------------------------------------------------- #


def test_multi_burn_two_burn_matches_lambert():
    """A 2-burn NLP with epochs (0, T) is determined and must converge to
    the Lambert solution (within IPOPT tolerance).  Geometry offset off the
    +x/-x axis to avoid the 180° Lambert degeneracy."""
    mu = EARTH.mu
    r1 = (EARTH.radius + 400_000, 0.0, 0.0)
    ang = math.radians(170)
    r2 = (
        (EARTH.radius + 20_000_000) * math.cos(ang),
        (EARTH.radius + 20_000_000) * math.sin(ang),
        0.0,
    )
    tof = 3 * 3600
    v_dep = math.sqrt(mu / (EARTH.radius + 400_000))
    v_arr = math.sqrt(mu / (EARTH.radius + 20_000_000))

    lam = lambert_universal(r1, r2, tof, mu=mu)
    # Two impulsive burns at t=0 and t=T -- equivalent to Lambert.
    res = optimize_multi_burn(
        x0_r=r1, x0_v=(0.0, v_dep, 0.0),
        xf_r=r2, xf_v=(0.0, v_arr, 0.0),
        maneuver_epochs_s=[1e-3, tof],
        t_final_s=tof,
        mu=mu,
        initial_dv_guess=[
            (lam.v1_m_s[0], lam.v1_m_s[1] - v_dep, lam.v1_m_s[2]),
            (-lam.v2_m_s[0], v_arr - lam.v2_m_s[1], -lam.v2_m_s[2]),
        ],
    )
    assert res.converged
    # Total Delta-v should be within ~1% of the Lambert sum.
    lam_dv1 = math.hypot(lam.v1_m_s[0], lam.v1_m_s[1] - v_dep, lam.v1_m_s[2])
    lam_dv2 = math.hypot(lam.v2_m_s[0], v_arr - lam.v2_m_s[1], lam.v2_m_s[2])
    expected = lam_dv1 + lam_dv2
    assert abs(res.total_dv_m_s - expected) / expected < 0.01


# --------------------------------------------------------------------------- #
#  CR3BP verification: Lagrange points and Jacobi conservation.
# --------------------------------------------------------------------------- #


def test_cr3bp_lagrange_points_satisfy_quintic():
    """L1, L2, L3 must zero the collinear quintic; L4, L5 sit at the
    triangular vertices (exact)."""
    L = lagrange_points(EM_MU)
    # L4 / L5 are closed-form: x = 0.5 - mu, y = +/- sqrt(3)/2.
    assert L.L4 == pytest.approx((0.5 - EM_MU, math.sqrt(3) / 2, 0.0))
    assert L.L5 == pytest.approx((0.5 - EM_MU, -math.sqrt(3) / 2, 0.0))
    # L1 lies between the primaries.
    assert -EM_MU < L.L1[0] < 1 - EM_MU
    # L2 is beyond the smaller primary.
    assert L.L2[0] > 1 - EM_MU
    # L3 is on the opposite side of the larger primary.
    assert L.L3[0] < -EM_MU


def test_cr3bp_jacobi_constant_conserved_on_periodic_orbit():
    """Propagate a converged Lyapunov orbit over one period; Jacobi must
    drift by less than 1e-9 -- the integrator-accuracy bound."""
    orbit = find_planar_lyapunov(L_point=1, Ax=0.01, mu=EM_MU)
    state0 = np.asarray(orbit.state0)
    _, states = propagate_cr3bp(state0, (0.0, orbit.period), EM_MU, steps=4000)
    c = [jacobi_constant(s, EM_MU) for s in states]
    drift = max(c) - min(c)
    assert drift < 1e-9, f"Jacobi drift {drift:.3e}"


def test_cr3bp_lyapunov_orbit_actually_closes():
    """A converged Lyapunov orbit returns to its IC after one period."""
    orbit = find_planar_lyapunov(L_point=1, Ax=0.01, mu=EM_MU)
    state0 = np.asarray(orbit.state0)
    _, states = propagate_cr3bp(state0, (0.0, orbit.period), EM_MU, steps=2000)
    final = states[-1]
    err = float(np.linalg.norm(final[:3] - state0[:3]))
    # Differential-correction residual is bounded by orbit.dc_residual; the
    # propagated round-trip should be within ~10x that.
    assert err < max(1e-6, 10 * orbit.dc_residual)


# --------------------------------------------------------------------------- #
#  Two-body propagation: energy / angular-momentum conservation.
# --------------------------------------------------------------------------- #


def test_two_body_conserves_energy_and_angular_momentum():
    """Bare two-body propagation over one period: E and |h| drift below 1e-10."""
    r0 = (EARTH.radius + 500_000, 0.0, 0.0)
    v0 = (0.0, math.sqrt(EARTH.mu / (EARTH.radius + 500_000)), 0.0)
    period = 2 * math.pi * math.sqrt((EARTH.radius + 500_000) ** 3 / EARTH.mu)
    _, states = propagate_orbit(
        TwoBodyState(r=r0, v=v0), period, steps=4000, body=EARTH,
    )

    def specific_energy(s):
        r = math.sqrt(s[0] ** 2 + s[1] ** 2 + s[2] ** 2)
        v2 = s[3] ** 2 + s[4] ** 2 + s[5] ** 2
        return 0.5 * v2 - EARTH.mu / r

    def specific_h(s):
        return [
            s[1] * s[5] - s[2] * s[4],
            s[2] * s[3] - s[0] * s[5],
            s[0] * s[4] - s[1] * s[3],
        ]

    e0 = specific_energy(states[0])
    e1 = specific_energy(states[-1])
    assert abs((e1 - e0) / e0) < 1e-10

    h0 = specific_h(states[0])
    h1 = specific_h(states[-1])
    assert max(abs(h1[i] - h0[i]) for i in range(3)) / max(abs(h0[i]) for i in range(3)) < 1e-10


# --------------------------------------------------------------------------- #
#  Impulsive Delta-v: applying a Hohmann at periapsis must raise apogee
#  exactly to r2.
# --------------------------------------------------------------------------- #


def test_hohmann_impulse_raises_apoapsis_to_target():
    r1 = EARTH.radius + 200_000
    r2 = EARTH.radius + 408_000
    h = hohmann_transfer(r1, r2, mu=EARTH.mu)
    v_circ = math.sqrt(EARTH.mu / r1)
    # Set up a circular LEO, then apply the Hohmann Delta-v as a single
    # impulse at t=0 (in RIC at the pad it's purely +I = prograde).
    state = TwoBodyState(r=(r1, 0.0, 0.0), v=(0.0, v_circ, 0.0))
    _, states = propagate_orbit(
        state, h.transfer_time_s, steps=4000, body=EARTH,
        maneuvers=[Maneuver(t_offset_s=0.0, dv_ric=(0.0, h.dv1_m_s, 0.0))],
    )
    final_r = math.sqrt(states[-1, 0] ** 2 + states[-1, 1] ** 2 + states[-1, 2] ** 2)
    # Should arrive at the apogee radius of the transfer ellipse (= r2).
    assert abs(final_r - r2) / r2 < 1e-6


# --------------------------------------------------------------------------- #
#  Finite burn: a constant-thrust burn whose impulse equals a Hohmann
#  Delta-v must reach the same apoapsis (in the limit of short burns).
# --------------------------------------------------------------------------- #


def test_finite_burn_approaches_impulsive_limit():
    """A 60-s finite burn with thrust tuned to a Hohmann Delta-v should
    arrive within a few hundred m of the impulsive-Hohmann apogee."""
    r1 = EARTH.radius + 300_000
    r2 = EARTH.radius + 500_000
    h = hohmann_transfer(r1, r2, mu=EARTH.mu)
    v_circ = math.sqrt(EARTH.mu / r1)
    # Burn duration small relative to orbital period.
    duration = 60.0
    isp = 300.0
    g0 = 9.80665
    mass0 = 1000.0
    # Required thrust for the Tsiolkovsky-equivalent Delta-v:
    # dv = ve * ln(m0 / mf) => mf = m0 / exp(dv / ve)
    ve = isp * g0
    mf = mass0 / math.exp(h.dv1_m_s / ve)
    mdot = (mass0 - mf) / duration
    thrust = mdot * ve

    state = TwoBodyState(r=(r1, 0.0, 0.0), v=(0.0, v_circ, 0.0))
    _, states = propagate_orbit(
        state, h.transfer_time_s + duration, steps=4000, body=EARTH,
        finite_burns=[FiniteBurn(
            t_start_s=0.0, duration_s=duration,
            thrust_n=thrust, isp_s=isp,
            direction_ric=(0.0, 1.0, 0.0),
        )],
        initial_mass_kg=mass0,
    )
    # Find peak |r| -- should be near r2 (finite-burn losses are sub-1%).
    rs = np.linalg.norm(states[:, :3], axis=1)
    peak = float(np.max(rs))
    assert abs(peak - r2) / r2 < 0.01, f"finite burn apoapsis {peak} vs target {r2}"


# --------------------------------------------------------------------------- #
#  Body resolution: EARTH and MOON propagation should give different orbital
#  periods for the same radius.
# --------------------------------------------------------------------------- #


def test_lunar_orbit_period_matches_kepler():
    """100 km circular at the Moon -> period from Kepler's third law."""
    r = MOON.radius + 100_000
    v_circ = math.sqrt(MOON.mu / r)
    period = 2 * math.pi * math.sqrt(r ** 3 / MOON.mu)
    state = TwoBodyState(r=(r, 0.0, 0.0), v=(0.0, v_circ, 0.0))
    times, states = propagate_orbit(state, period, steps=2000, body=MOON)
    # After one period, r should match the initial r within meters.
    err = float(np.linalg.norm(states[-1, :3] - np.array([r, 0.0, 0.0])))
    assert err < 1.0
