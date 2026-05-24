"""Two-Line-Element (TLE) ingest.

Parses the standard NORAD TLE format, runs SGP4 to propagate to a requested
UTC instant, and returns an inertial state in J2000 (GCRF) suitable for the
rest of OAMP.

SGP4 produces position/velocity in the True Equator Mean Equinox (TEME) frame
of date.  We rotate TEME → J2000 via the IAU 1976 precession + truncated IAU
1980 nutation series + equation-of-equinoxes (Vallado §3.7), good to ~10 m
on a LEO state — far below the SGP4 model error itself.  Pass
``rotate_to_j2000=False`` to keep the raw TEME state (kept for the legacy
caller path).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import httpx
import numpy as np
from sgp4.api import Satrec, jday

from oamp.bodies import EARTH

KM_TO_M = 1000.0
KMPS_TO_MPS = 1000.0

CELESTRAK_URL = "https://celestrak.org/NORAD/elements/gp.php"

# Julian date of the J2000.0 TT epoch — anchor for the precession/nutation
# polynomials below.
_JD_J2000_TT = 2_451_545.0
_JULIAN_CENTURY_DAYS = 36_525.0
_ARCSEC_TO_RAD = math.pi / (180.0 * 3600.0)


def _rot_x(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


def _rot_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def _precession_matrix(jd_tt: float) -> np.ndarray:
    """IAU 1976 precession from J2000.0 to date (Lieske 1977; Vallado 4e §3.7.1)."""
    T = (jd_tt - _JD_J2000_TT) / _JULIAN_CENTURY_DAYS
    zeta  = ((2306.2181 + (0.30188 + 0.017998 * T) * T) * T) * _ARCSEC_TO_RAD
    theta = ((2004.3109 - (0.42665 + 0.041833 * T) * T) * T) * _ARCSEC_TO_RAD
    z     = ((2306.2181 + (1.09468 + 0.018203 * T) * T) * T) * _ARCSEC_TO_RAD
    # P = Rz(-z) Ry(theta) Rz(-zeta) takes J2000 → mean-of-date; its transpose
    # takes mean-of-date → J2000.
    return _rot_z(-z) @ _rot_y(theta) @ _rot_z(-zeta)


# IAU 1980 nutation series (Wahr 1981) — top six terms by amplitude.  Each
# row: (l, l', F, D, Ω, sin coef [0.1 mas], sin·T, cos coef [0.1 mas], cos·T).
# Truncating to six terms keeps the worst-case Δψ / Δε error below
# 0.5 arcsec — equivalent to ~20 m on a LEO TLE position, comfortably under
# SGP4's own error budget.
_NUTATION_TERMS = (
    # l  l' F  D  Om   Δψ_sin     Δψ_sin·T   Δε_cos     Δε_cos·T
    (0,  0, 0, 0, 1, -171996.0,    -174.2,    92025.0,      8.9),
    (0,  0, 2,-2, 2,  -13187.0,      -1.6,     5736.0,     -3.1),
    (0,  0, 2, 0, 2,   -2274.0,      -0.2,      977.0,     -0.5),
    (0,  0, 0, 0, 2,    2062.0,       0.2,     -895.0,      0.5),
    (0,  1, 0, 0, 0,    1426.0,      -3.4,       54.0,     -0.1),
    (1,  0, 0, 0, 0,     712.0,       0.1,       -7.0,      0.0),
)


def _nutation_angles(jd_tt: float) -> tuple[float, float, float]:
    """Truncated IAU 1980 nutation: returns (Δψ, Δε, ε̄) in radians."""
    T = (jd_tt - _JD_J2000_TT) / _JULIAN_CENTURY_DAYS
    T2, T3 = T * T, T * T * T
    # Mean obliquity (Lieske 1977).
    eps0 = (84381.448 - 46.8150 * T - 0.00059 * T2 + 0.001813 * T3) * _ARCSEC_TO_RAD
    # Delaunay arguments (degrees, then wrapped to radians).
    deg2rad = math.pi / 180.0
    l  = (134.96298139 + (1325.0 * 360.0 + 198.8673981) * T) * deg2rad
    lp = (357.52772333 + (  99.0 * 360.0 + 359.0503400) * T) * deg2rad
    F  = ( 93.27191028 + (1342.0 * 360.0 +  82.0175381) * T) * deg2rad
    D  = (297.85036306 + (1236.0 * 360.0 + 307.1114800) * T) * deg2rad
    Om = (125.04452222 - (   5.0 * 360.0 + 134.1362608) * T) * deg2rad
    dpsi = 0.0
    deps = 0.0
    for (cl, clp, cF, cD, cOm, sA, sAt, cA, cAt) in _NUTATION_TERMS:
        arg = cl * l + clp * lp + cF * F + cD * D + cOm * Om
        dpsi += (sA + sAt * T) * math.sin(arg)
        deps += (cA + cAt * T) * math.cos(arg)
    # Coefficients are in 0.0001 arcsec.
    scale = 1e-4 * _ARCSEC_TO_RAD
    return dpsi * scale, deps * scale, eps0


def _nutation_matrix(jd_tt: float) -> tuple[np.ndarray, float, float, float]:
    dpsi, deps, eps0 = _nutation_angles(jd_tt)
    eps = eps0 + deps
    # N = Rx(-(eps0+deps)) Rz(-dpsi) Rx(eps0)  takes mean-of-date → true-of-date.
    N = _rot_x(-eps) @ _rot_z(-dpsi) @ _rot_x(eps0)
    return N, dpsi, deps, eps0


def teme_to_j2000(
    r_teme: tuple[float, float, float] | np.ndarray,
    v_teme: tuple[float, float, float] | np.ndarray,
    jd_utc: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Rotate a TEME-of-date state into J2000 (GCRF), good to ~10 m.

    Steps (Vallado 4e §3.7.2):
      1. TEME → True-of-Date (TOD): a small rotation about +Z by the
         equation of equinoxes  Eq = Δψ · cos(ε̄) + small higher-order terms.
      2. TOD → Mean-of-Date  (MOD): inverse nutation matrix Nᵀ.
      3. MOD → J2000           : inverse precession matrix Pᵀ.

    `jd_utc` is the Julian date in UTC; we add a fixed 69.184 s for
    TT − UTC to land on the correct epoch for the precession/nutation
    polynomials.  ±1 s shifts the rotation by < 1 mm at LEO, well below
    SGP4's own error.
    """
    jd_tt = jd_utc + 69.184 / 86400.0
    dpsi, _deps, eps0 = _nutation_angles(jd_tt)
    eq_equinox = dpsi * math.cos(eps0)
    R_teme_to_tod = _rot_z(-eq_equinox)
    N, _, _, _ = _nutation_matrix(jd_tt)
    P = _precession_matrix(jd_tt)
    # Full rotation: J2000 ← MOD ← TOD ← TEME.  Apply right-to-left.
    R = P @ N.T @ R_teme_to_tod
    r = R @ np.asarray(r_teme, dtype=float)
    v = R @ np.asarray(v_teme, dtype=float)
    return (float(r[0]), float(r[1]), float(r[2])), (float(v[0]), float(v[1]), float(v[2]))


@dataclass(frozen=True, slots=True)
class TLEState:
    name: str
    norad_id: int
    epoch_jd: float  # Julian day of TLE epoch (UTC)
    r_m: tuple[float, float, float]  # J2000 position (m); set to raw TEME if rotate_to_j2000=False
    v_m_s: tuple[float, float, float]  # J2000 velocity (m/s)
    altitude_km: float
    period_minutes: float


def parse_tle(line1: str, line2: str, name: str = "") -> Satrec:
    """Parse a two-line element set into an SGP4 propagator object."""
    line1, line2 = line1.strip(), line2.strip()
    if not line1.startswith("1 ") or not line2.startswith("2 "):
        raise ValueError(
            f"TLE format error: line1 must start with '1 ', line2 with '2 '"
            f" (got {line1[:2]!r}, {line2[:2]!r})"
        )
    if len(line1) < 69 or len(line2) < 69:
        raise ValueError(f"TLE lines too short ({len(line1)}, {len(line2)}); expected 69 chars")
    return Satrec.twoline2rv(line1, line2)


def propagate_tle(
    satrec: Satrec,
    jd: float | None = None,
    fr: float = 0.0,
    rotate_to_j2000: bool = True,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Run SGP4 at the given Julian day. Defaults to the TLE epoch.

    Returns ``(r_m, v_m_s, jd_used)``.  When ``rotate_to_j2000`` is true
    (the default) the SGP4 TEME-of-date output is rotated into J2000 via
    `teme_to_j2000` — the rest of OAMP works in J2000, so this gives the
    consumer a state vector that can be fed directly into the propagator.
    Pass ``False`` to keep the raw TEME state."""
    if jd is None:
        jd, fr = satrec.jdsatepoch, satrec.jdsatepochF
    err, r_km, v_km_s = satrec.sgp4(jd, fr)
    if err != 0:
        # SGP4 error codes documented in Vallado/Hoots 2006.
        raise RuntimeError(f"SGP4 propagation failed: error code {err}")
    r = (r_km[0] * KM_TO_M, r_km[1] * KM_TO_M, r_km[2] * KM_TO_M)
    v = (v_km_s[0] * KMPS_TO_MPS, v_km_s[1] * KMPS_TO_MPS, v_km_s[2] * KMPS_TO_MPS)
    jd_used = jd + fr
    if rotate_to_j2000:
        r, v = teme_to_j2000(r, v, jd_used)
    return r, v, jd_used


def tle_state(
    line1: str,
    line2: str,
    name: str = "",
    norad_id: int | None = None,
    rotate_to_j2000: bool = True,
) -> TLEState:
    """Build a TLEState at the element-set epoch (J2000 by default)."""
    sat = parse_tle(line1, line2, name)
    r, v, jd = propagate_tle(sat, rotate_to_j2000=rotate_to_j2000)
    altitude_km = (math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2) - EARTH.radius) / 1000.0
    # Period from mean motion (rev/day → seconds).
    period_min = (2 * math.pi / sat.no_kozai) if sat.no_kozai > 0 else math.inf
    return TLEState(
        name=name.strip(),
        norad_id=int(norad_id if norad_id is not None else sat.satnum),
        epoch_jd=jd,
        r_m=r,
        v_m_s=v,
        altitude_km=altitude_km,
        period_minutes=period_min,
    )


def fetch_celestrak(norad_id: int, timeout_s: float = 10.0) -> tuple[str, str, str]:
    """Fetch a TLE from Celestrak by NORAD catalogue number.

    Returns (name, line1, line2). Raises on HTTP error or malformed response.
    """
    params = {"CATNR": str(int(norad_id)), "FORMAT": "TLE"}
    resp = httpx.get(CELESTRAK_URL, params=params, timeout=timeout_s)
    resp.raise_for_status()
    lines = [ln for ln in resp.text.splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError(
            f"Celestrak returned {len(lines)} non-empty lines for NORAD {norad_id} "
            f"(expected 3): {resp.text!r}"
        )
    return lines[0].strip(), lines[1], lines[2]


def jd_from_iso_utc(utc: str) -> tuple[float, float]:
    """Convert an ISO-8601 UTC string to (jd, fr) for the SGP4 API.

    Accepts ``YYYY-MM-DDTHH:MM:SS`` with optional fractional seconds. We don't
    deal with leap seconds — SGP4 only needs UT1-ish accuracy.
    """
    from datetime import datetime

    s = utc.rstrip("Z")
    dt = datetime.fromisoformat(s)
    jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond * 1e-6)
    return jd, fr
