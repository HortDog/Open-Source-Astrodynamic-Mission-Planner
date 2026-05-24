// View-frame projections for the editor.
//
// Canonical invariant: every state stored in `editorState.{rx..vz}` is in
// J2000 (Earth-centric inertial).  The "view frame" is a visualization-only
// projection applied AFTER propagation -- it never mutates the canonical
// state.  Switching view frames re-projects the cached trajectory and
// re-renders, without re-propagating or rewriting the ICs.
//
// Some projections are local-only (ECEF, ECI_ROTATING, LVLH, RIC_TRAJ).
// Others require the backend's SPICE-driven transform endpoint
// (EM_SYNODIC, SE_SYNODIC, J2000_MOON via ephemeris).  The dispatcher in
// `projectTrajectory` handles both paths uniformly.

import { transformStates, type Vec3 } from "./api";
import {
  EM_LENGTH_M,
  EM_MU_FRONTEND,
} from "./constants";
import { gmstFromTdb } from "./render/gmst";

/** Every view frame the editor can render in.  J2000_EARTH is the storage
 *  frame and the identity projection. */
export type ViewFrame =
  | "J2000_EARTH"
  | "J2000_MOON"
  | "ECEF"
  | "ECI_ROTATING"
  | "EM_SYNODIC"
  | "SE_SYNODIC"
  | "LVLH"
  | "RIC_TRAJ";

export type State6 = [number, number, number, number, number, number];
export type Trajectory = { t: number[]; states: number[][] };

/** Human-readable label for the frame dropdown. */
export const VIEW_FRAME_LABEL: Record<ViewFrame, string> = {
  J2000_EARTH:  "J2000 (Earth-centric, inertial)",
  J2000_MOON:   "J2000 (Moon-centric, inertial)",
  ECEF:         "ECEF (Earth-fixed)",
  ECI_ROTATING: "ECI-rotating (Earth-centric, frozen J2000 at t0)",
  EM_SYNODIC:   "Earth-Moon synodic (rotating)",
  SE_SYNODIC:   "Sun-Earth synodic (rotating)",
  LVLH:         "LVLH (spacecraft local-vertical-local-horizontal)",
  RIC_TRAJ:     "RIC along the trajectory",
};

/** True for any frame whose origin sits on the Earth wireframe at (0,0,0).
 *  Used to decide whether to render the central-body wireframe in the
 *  current view. */
export function frameOriginIsEarth(f: ViewFrame): boolean {
  return f === "J2000_EARTH" || f === "ECEF" || f === "ECI_ROTATING" || f === "EM_SYNODIC";
}

/** True for any inertial frame -- the Earth wireframe should spin at GMST
 *  underneath the trajectory.  False for rotating/fixed/spacecraft frames. */
export function frameIsInertial(f: ViewFrame): boolean {
  return f === "J2000_EARTH" || f === "J2000_MOON";
}

// --------------------------------------------------------------------------- //
//  Local (no-backend) projections.
// --------------------------------------------------------------------------- //

function rotZ(theta: number, r: Vec3, v: Vec3): { r: Vec3; v: Vec3 } {
  const c = Math.cos(theta), s = Math.sin(theta);
  return {
    r: [c * r[0] - s * r[1],  s * r[0] + c * r[1], r[2]],
    v: [c * v[0] - s * v[1],  s * v[0] + c * v[1], v[2]],
  };
}

const OMEGA_EARTH = 7.2921158553e-5;  // mirror of backend EARTH_OMEGA_RAD_S

/** J2000 -> ECEF.  Wraps the existing kepler.ts j2000ToEcef but works on a
 *  6-state and a TDB epoch directly. */
function j2000ToEcef(state: State6, t_tdb: number): State6 {
  const theta = gmstFromTdb(t_tdb);
  const c = Math.cos(theta), s = Math.sin(theta);
  // R_z(-theta) for position; the velocity transform subtracts omega x r.
  const rx =  c * state[0] + s * state[1];
  const ry = -s * state[0] + c * state[1];
  const rz =  state[2];
  const vx =  c * state[3] + s * state[4];
  const vy = -s * state[3] + c * state[4];
  const vz =  state[5];
  // v_ECEF = R_z(-theta) v_ECI - omega x r_ECEF.   omega = (0,0,omega_E).
  return [rx, ry, rz, vx + OMEGA_EARTH * ry, vy - OMEGA_EARTH * rx, vz];
}

/** J2000 -> ECI-rotating: rotate about +Z by (omega_E * (t - t0)) so the
 *  Earth wireframe stays in its t0 orientation throughout the trajectory.
 *  Useful for keeping a launch site "above" the camera. */
function j2000ToEciRotating(state: State6, t_offset_s: number): State6 {
  const theta = -OMEGA_EARTH * t_offset_s;
  const { r, v } = rotZ(theta,
    [state[0], state[1], state[2]],
    [state[3], state[4], state[5]],
  );
  // The frame rotates rigidly about +Z so the velocity Coriolis term is
  //   v_rot = R(theta) v - omega x r_rot.
  return [r[0], r[1], r[2], v[0] - OMEGA_EARTH * r[1], v[1] + OMEGA_EARTH * r[0], v[2]];
}

// --------------------------------------------------------------------------- //
//  Backend-assisted projections (EM_SYNODIC, SE_SYNODIC).  We batch the
//  whole trajectory in one /transform/states call.
// --------------------------------------------------------------------------- //

async function projectViaBackend(
  traj: Trajectory,
  frame: "EM_SYNODIC" | "SE_SYNODIC" | "ECEF",
  t0_tdb: number,
): Promise<Trajectory> {
  const direction =
    frame === "EM_SYNODIC" ? "to_synodic"
    : frame === "SE_SYNODIC" ? "to_se_synodic"
    : "to_ecef";
  const tr = await transformStates({
    direction,
    frame,
    t_tdb: t0_tdb,
    t_offsets_s: traj.t,
    states: traj.states,
  });
  if (frame === "EM_SYNODIC") {
    // Backend returns barycentric synodic; shift origin to Earth-center so
    // the central-body wireframe at (0,0,0) lines up.
    const xShift = EM_MU_FRONTEND * EM_LENGTH_M;
    return {
      t: traj.t,
      states: tr.states.map((s) => [s[0]! + xShift, s[1]!, s[2]!, s[3]!, s[4]!, s[5]!]),
    };
  }
  return { t: traj.t, states: tr.states };
}

// --------------------------------------------------------------------------- //
//  Public dispatcher.
// --------------------------------------------------------------------------- //

/** Project a J2000-Earth trajectory into the requested view frame.
 *
 *  For inertial / Earth-local frames the math is pure JS.  For rotating
 *  frames that need ephemerides (synodic) we round-trip through the
 *  backend's /transform/states endpoint.  Frames with no defined backend
 *  transform yet (LVLH, RIC_TRAJ, J2000_MOON) currently fall back to
 *  identity -- the placeholders are wired in so panel UI can be staged
 *  ahead of the transform itself. */
export async function projectTrajectory(
  traj: Trajectory,
  frame: ViewFrame,
  t0_tdb: number,
): Promise<Trajectory> {
  if (frame === "J2000_EARTH") return traj;
  if (frame === "ECEF") {
    return {
      t: traj.t,
      states: traj.states.map((s, i) =>
        j2000ToEcef(s as State6, t0_tdb + traj.t[i]!),
      ),
    };
  }
  if (frame === "ECI_ROTATING") {
    return {
      t: traj.t,
      states: traj.states.map((s, i) =>
        j2000ToEciRotating(s as State6, traj.t[i]!),
      ),
    };
  }
  if (frame === "EM_SYNODIC" || frame === "SE_SYNODIC") {
    return projectViaBackend(traj, frame, t0_tdb);
  }
  // J2000_MOON / LVLH / RIC_TRAJ -- not yet implemented end-to-end.  Return
  // identity so the editor still works; downstream code treats these as
  // "no-op so the J2000 view is what you see".
  return traj;
}

/** Round-trip self-check: project J2000 -> view -> J2000 and report the
 *  worst-case position and velocity error.  Used by `test_frames` in the
 *  front-end test suite. */
export async function frameRoundTripError(
  traj: Trajectory,
  frame: ViewFrame,
  t0_tdb: number,
): Promise<{ r_max_err: number; v_max_err: number }> {
  // Forward.
  const fwd = await projectTrajectory(traj, frame, t0_tdb);
  // Reverse via the explicit inverse for each local frame; backend frames
  // are tested separately via their direction="from_..." path.
  let inv: Trajectory;
  if (frame === "ECEF") {
    inv = {
      t: traj.t,
      states: fwd.states.map((s, i) => {
        const theta = gmstFromTdb(t0_tdb + fwd.t[i]!);
        const c = Math.cos(theta), s2 = Math.sin(theta);
        const r: Vec3 = [c * s[0]! - s2 * s[1]!,  s2 * s[0]! + c * s[1]!, s[2]!];
        // v_J2000 = R_z(theta) (v_ECEF + omega x r_ECEF).
        const vrx = s[3]! - OMEGA_EARTH * s[1]!;
        const vry = s[4]! + OMEGA_EARTH * s[0]!;
        const vrz = s[5]!;
        const v: Vec3 = [c * vrx - s2 * vry, s2 * vrx + c * vry, vrz];
        return [r[0], r[1], r[2], v[0], v[1], v[2]];
      }),
    };
  } else if (frame === "ECI_ROTATING") {
    inv = {
      t: traj.t,
      states: fwd.states.map((s, i) => {
        const theta = OMEGA_EARTH * fwd.t[i]!;
        const c = Math.cos(theta), s2 = Math.sin(theta);
        const r: Vec3 = [c * s[0]! - s2 * s[1]!,  s2 * s[0]! + c * s[1]!, s[2]!];
        const vrx = s[3]! + OMEGA_EARTH * s[1]!;
        const vry = s[4]! - OMEGA_EARTH * s[0]!;
        const v: Vec3 = [c * vrx - s2 * vry, s2 * vrx + c * vry, s[5]!];
        return [r[0], r[1], r[2], v[0], v[1], v[2]];
      }),
    };
  } else {
    inv = fwd;
  }
  let rMax = 0, vMax = 0;
  for (let i = 0; i < traj.states.length; i++) {
    const a = traj.states[i]!, b = inv.states[i]!;
    rMax = Math.max(rMax, Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!));
    vMax = Math.max(vMax, Math.hypot(a[3]! - b[3]!, a[4]! - b[4]!, a[5]! - b[5]!));
  }
  return { r_max_err: rMax, v_max_err: vMax };
}
