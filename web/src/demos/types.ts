// Demo-scenario data type.  A demo is a small recipe that fully specifies an
// editor state -- initial conditions, perturbation flags, maneuver list,
// integrator, and the view frame to render in -- so loading a demo gives the
// user a working starting point they can tweak instead of an opaque
// "look at this rendered trajectory".
//
// Demos pre-fill the editor; the canonical Apply pipeline does the rest.

import type { Vec3 } from "../api";
import type { BodyName } from "../constants";
import type { ViewFrame } from "../frames";

export type DemoIntegrator = "dop853" | "verlet" | "yoshida4";
export type DemoMode = "J2000" | "CR3BP";

export type DemoManeuver =
  | { kind: "impulsive"; t_offset_s: number; dv_ric: Vec3 }
  | {
      kind: "finite";
      t_offset_s: number;
      duration_s: number;
      thrust_n: number;
      isp_s: number;
      dir_ric: Vec3;
    };

/** Perturbation flags -- subset of EditorState's flat layout. */
export type DemoPerturbations = {
  j2?: boolean;
  jn_max?: number;
  drag?: boolean;
  drag_model?: "exponential" | "msis";
  srp?: boolean;
  third_body_moon?: boolean;
  third_body_sun?: boolean;
};

/** A fully specified scenario.  Most demos provide a J2000 Cartesian state
 *  via `r`/`v`; demos that work in CR3BP non-dim units provide `cr_state`
 *  and `cr_mu` instead.  Demos that fetch an IC from a solver / SPICE /
 *  TLE run their `setup()` first to resolve the state, then return the
 *  scenario for the editor to apply. */
export type DemoScenario = {
  id: string;
  name: string;
  description: string;
  body: BodyName;
  mode: DemoMode;
  // J2000 IC (mode === "J2000")
  r?: Vec3;
  v?: Vec3;
  // CR3BP IC (mode === "CR3BP")
  cr_state?: [number, number, number, number, number, number];
  cr_mu?: number;
  cr_tfin?: number;
  t0_tdb?: number;
  duration_s: number;
  steps?: number;
  initial_mass_kg?: number;
  integrator: DemoIntegrator;
  view_frame: ViewFrame;
  maneuvers?: DemoManeuver[];
  perturbations?: DemoPerturbations;
};

/** Demos that need to call solvers / SPICE / TLE before producing a state
 *  return a `DemoScenario` from `build()` -- the dispatcher awaits it. */
export type Demo = {
  id: string;
  name: string;
  description: string;
  build: () => Promise<DemoScenario> | DemoScenario;
};
