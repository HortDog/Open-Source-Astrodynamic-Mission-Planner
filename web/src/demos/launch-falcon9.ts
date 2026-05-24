// Open-loop gravity-turn ascent from KSC LC-39A.  Loads the spaceport pad
// state into the editor and switches the view frame to ECEF so the user
// sees the ground-relative trajectory.  Note: this demo doesn't propagate
// the ascent itself (use the Launch panel for that) -- it just puts the
// editor in the right configuration to design a follow-on orbit insertion.

import { spaceportInitialState, findSpaceport } from "../spaceports";
import { utcToTdbSeconds } from "../time";
import type { Demo, DemoScenario } from "./types";

export const DEMO_LAUNCH_FALCON9: Demo = {
  id: "launch-falcon9",
  name: "10. Launch from KSC LC-39A (ECEF view)",
  description:
    "Vehicle on KSC LC-39A, azimuth 90° (due East), 7.8 km/s initial speed -- representative of a Falcon-9 at SECO.  View frame defaults to ECEF so you see the ground-relative trajectory.  Use the Launch panel for a real gravity-turn ascent profile.",
  build(): DemoScenario {
    const port = findSpaceport("ksc-39a")!;
    const t0 = utcToTdbSeconds("2026-06-15T13:00:00Z");
    const { r, v } = spaceportInitialState(port, t0, { azimuth_deg: 90, speed_m_s: 7800 });
    return {
      id: this.id, name: this.name, description: this.description,
      body: "EARTH", mode: "J2000",
      r, v,
      duration_s: 2 * 3600,   // 2 h: ~1.5 orbits
      t0_tdb: t0,
      steps: 800,
      integrator: "dop853",
      view_frame: "ECEF",
      perturbations: { j2: true, jn_max: 2 },
    };
  },
};
