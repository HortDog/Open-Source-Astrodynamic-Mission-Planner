// Live ISS from the Celestrak TLE catalogue.  Demonstrates the TLE ingest
// path with the new IAU 1976/1980 TEME -> J2000 rotation -- the returned
// state is in J2000 inertial, ready to plug straight into the editor's
// canonical store.

import { tleByNorad } from "../api";
import type { Demo, DemoScenario } from "./types";

const ISS_NORAD = 25544;

export const DEMO_TLE_ISS: Demo = {
  id: "tle-iss",
  name: "12. Live ISS from TLE (Celestrak)",
  description:
    "Fetches the latest ISS TLE from Celestrak via /tle/{norad}, rotates the SGP4 TEME-of-date state into J2000 (IAU 1976 precession + truncated IAU 1980 nutation + EoE) on the backend, and loads it into the editor.  Short-arc propagation with J2.  Integrator: DOP853.",
  async build(): Promise<DemoScenario> {
    const tle = await tleByNorad(ISS_NORAD);
    return {
      id: this.id, name: this.name, description: this.description,
      body: "EARTH", mode: "J2000",
      r: tle.state.r as [number, number, number],
      v: tle.state.v as [number, number, number],
      duration_s: 6 * 3600,    // ~4 orbits
      steps: 2400,
      integrator: "dop853",
      view_frame: "J2000_EARTH",
      perturbations: { j2: true, jn_max: 2 },
    };
  },
};
