// LEO (200 km) -> ISS (408 km) two-impulse Hohmann transfer.
// Calls /optimize/hohmann for the canonical closed-form delta-v pair, then
// schedules them as RIC impulses at the apsis crossings.

import { optimizeHohmann } from "../api";
import { BODY, R_EARTH } from "../constants";
import type { Demo, DemoScenario } from "./types";

const R1 = R_EARTH + 200_000;
const R2 = R_EARTH + 408_000;

export const DEMO_LEO_TO_ISS_HOHMANN: Demo = {
  id: "leo-to-iss-hohmann",
  name: "2. LEO -> ISS (Hohmann)",
  description:
    "200 km LEO -> 408 km ISS circular via the optimal coplanar two-impulse Hohmann transfer.  Demonstrates /optimize/hohmann + impulsive RIC maneuvers.  Integrator: DOP853 (handles the fast geometry near each impulse).",
  async build(): Promise<DemoScenario> {
    const h = await optimizeHohmann({ r1_m: R1, r2_m: R2, mu: BODY.EARTH.mu });
    const v_dep = Math.sqrt(BODY.EARTH.mu / R1);
    return {
      id: this.id, name: this.name, description: this.description,
      body: "EARTH", mode: "J2000",
      r: [R1, 0, 0],
      v: [0, v_dep, 0],
      duration_s: h.transfer_time_s + 2 * Math.PI * Math.sqrt(R2 ** 3 / BODY.EARTH.mu) * 0.25,
      steps: 2400,
      integrator: "dop853",
      view_frame: "J2000_EARTH",
      maneuvers: [
        // Δv1 at periapsis of the transfer: purely in-track (prograde).
        { kind: "impulsive", t_offset_s: 0,                   dv_ric: [0, h.dv1_m_s, 0] },
        // Δv2 at apoapsis: also in-track.
        { kind: "impulsive", t_offset_s: h.transfer_time_s,   dv_ric: [0, h.dv2_m_s, 0] },
      ],
    };
  },
};
