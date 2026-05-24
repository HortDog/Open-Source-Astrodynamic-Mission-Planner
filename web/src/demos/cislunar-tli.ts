// Cislunar TLI: 200 km LEO -> lunar SOI in 3.5 days.
// Uses Lambert for the transfer + the real Moon ephemeris from SPICE as the
// target point.  Propagated with J2 + third-body Moon enabled so the user
// sees the full perturbed arc (vs the unperturbed Lambert prediction).

import { optimizeLambert, spiceState } from "../api";
import { BODY, R_EARTH } from "../constants";
import { utcToTdbSeconds } from "../time";
import type { Demo, DemoScenario } from "./types";

const TLI_EPOCH = "2026-01-01T00:00:00Z";
const TOF_S = 3.5 * 86400;

export const DEMO_CISLUNAR_TLI: Demo = {
  id: "cislunar-tli",
  name: "5. Cislunar TLI (Lambert + 3rd-body Moon)",
  description:
    "200 km LEO -> lunar SOI in 3.5 days via Lambert (warm-start), then propagated with J2 + third-body Moon active so the perturbed arc differs visibly from the unperturbed Lambert prediction.  Integrator: DOP853.  Requires SPICE.",
  async build(): Promise<DemoScenario> {
    const mu = BODY.EARTH.mu;
    const moon = await spiceState("MOON", TLI_EPOCH, "EARTH", "J2000");
    const r1: [number, number, number] = [R_EARTH + 200_000, 0, 0];
    const v_dep_circ = Math.sqrt(mu / (R_EARTH + 200_000));
    const lam = await optimizeLambert({
      r1_m: r1, r2_m: moon.r as [number, number, number], tof_s: TOF_S, mu, prograde: true,
    });
    const dv1_ric: [number, number, number] = [
      lam.v1_m_s[0],
      lam.v1_m_s[1] - v_dep_circ,
      lam.v1_m_s[2],
    ];
    return {
      id: this.id, name: this.name, description: this.description,
      body: "EARTH", mode: "J2000",
      r: r1, v: [0, v_dep_circ, 0],
      duration_s: TOF_S * 1.05,
      t0_tdb: utcToTdbSeconds(TLI_EPOCH),
      steps: 5000,
      integrator: "dop853",
      view_frame: "J2000_EARTH",
      perturbations: { j2: true, jn_max: 2, third_body_moon: true },
      maneuvers: [
        { kind: "impulsive", t_offset_s: 0, dv_ric: dv1_ric },
      ],
    };
  },
};
