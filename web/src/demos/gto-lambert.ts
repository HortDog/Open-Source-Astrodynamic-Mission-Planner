// LEO -> GTO insertion via a universal-variable Lambert solve.
// Demonstrates /optimize/lambert with a non-trivial transfer angle, and how
// the resulting v1 / v2 translate into RIC impulses at departure / arrival.

import { optimizeLambert } from "../api";
import { BODY, R_EARTH } from "../constants";
import type { Demo, DemoScenario } from "./types";

const R1 = R_EARTH + 500_000;
const R2 = R_EARTH + 35_786_000;   // GEO altitude
const TRANSFER_ANGLE_DEG = 175;
const TOF_S = 5 * 3600;            // 5 hours

export const DEMO_GTO_LAMBERT: Demo = {
  id: "gto-lambert",
  name: "4. GTO (Lambert)",
  description:
    "500 km LEO -> ~GTO via /optimize/lambert with Δν = 175° and TOF = 5 h.  Shows how Lambert converts a (r1, r2, TOF) BVP into v1, v2 -- and how a non-Hohmann transfer angle costs Δv.  Integrator: DOP853.",
  async build(): Promise<DemoScenario> {
    const mu = BODY.EARTH.mu;
    const r1: [number, number, number] = [R1, 0, 0];
    const ang = TRANSFER_ANGLE_DEG * Math.PI / 180;
    const r2: [number, number, number] = [R2 * Math.cos(ang), R2 * Math.sin(ang), 0];
    const lam = await optimizeLambert({ r1_m: r1, r2_m: r2, tof_s: TOF_S, mu, prograde: true });

    const v_dep_circ = Math.sqrt(mu / R1);
    // Δv1: lambert v1 minus the circular velocity at r1 (which is (0, v_circ, 0)).
    // r1 lies on +x so the local RIC basis at t=0 is R = +x, I = +y, C = +z.
    const dv1_ric: [number, number, number] = [
      lam.v1_m_s[0] - 0,
      lam.v1_m_s[1] - v_dep_circ,
      lam.v1_m_s[2] - 0,
    ];
    // No arrival burn -- we want to LEAVE the spacecraft on the transfer
    // ellipse so the user can see the resulting GTO.
    return {
      id: this.id, name: this.name, description: this.description,
      body: "EARTH", mode: "J2000",
      r: r1, v: [0, v_dep_circ, 0],
      duration_s: TOF_S * 1.05,
      steps: 2500,
      integrator: "dop853",
      view_frame: "J2000_EARTH",
      maneuvers: [
        { kind: "impulsive", t_offset_s: 0, dv_ric: dv1_ric },
      ],
    };
  },
};
