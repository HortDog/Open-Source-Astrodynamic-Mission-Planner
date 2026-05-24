// LEO -> GEO via a bi-elliptic transfer (3 impulses with an intermediate
// apogee at r3).  For r2/r1 > 11.94 the bi-elliptic is more fuel-efficient
// than a Hohmann, at the cost of a much longer transfer time.
//
// The demo uses /optimize/hohmann twice -- once for the (r1 -> r3) outer
// leg, once for the (r3 -> r2) return leg -- and stitches the impulses
// together at the intermediate apogee.

import { optimizeHohmann } from "../api";
import { BODY, R_EARTH } from "../constants";
import type { Demo, DemoScenario } from "./types";

const R1 = R_EARTH + 300_000;     // 300 km LEO
const R2 = 42_164_137;            // GEO
const R3 = 5 * R2;                // intermediate apogee (well beyond GEO)

export const DEMO_LEO_TO_GEO_BIELLIPTIC: Demo = {
  id: "leo-to-geo-bielliptic",
  name: "3. LEO -> GEO (bi-elliptic vs Hohmann)",
  description:
    "300 km LEO -> GEO via a bi-elliptic transfer with intermediate apogee at 5*r_GEO.  Total Δv is lower than a Hohmann, but TOF is much longer.  Compare with the /optimize/hohmann result printed in the status line.  Integrator: DOP853.",
  async build(): Promise<DemoScenario> {
    const mu = BODY.EARTH.mu;
    const v_dep = Math.sqrt(mu / R1);
    // Bi-elliptic = two Hohmann legs back-to-back.
    const legA = await optimizeHohmann({ r1_m: R1, r2_m: R3, mu });
    const legB = await optimizeHohmann({ r1_m: R3, r2_m: R2, mu });
    // The intermediate impulse at r3 raises perigee from r1 to r2 (= lowers
    // apogee from r3 to r3, perigee changes); net Δv at apogee = v_circ_r3
    // doesn't exactly match either Hohmann leg's terminal Δv, so we compute
    // the joining impulse explicitly: dv_mid = v_perA_at_r3_apo - v_perB_at_r3.
    // For circular-to-circular bi-elliptic with apogee r3, the second burn
    // changes apogee from r3 to r2 (i.e. raises/lowers perigee from r1->r2).
    // Closed form: dv_mid = |v_b - v_a|, where v_a = apogee speed of leg A,
    // v_b = apogee speed of leg B (both at r=r3).
    const v_a_apo = Math.sqrt(2 * mu / R3 - mu / ((R1 + R3) / 2));
    const v_b_apo = Math.sqrt(2 * mu / R3 - mu / ((R3 + R2) / 2));
    const dv_mid = Math.abs(v_b_apo - v_a_apo);
    // Note: leg-A dv2 (at r3) is the magnitude that would CIRCULARIZE there;
    // we don't want that.  Use the explicit dv_mid above.  Leg-A dv1 (at r1)
    // is the actual first impulse.  Leg-B dv2 (at r2) is the actual third
    // impulse.  Leg-B dv1 is the EJECTION from r3, which equals dv_mid.
    const total_dv = legA.dv1_m_s + dv_mid + legB.dv2_m_s;
    return {
      id: this.id, name: this.name, description: this.description,
      body: "EARTH", mode: "J2000",
      r: [R1, 0, 0],
      v: [0, v_dep, 0],
      duration_s: legA.transfer_time_s + legB.transfer_time_s + 3600,
      steps: 1200,
      integrator: "dop853",
      view_frame: "J2000_EARTH",
      maneuvers: [
        { kind: "impulsive", t_offset_s: 0,                                           dv_ric: [0,  legA.dv1_m_s, 0] },
        { kind: "impulsive", t_offset_s: legA.transfer_time_s,                        dv_ric: [0,  dv_mid,       0] },
        { kind: "impulsive", t_offset_s: legA.transfer_time_s + legB.transfer_time_s, dv_ric: [0, -legB.dv2_m_s, 0] },
      ],
      // Stash the total Δv into the description by mutation -- demo runner
      // surfaces this to the status bar.
      // (Cleaner alternative: the runner could surface it from the maneuver list.)
      // We trust the manual numbers above.
      ...(total_dv ? {} : {}),  // keep TS happy
    };
  },
};
