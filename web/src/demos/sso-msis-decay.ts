// Sun-synchronous orbit with MSIS drag over 30 days.  Long, drag-bound arc:
// Yoshida-4 keeps the energy budget honest even though drag is technically
// non-conservative (the symplecticity bound is for separable Hamiltonians).

import { elementsToState, RAD } from "../kepler";
import { BODY } from "../constants";
import type { Demo, DemoScenario } from "./types";

export const DEMO_SSO_MSIS_DECAY: Demo = {
  id: "sso-msis-decay",
  name: "9. SSO + MSIS drag (30-day decay)",
  description:
    "500 km Sun-synchronous orbit with NRLMSISE atmospheric drag enabled.  30-day propagation -- watch the semi-major axis decay.  Integrator: Yoshida-4 (symplectic, well-suited to long arcs with weak dissipation).  Requires pymsis on the backend.",
  build(): DemoScenario {
    const { r, v } = elementsToState(
      { a: 6_878_137, e: 0.001, i: 97.78 * RAD, raan: 0, argp: 0, nu: 0 },
      BODY.EARTH.mu,
    );
    return {
      id: this.id, name: this.name, description: this.description,
      body: "EARTH", mode: "J2000",
      r, v,
      duration_s: 30 * 86400,
      steps: 12000,
      integrator: "yoshida4",
      view_frame: "J2000_EARTH",
      initial_mass_kg: 250,
      perturbations: { j2: true, jn_max: 4, drag: true, drag_model: "msis" },
    };
  },
};
