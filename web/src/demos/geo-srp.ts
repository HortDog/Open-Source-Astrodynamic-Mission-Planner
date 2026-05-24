// Geostationary slot with full perturbation menu: J2..J4, lunisolar
// third-body, conical penumbra SRP.  Long arc, Yoshida-4.

import { elementsToState, RAD } from "../kepler";
import { BODY } from "../constants";
import type { Demo, DemoScenario } from "./types";

export const DEMO_GEO_SRP: Demo = {
  id: "geo-srp",
  name: "11. GEO + SRP + lunisolar (Yoshida-4)",
  description:
    "Geostationary altitude (42 164 km) with J2..J4 + third-body Moon & Sun + cannonball SRP with conical (penumbra-aware) shadow.  7-day propagation.  Integrator: Yoshida-4 -- the right tool for any multi-day SRP-bound run where eclipse crossings would otherwise destabilize an adaptive integrator's step size.",
  build(): DemoScenario {
    const { r, v } = elementsToState(
      { a: 42_164_137, e: 0.0001, i: 0.1 * RAD, raan: 0, argp: 0, nu: 0 },
      BODY.EARTH.mu,
    );
    return {
      id: this.id, name: this.name, description: this.description,
      body: "EARTH", mode: "J2000",
      r, v,
      duration_s: 7 * 86400,
      steps: 10000,
      integrator: "yoshida4",
      view_frame: "J2000_EARTH",
      initial_mass_kg: 3000,
      perturbations: {
        j2: true, jn_max: 4,
        srp: true,
        third_body_moon: true, third_body_sun: true,
      },
    };
  },
};
