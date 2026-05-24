// Circular LEO at ISS altitude / inclination.  Bare propagation -- no
// maneuvers, no perturbations.  Toggle J2 in the editor to see how the
// argument-of-perigee drift looks; flip the view frame to ECEF to watch
// the ground track.

import { elementsToState, RAD } from "../kepler";
import { BODY } from "../constants";
import type { Demo, DemoScenario } from "./types";

const PERIOD_S_ISS = 2 * Math.PI * Math.sqrt(Math.pow(6_778_137, 3) / BODY.EARTH.mu);

export const DEMO_LEO_ISS: Demo = {
  id: "leo-iss",
  name: "1. Circular LEO (ISS-like)",
  description:
    "408 km circular at 51.6° inclination.  No maneuvers.  Best integrator: DOP853 (short arc, no special structure).  Try toggling J2 to see the perigee drift, or switch the View frame to ECEF to see the ground track.",
  build(): DemoScenario {
    const a = 6_778_137;
    const { r, v } = elementsToState(
      { a, e: 0.0003, i: 51.6 * RAD, raan: 0, argp: 0, nu: 0 },
      BODY.EARTH.mu,
    );
    return {
      id: this.id, name: this.name, description: this.description,
      body: "EARTH", mode: "J2000",
      r, v,
      duration_s: 2 * PERIOD_S_ISS,
      steps: 1500,
      integrator: "dop853",
      view_frame: "J2000_EARTH",
    };
  },
};
