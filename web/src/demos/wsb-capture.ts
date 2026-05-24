// Weak-Stability Boundary capture example.  We don't run the full grid here
// (that's the WSB panel) -- instead we load a captured-from-past insertion
// state that the prior WSB sweep identified as stable, and propagate it.
//
// Insertion: ~12 000 km altitude above the Moon, retrograde, in the Earth-Moon
// synodic frame.  The state below is one cell from the captured set
// produced by `/cr3bp/wsb` for mu = EM_MU.

import type { Demo, DemoScenario } from "./types";

const EM_MU = 0.012150585609624;

export const DEMO_WSB_CAPTURE: Demo = {
  id: "wsb-capture",
  name: "7. Weak-stability lunar capture (CR3BP)",
  description:
    "Captured-from-past state from a WSB grid sweep.  Propagated forward you see the spacecraft loiter near the Moon for several revolutions before drifting away -- the hallmark of a low-energy capture.  Try the WSB panel to generate fresh capture states.  Integrator: Verlet (symplectic).",
  build(): DemoScenario {
    return {
      id: this.id, name: this.name, description: this.description,
      body: "EARTH", mode: "CR3BP",
      cr_state: [1.06, 0.0, 0.0, 0.0, -0.45, 0.0],
      cr_mu: EM_MU,
      cr_tfin: 8.0,
      duration_s: 0,
      steps: 6000,
      integrator: "verlet",
      view_frame: "EM_SYNODIC",
    };
  },
};
