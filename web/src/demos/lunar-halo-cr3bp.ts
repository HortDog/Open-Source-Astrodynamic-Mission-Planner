// EML2 planar Lyapunov orbit via differential correction.
// Calls /cr3bp/periodic-orbit to converge the IC and period, then loads the
// resulting state into the CR3BP propagator with Verlet (symplectic =
// energy-conserving over many revs).

import { cr3bpPeriodicOrbit } from "../api";
import type { Demo, DemoScenario } from "./types";

const EM_MU = 0.012150585609624;  // mirror of backend EM_MU

export const DEMO_LUNAR_HALO_CR3BP: Demo = {
  id: "lunar-halo-cr3bp",
  name: "6. EML2 planar Lyapunov (CR3BP + DC)",
  description:
    "Planar Lyapunov orbit around Earth-Moon L2, converged via /cr3bp/periodic-orbit differential correction.  Propagated in CR3BP non-dim units with Verlet -- symplectic, so the Jacobi constant stays bounded over many revolutions.",
  async build(): Promise<DemoScenario> {
    const orbit = await cr3bpPeriodicOrbit({ family: "lyapunov", L_point: 2, Ax: 0.05, mu: EM_MU });
    return {
      id: this.id, name: this.name, description: this.description,
      body: "EARTH", mode: "CR3BP",
      cr_state: orbit.state0 as [number, number, number, number, number, number],
      cr_mu: EM_MU,
      cr_tfin: 3 * orbit.period,   // three full revolutions
      duration_s: 0,                // CR3BP path ignores duration_s; uses cr_tfin
      steps: 5000,
      integrator: "verlet",
      view_frame: "EM_SYNODIC",
    };
  },
};
