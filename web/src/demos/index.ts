// Demo registry.  Each entry is a self-contained recipe that pre-fills the
// editor with a complete scenario (IC + maneuvers + perturbations +
// integrator + view frame).  The runner in main.ts iterates this list to
// build the demo dropdown, then invokes `build()` on selection.

import { DEMO_LEO_ISS } from "./leo-iss";
import { DEMO_LEO_TO_ISS_HOHMANN } from "./leo-to-iss-hohmann";
import { DEMO_LEO_TO_GEO_BIELLIPTIC } from "./leo-to-geo-bielliptic";
import { DEMO_GTO_LAMBERT } from "./gto-lambert";
import { DEMO_CISLUNAR_TLI } from "./cislunar-tli";
import { DEMO_LUNAR_HALO_CR3BP } from "./lunar-halo-cr3bp";
import { DEMO_WSB_CAPTURE } from "./wsb-capture";
import { DEMO_MULTIBURN_LEO_MEO } from "./multiburn-leo-meo";
import { DEMO_SSO_MSIS_DECAY } from "./sso-msis-decay";
import { DEMO_LAUNCH_FALCON9 } from "./launch-falcon9";
import { DEMO_GEO_SRP } from "./geo-srp";
import { DEMO_TLE_ISS } from "./tle-iss";
import type { Demo } from "./types";

export const DEMOS: readonly Demo[] = [
  DEMO_LEO_ISS,
  DEMO_LEO_TO_ISS_HOHMANN,
  DEMO_LEO_TO_GEO_BIELLIPTIC,
  DEMO_GTO_LAMBERT,
  DEMO_CISLUNAR_TLI,
  DEMO_LUNAR_HALO_CR3BP,
  DEMO_WSB_CAPTURE,
  DEMO_MULTIBURN_LEO_MEO,
  DEMO_SSO_MSIS_DECAY,
  DEMO_LAUNCH_FALCON9,
  DEMO_GEO_SRP,
  DEMO_TLE_ISS,
] as const;

export function findDemo(id: string): Demo | undefined {
  return DEMOS.find((d) => d.id === id);
}

export type { Demo, DemoScenario } from "./types";
