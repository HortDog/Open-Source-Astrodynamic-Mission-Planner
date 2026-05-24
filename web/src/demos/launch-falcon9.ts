// Full open-loop gravity-turn ascent from a configured spaceport via the
// /launch endpoint.  The backend simulates ascent + atmospheric drag +
// apoapsis circularization in one shot.  The demo materializes the
// returned trajectory as a single-impulse "post-insertion state" so the
// editor's animated playback works without re-running the ascent.
//
// View frame defaults to ECEF so the ground track is the dominant visual.

import { runLaunchConfig } from "../api";
import { utcToTdbSeconds } from "../time";
import type { Demo, DemoScenario } from "./types";

const LAUNCH_EPOCH = "2026-06-15T13:00:00Z";

export const DEMO_LAUNCH_FALCON9: Demo = {
  id: "launch-falcon9",
  name: "10. Launch from KSC LC-39A (/launch + ECEF view)",
  description:
    "Open-loop gravity-turn ascent from Kennedy LC-39A via the /launch endpoint -- ascent + drag + apoapsis circularization in one call.  The returned post-insertion state is loaded into the editor for follow-on planning.  View frame: ECEF so the ground track is the headline visual.",
  async build(): Promise<DemoScenario> {
    const t0 = utcToTdbSeconds(LAUNCH_EPOCH);
    const res = await runLaunchConfig({
      vehicle: {
        dry_mass_kg: 12_000,
        prop_mass_kg: 200_000,
        thrust_n: 8_200_000,
        isp_s: 320,
        drag_area_m2: 10.5,
        drag_cd: 0.30,
      },
      site_id: "ksc-39a",
      azimuth_deg: 90,
      use_earth_rotation: true,
      t0_tdb: t0,
      pitch_start_alt_m: 1500,
      pitch_target_alt_m: 20_000,
      pitch_target_deg: 89,
      coast_after_burnout_s: 200,
      min_samples: 2500,
    });
    // Use the final state of the ascent as the editor IC, then propagate one
    // full circular orbit so the playback shows the inserted orbit; the
    // raw ascent trajectory is rendered separately by the Launch panel.
    const last = res.states[res.states.length - 1]!;
    return {
      id: this.id, name: this.name, description: this.description,
      body: "EARTH", mode: "J2000",
      r: [last[0]!, last[1]!, last[2]!],
      v: [last[3]!, last[4]!, last[5]!],
      duration_s: 2 * 3600,
      t0_tdb: t0 + res.t[res.t.length - 1]!,
      steps: 2400,
      integrator: "dop853",
      view_frame: "ECEF",
      perturbations: { j2: true, jn_max: 2 },
    };
  },
};
