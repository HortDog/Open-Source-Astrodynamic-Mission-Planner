// Pure transforms on trajectory arrays: apside detection, position-buffer
// packing, and per-vertex colouring.  No DOM, no state — every function takes
// inputs and returns outputs only.

import type { Vec3 } from "./api";
import { C_BURN } from "./constants";

/** Find apsides: zero-crossings of the radial velocity dr/dt = (r.v)/|r|.
 *  More robust than triplet-extremum detection — won't pepper a near-circular
 *  orbit with markers from floating-point wobble.  Returns nothing for orbits
 *  whose radial span is below ~0.1% of the mean (effectively circular). */
export function findApses(
  states: number[][],
): Array<{ position: Vec3; isPeriapsis: boolean }> {
  const out: Array<{ position: Vec3; isPeriapsis: boolean }> = [];
  if (states.length < 3) return out;
  // Skip markers when the orbit is too circular to have a meaningful apse.
  let rMin = Infinity, rMax = 0;
  for (const s of states) {
    const r = Math.hypot(s[0]!, s[1]!, s[2]!);
    if (r < rMin) rMin = r;
    if (r > rMax) rMax = r;
  }
  if (rMax - rMin < 1e-3 * (rMax + rMin) * 0.5) return out;

  const rdot = (s: number[]) => {
    const r = Math.hypot(s[0]!, s[1]!, s[2]!);
    return (s[0]! * s[3]! + s[1]! * s[4]! + s[2]! * s[5]!) / r;
  };
  let prev = rdot(states[0]!);
  for (let i = 1; i < states.length; i++) {
    const cur = rdot(states[i]!);
    const s = states[i]!;
    // dr/dt goes negative -> positive : periapsis just crossed.
    // dr/dt goes positive -> negative : apoapsis just crossed.
    if (prev < 0 && cur >= 0) {
      out.push({ position: [s[0]!, s[1]!, s[2]!], isPeriapsis: true });
    } else if (prev > 0 && cur <= 0) {
      out.push({ position: [s[0]!, s[1]!, s[2]!], isPeriapsis: false });
    }
    prev = cur;
  }
  return out;
}

/** Pack an [r, v] state array into a flat Float32Array of xyz positions only. */
export function statesToPositions(states: number[][]): Float32Array<ArrayBuffer> {
  const out = new Float32Array(states.length * 3);
  for (let i = 0; i < states.length; i++) {
    const s = states[i]!;
    out[i * 3 + 0] = s[0]!;
    out[i * 3 + 1] = s[1]!;
    out[i * 3 + 2] = s[2]!;
  }
  return out;
}

/** Override colours for samples that fall inside a finite-burn window.
 *  Mutates `buf` in-place and returns it. */
export function applyBurnWindows(
  buf: Float32Array<ArrayBuffer>,
  times: number[],
  burns: Array<[number, number]>,   // [t_start, t_end] per burn
): Float32Array<ArrayBuffer> {
  for (let i = 0; i < times.length; i++) {
    const t = times[i]!;
    for (const [t0, t1] of burns) {
      if (t >= t0 && t <= t1) {
        buf[i * 3 + 0] = C_BURN[0];
        buf[i * 3 + 1] = C_BURN[1];
        buf[i * 3 + 2] = C_BURN[2];
        break;
      }
    }
  }
  return buf;
}

/** Build a per-vertex colour buffer that paints each segment of the trajectory
 *  in one of N phase colours. `phaseStarts` is the time threshold at which to
 *  switch to the next colour; `times` is the per-sample timestamp array. */
export function colorByPhases(
  times: number[],
  phaseStarts: number[],
  colors: ReadonlyArray<[number, number, number]>,
): Float32Array<ArrayBuffer> {
  const N = times.length;
  const out = new Float32Array(N * 3);
  let phase = 0;
  for (let i = 0; i < N; i++) {
    while (phase + 1 < phaseStarts.length && times[i]! >= phaseStarts[phase + 1]!) {
      phase++;
    }
    const c = colors[Math.min(phase, colors.length - 1)]!;
    out[i * 3 + 0] = c[0];
    out[i * 3 + 1] = c[1];
    out[i * 3 + 2] = c[2];
  }
  return out;
}
