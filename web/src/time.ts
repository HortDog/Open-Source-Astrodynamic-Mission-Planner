// UTC <-> TDB second conversions used by the editor's epoch field and the
// playback engine.  Mirrors the back-end conventions in `oamp.timescales` but
// uses a fixed TT - UTC offset; precise leap seconds are re-derived server-
// side from the SPICE LSK kernel.

/** J2000 epoch in UTC milliseconds (2000-01-01T11:58:55.816Z). */
export const J2000_UTC_MS = Date.UTC(2000, 0, 1, 11, 58, 55, 816);

/** Approximate TT - UTC offset: 32.184 s (TT-TAI) + 37 s leap seconds for
 *  post-2017 dates.  Good to ~1 s, which is well below the editor's UX
 *  resolution.  The back-end uses the SPICE LSK kernel for sub-second
 *  fidelity when it matters. */
export const TT_UTC_OFFSET_S = 69.184;

/** Convert an ISO-ish "YYYY-MM-DDTHH:MM:SS" UTC string to TDB seconds since J2000.
 *  Returns 0 for empty input. */
export function utcToTdbSeconds(utc: string): number {
  if (!utc) return 0;
  const ms = Date.parse(utc.endsWith("Z") ? utc : utc + "Z");
  if (!Number.isFinite(ms)) return 0;
  return (ms - J2000_UTC_MS) / 1000 + TT_UTC_OFFSET_S;
}

/** Inverse of utcToTdbSeconds: TDB seconds -> "YYYY-MM-DDTHH:MM:SS" (UTC). */
export function tdbSecondsToUtcInput(tdb: number): string {
  if (!Number.isFinite(tdb) || tdb === 0) return "";
  const utcMs = (tdb - TT_UTC_OFFSET_S) * 1000 + J2000_UTC_MS;
  const d = new Date(utcMs);
  // Keep to seconds resolution and strip the trailing "Z" / ".000" for datetime-local.
  return d.toISOString().slice(0, 19);
}

/** Render mission time in the largest readable unit (seconds -> hours -> days). */
export function formatSimTime(t: number): string {
  if (!Number.isFinite(t)) return "—";
  const a = Math.abs(t);
  if (a < 600)    return `${t.toFixed(0)} s`;
  if (a < 7200)   return `${(t / 60).toFixed(1)} min`;
  if (a < 172800) return `${(t / 3600).toFixed(2)} h`;
  return `${(t / 86400).toFixed(2)} d`;
}
