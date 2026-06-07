// three.js renderer with orbit camera. Lines are drawn with the WebGPU
// fat-line addon (LineSegments2 + Line2NodeMaterial) so width is controllable
// in pixels. Occluded lines (behind the central body) render dashed. +Z is the
// celestial pole.
//
// The renderer auto-selects a WebGPU backend when the browser supports it and
// transparently falls back to WebGL2 otherwise — `kind` reports which backend
// actually came up. The previous hand-rolled WebGPU path left non-WebGPU
// browsers with a blank canvas; three.js's fallback is the whole reason for
// this module.

import {
  Color,
  DynamicDrawUsage,
  GreaterDepth,
  Group,
  InstancedInterleavedBuffer,
  InterleavedBufferAttribute,
  LessEqualDepth,
  Line2NodeMaterial,
  Mesh,
  MeshBasicNodeMaterial,
  PerspectiveCamera,
  Scene,
  SphereGeometry,
  Vector2,
  WebGPURenderer,
} from "three/webgpu";
import { LineSegments2 } from "three/addons/lines/webgpu/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";

import { GRATICULE } from "./earth-coastline";

type LatLon = readonly [number, number];

export type Renderer = {
  readonly kind: "webgpu" | "webgl2-fallback" | "none";
  setSceneScale(metersPerUnit: number): void;
  /** Set the central-body equatorial radius and (optionally) polar radius
   *  for an oblate spheroid. When `polarRadiusMeters` is omitted or equal
   *  to `radiusMeters` the body renders as a true sphere (back-compat).
   *  Passing `body: "EARTH"` overlays the equator/meridian graticule plus
   *  any coastline data that's been loaded via `setEarthCoastline`. Any
   *  other value clears that overlay. */
  setCentralBody(
    radiusMeters: number,
    body?: "EARTH" | "MOON",
    polarRadiusMeters?: number,
  ): void;
  /** Provide real-world coastline polylines (lat/lon pairs in degrees) for
   *  the Earth overlay. The buffer is rebuilt immediately if the central body
   *  is already Earth; otherwise the data is cached for the next Earth view.
   *  Pass `null` to clear back to graticule-only. */
  setEarthCoastline(polylines: ReadonlyArray<ReadonlyArray<readonly [number, number]>> | null): void;
  /** Rotate the central-body wireframe + coastline about the body's pole
   *  (+Z axis) by `theta` radians. In an inertial view this is GMST; in a
   *  body-fixed or synodic view it should be 0. The buffers are rebuilt
   *  lazily — repeated calls within ~0.5° of the previous value are ignored
   *  to keep the upload churn off the hot path. */
  setCentralBodyOrientation(theta: number): void;
  drawTrajectory(
    positions: Float32Array<ArrayBuffer>,
    colors?: Float32Array<ArrayBuffer>,
    future?: {
      positions: Float32Array<ArrayBuffer>;
      colors?: Float32Array<ArrayBuffer>;
    },
  ): void;
  /** Place a spacecraft marker at the given inertial position (m). When a
   *  velocity (m/s) is supplied the three arms align with the RIC frame
   *  (red=radial, green=in-track, cyan=cross-track). Pass null to hide.
   *  Size auto-scales to ~3% of the current scene scale. */
  setMarker(
    position: [number, number, number] | null,
    velocity?: [number, number, number] | null,
    color?: [number, number, number],
  ): void;
  /** Render an off-centre body (e.g. the Moon at its inertial position) as a
   *  small wireframe sphere.  Pass null position to hide. */
  setSecondaryBody(
    position: [number, number, number] | null,
    radius: number,
    color?: [number, number, number],
  ): void;
  /** Point the orbit camera at the given world-space target (m). The camera
   *  yaw/pitch/distance still orbit it. Pass null to recenter on (0,0,0). */
  setCameraTarget(target: [number, number, number] | null): void;
  /** Draw apse markers (periapsis/apoapsis crosses) along the active orbit.
   *  Pass an empty array to clear. */
  setApses(apses: ReadonlyArray<{ position: [number, number, number]; isPeriapsis: boolean }>): void;
  /** Draw Lagrange-point markers as labelled ✕ glyphs at the given positions.
   *  Each entry includes a 1-2 character label ("L1".."L5") rendered in the
   *  marker colour.  Pass an empty array to clear. */
  setLagrangePoints(points: ReadonlyArray<{ position: [number, number, number]; label: string }>): void;
  /** Draw a bundle of trajectories (manifold tubes) as faint coloured lines.
   *  Each tube is a flat ``[x,y,z, x,y,z, ...]`` Float32Array.  Pass an empty
   *  array to clear. */
  setManifoldTubes(tubes: ReadonlyArray<Float32Array<ArrayBuffer>>, color?: [number, number, number]): void;
  resize(): void;
};

const LINE_WIDTH = 6; // pixels

// Global draw order. The depth-only occluder sphere (renderOrder -1) goes
// first, then all dotted occluded passes, then all solid visible passes, so
// foreground solids cover background dotted lines. "always" overlays sit above
// everything with renderOrder >= 10.
const OCCLUDED_RENDER_ORDER = 0;
const VISIBLE_RENDER_ORDER = 1;

function nullRenderer(kind: "none" | "webgl2-fallback" = "none"): Renderer {
  return {
    kind,
    setSceneScale:             () => {},
    setCentralBody:            () => {},
    setEarthCoastline:         () => {},
    setCentralBodyOrientation: () => {},
    drawTrajectory:            () => {},
    setMarker:        () => {},
    setSecondaryBody: () => {},
    setCameraTarget:  () => {},
    setApses:           () => {},
    setLagrangePoints:  () => {},
    setManifoldTubes:   () => {},
    resize:             () => {},
  };
}

const TRAJ_COLOR:   [number, number, number] = [0.18, 1.00, 0.08]; // bright phosphor
// Central body rendered in gray
const BODY_COLOR:   [number, number, number] = [0.50, 0.50, 0.50]; // gray
const BODY_EQ_CLR:  [number, number, number] = [0.60, 0.60, 0.60]; // equator highlight (lighter gray)
const AXIS_COLORS: ReadonlyArray<[number, number, number]> = [
  [1.00, 0.06, 0.02], // +X  red
  [0.15, 1.00, 0.10], // +Y  green
  [0.00, 0.70, 1.00], // +Z  cyan
];

// --------------------------------------------------------------------------- //
//  Geometry builders. These emit a "segment list": an interleaved
//  position+color buffer with stride 6 where every consecutive pair of
//  vertices is one line segment ( [ax,ay,az, ar,ag,ab, bx,by,bz, br,bg,bb] ).
//  This matches the layout LineSegmentsGeometry consumes once split into
//  separate position/color arrays.
// --------------------------------------------------------------------------- //

// Split an interleaved (pos+color, stride 6) segment list into the separate
// position and color Float32Arrays that LineSegmentsGeometry expects.
function splitSegList(
  data: Float32Array<ArrayBuffer>,
): { pos: Float32Array; col: Float32Array } {
  const n = data.length / 6; // vertices
  const pos = new Float32Array(n * 3);
  const col = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    pos[i * 3]     = data[i * 6]!;
    pos[i * 3 + 1] = data[i * 6 + 1]!;
    pos[i * 3 + 2] = data[i * 6 + 2]!;
    col[i * 3]     = data[i * 6 + 3]!;
    col[i * 3 + 1] = data[i * 6 + 4]!;
    col[i * 3 + 2] = data[i * 6 + 5]!;
  }
  return { pos, col };
}

// Convert a line-strip (N positions + optional N colors) into a segment list.
function stripToSegList(
  pos: Float32Array<ArrayBuffer>,
  cols: Float32Array<ArrayBuffer> | undefined,
  defCol: [number, number, number],
): Float32Array<ArrayBuffer> {
  const n    = pos.length / 3;
  const segs = Math.max(0, n - 1);
  const out  = new Float32Array(segs * 2 * 6);
  let o = 0;
  for (let s = 0; s < segs; s++) {
    const ia = s, ib = s + 1;
    const col = (idx: number): [number, number, number] =>
      cols ? [cols[idx * 3]!, cols[idx * 3 + 1]!, cols[idx * 3 + 2]!] : defCol;
    const ca = col(ia), cb = col(ib);
    out[o++] = pos[ia * 3]!; out[o++] = pos[ia * 3 + 1]!; out[o++] = pos[ia * 3 + 2]!;
    out[o++] = ca[0]; out[o++] = ca[1]; out[o++] = ca[2];
    out[o++] = pos[ib * 3]!; out[o++] = pos[ib * 3 + 1]!; out[o++] = pos[ib * 3 + 2]!;
    out[o++] = cb[0]; out[o++] = cb[1]; out[o++] = cb[2];
  }
  return out;
}

// Wireframe sphere: parallels + meridians as a segment list.
function buildSphere(
  r_eq: number,
  r_pol = r_eq,
  parallels = 18,
  meridians = 36,
  ringSegs = 72 * 2,
  meridianSegs = 36 * 2,
): Float32Array<ArrayBuffer> {
  // Oblate spheroid: equator at radius r_eq, poles at ±r_pol. Earth has
  // a ~0.3% flattening that is visible at the right zoom; for bodies
  // where r_pol == r_eq this reduces to the previous sphere geometry.
  const verts: number[] = [];
  for (let p = 1; p < parallels; p++) {
    const phi = -Math.PI / 2 + (p / parallels) * Math.PI;
    const c   = Math.abs(phi) < 1e-9 ? BODY_EQ_CLR : BODY_COLOR;
    const cz  = r_pol * Math.sin(phi), cr = r_eq * Math.cos(phi);
    for (let i = 0; i < ringSegs; i++) {
      const t1 = (i / ringSegs) * 2 * Math.PI;
      const t2 = ((i + 1) / ringSegs) * 2 * Math.PI;
      verts.push(cr * Math.cos(t1), cr * Math.sin(t1), cz, c[0], c[1], c[2]);
      verts.push(cr * Math.cos(t2), cr * Math.sin(t2), cz, c[0], c[1], c[2]);
    }
  }
  const c = BODY_COLOR;
  for (let m = 0; m < meridians; m++) {
    const t  = (m / meridians) * 2 * Math.PI;
    const ct = Math.cos(t), st = Math.sin(t);
    for (let i = 0; i < meridianSegs; i++) {
      const p1 = -Math.PI / 2 + (i / meridianSegs) * Math.PI;
      const p2 = -Math.PI / 2 + ((i + 1) / meridianSegs) * Math.PI;
      const r1 = r_eq * Math.cos(p1), z1 = r_pol * Math.sin(p1);
      const r2 = r_eq * Math.cos(p2), z2 = r_pol * Math.sin(p2);
      verts.push(r1 * ct, r1 * st, z1, c[0], c[1], c[2]);
      verts.push(r2 * ct, r2 * st, z2, c[0], c[1], c[2]);
    }
  }
  return new Float32Array(verts);
}

// Axes as a segment list.
function buildAxes(len: number): Float32Array<ArrayBuffer> {
  const out = new Float32Array(3 * 2 * 6);
  let o = 0;
  for (let i = 0; i < 3; i++) {
    const c = AXIS_COLORS[i]!;
    out[o++] = 0; out[o++] = 0; out[o++] = 0;
    out[o++] = c[0]; out[o++] = c[1]; out[o++] = c[2];
    out[o++] = i === 0 ? len : 0;
    out[o++] = i === 1 ? len : 0;
    out[o++] = i === 2 ? len : 0;
    out[o++] = c[0]; out[o++] = c[1]; out[o++] = c[2];
  }
  return out;
}

// --------------------------------------------------------------------------- //
//  ThickLines — wraps a LineSegmentsGeometry shared by one or two
//  LineSegments2 meshes. A "visible" mesh (depthFunc less-equal, optionally
//  dashed) plus an optional "occluded" mesh (depthFunc greater, dashed) that
//  reproduces the dotted look of lines hidden behind the central body.
//  "always" lines drop depth testing entirely and float on top.
// --------------------------------------------------------------------------- //

// `@types/three` doesn't surface the fat-line `resolution` field that
// Line2NodeMaterial inherits from LineMaterial's defaults at runtime.
type FatLineMaterial = Line2NodeMaterial & {
  resolution: Vector2;
};

type ThickOpts = {
  occluded?: boolean;       // add a dotted greater-depth pass
  dashedVisible?: boolean;  // dot the visible pass too (future trajectory)
  always?: boolean;         // no depth test, render on top
  renderOrder?: number;
};

// Line2NodeMaterial's shader-based dashing is non-functional under the WebGPU
// backend in three r184 (the dash discard is flagged "todo - FIX" upstream and
// renders solid). We fake the dotted look by decimating the segment list — keep
// DOT_ON segments, drop DOT_OFF — which is backend-independent. The cut is
// index-based, so denser-sampled stretches get finer dots; good enough for the
// occluded-line and future-trajectory cues.
const DOT_ON = 1;
const DOT_OFF = 3;

function decimateSegList(
  pos: Float32Array,
  col: Float32Array,
  segs: number,
): { pos: Float32Array; col: Float32Array; segs: number } {
  const period = DOT_ON + DOT_OFF;
  let kept = 0;
  for (let s = 0; s < segs; s++) if (s % period < DOT_ON) kept++;
  const p = new Float32Array(kept * 6);
  const c = new Float32Array(kept * 6);
  let o = 0;
  for (let s = 0; s < segs; s++) {
    if (s % period >= DOT_ON) continue;
    p.set(pos.subarray(s * 6, s * 6 + 6), o);
    c.set(col.subarray(s * 6, s * 6 + 6), o);
    o += 6;
  }
  return { pos: p, col: c, segs: kept };
}

// One pass = one fat-line mesh backed by preallocated, dynamically-updated
// instance buffers. We update the buffers IN PLACE (writeBuffer) and control
// how many segments draw via `geometry.instanceCount`, rather than calling the
// addon's setPositions/setColors which allocate fresh buffers every frame.
// The latter corrupts three.js's WebGPU instance-buffer state — when a buffer
// grows, the colour buffer's GPU allocation is left at its first (often tiny)
// size, which invalidates the command buffer and freezes the renderer. Buffers
// only ever grow (capacity doubles), and growth recreates the attributes once.
class LinePass {
  readonly mesh: LineSegments2;
  private geom: LineSegmentsGeometry;
  private capacity = 0;       // segments
  private posBuf: InstancedInterleavedBuffer | null = null; // stride 6: xyz xyz
  private colBuf: InstancedInterleavedBuffer | null = null; // stride 6: rgb rgb

  constructor(parent: Group, mat: FatLineMaterial, renderOrder: number, readonly dotted: boolean) {
    this.geom = new LineSegmentsGeometry();
    this.mesh = new LineSegments2(this.geom, mat);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = renderOrder;
    this.mesh.visible = false;
    parent.add(this.mesh);
  }

  // Growth allocates a FRESH geometry rather than enlarging the live one.
  // three.js's WebGPU backend won't resize an instanced buffer's GPU storage
  // in place (the colour buffer in particular stays at its first size, which
  // invalidates the command buffer), and disposing the live geometry would
  // free buffers still referenced by an in-flight frame. A new geometry side-
  // steps both: its buffers are sized once and only ever written in place. The
  // old geometry is left for GC — growth is rare (capacity doubles).
  private ensureCapacity(segs: number): void {
    if (segs <= this.capacity) return;
    const cap = Math.max(segs, this.capacity * 2, 64);
    const mk = (): InstancedInterleavedBuffer => {
      const b = new InstancedInterleavedBuffer(new Float32Array(cap * 6), 6, 1);
      b.setUsage(DynamicDrawUsage);
      return b;
    };
    const geom = new LineSegmentsGeometry();
    this.posBuf = mk();
    this.colBuf = mk();
    geom.setAttribute("instanceStart",      new InterleavedBufferAttribute(this.posBuf, 3, 0));
    geom.setAttribute("instanceEnd",        new InterleavedBufferAttribute(this.posBuf, 3, 3));
    geom.setAttribute("instanceColorStart", new InterleavedBufferAttribute(this.colBuf, 3, 0));
    geom.setAttribute("instanceColorEnd",   new InterleavedBufferAttribute(this.colBuf, 3, 3));
    this.geom = geom;
    this.mesh.geometry = geom;
    this.capacity = cap;
  }

  /** `pos`/`col` are deinterleaved arrays of length segs*6 (xyz xyz / rgb rgb). */
  set(pos: Float32Array, col: Float32Array, segs: number): void {
    if (this.dotted) {
      const d = decimateSegList(pos, col, segs);
      pos = d.pos; col = d.col; segs = d.segs;
    }
    if (segs === 0) { this.clear(); return; }
    this.ensureCapacity(segs);
    const pb = this.posBuf!, cb = this.colBuf!;
    pb.array.set(pos.subarray(0, segs * 6));
    cb.array.set(col.subarray(0, segs * 6));
    pb.needsUpdate = true; cb.needsUpdate = true;
    this.geom.instanceCount = segs;
    this.mesh.visible = true;
  }

  clear(): void {
    this.geom.instanceCount = 0;
    this.mesh.visible = false;
  }
}

class ThickLines {
  private readonly passes: LinePass[] = [];
  readonly materials: FatLineMaterial[] = [];

  constructor(parent: Group, resolution: Vector2, opts: ThickOpts = {}) {
    const mkMat = (dim: boolean): FatLineMaterial => {
      const m = new Line2NodeMaterial({ vertexColors: true }) as FatLineMaterial;
      m.linewidth = LINE_WIDTH;
      m.worldUnits = false;
      m.resolution = resolution;
      if (dim) m.color = new Color(0.5, 0.5, 0.5); // multiplies vertex colors
      if (opts.always) { m.depthTest = false; m.depthWrite = false; }
      return m;
    };
    // three sorts opaque objects by depth within a renderOrder, which doesn't
    // preserve the old renderer's fixed draw order. We must draw every occluded
    // (greater-depth, no depth write) dotted pass BEFORE every visible solid
    // pass, otherwise a background dotted line can paint over a foreground solid
    // one (occluded lines appearing "on top"). Visible passes write depth and
    // so cover the dotted passes wherever the solid line is actually in front.
    // "always" overlays (markers/axes) keep their explicit high renderOrder.
    const visOrder = opts.always ? (opts.renderOrder ?? 0) : VISIBLE_RENDER_ORDER;

    const visMat = mkMat(false);
    visMat.depthFunc = LessEqualDepth;
    this.passes.push(new LinePass(parent, visMat, visOrder, !!opts.dashedVisible));
    this.materials.push(visMat);

    if (opts.occluded) {
      const occMat = mkMat(true);
      occMat.depthFunc = GreaterDepth;
      occMat.depthWrite = false;
      this.passes.push(new LinePass(parent, occMat, OCCLUDED_RENDER_ORDER, true));
      this.materials.push(occMat);
    }
  }

  /** Replace geometry from an interleaved (pos+color, stride 6) segment list. */
  set(segList: Float32Array<ArrayBuffer>): void {
    if (segList.length < 12) { this.clear(); return; }
    const { pos, col } = splitSegList(segList);
    const segs = pos.length / 6;
    for (const p of this.passes) p.set(pos, col, segs);
  }

  clear(): void {
    for (const p of this.passes) p.clear();
  }

  setResolution(res: Vector2): void {
    for (const m of this.materials) m.resolution = res;
  }
}

export async function initRenderer(canvas: HTMLCanvasElement): Promise<Renderer> {
  if (typeof navigator === "undefined") return nullRenderer();

  let renderer: WebGPURenderer;
  try {
    renderer = new WebGPURenderer({
      canvas,
      antialias: true,
      alpha: false,
    });
    await renderer.init();
  } catch (e) {
    console.warn("three.js renderer init failed:", (e as Error).message);
    return nullRenderer();
  }

  // `backend.isWebGPUBackend` distinguishes the WebGPU path from the WebGL2
  // fallback. Either way we have a working renderer, unlike the old null path.
  const isWebGPU = !!(renderer.backend as { isWebGPUBackend?: boolean })?.isWebGPUBackend;
  const kind: Renderer["kind"] = isWebGPU ? "webgpu" : "webgl2-fallback";

  const scene = new Scene();
  scene.background = new Color(0.01, 0.04, 0.01);

  // All geometry lives in world meters under `root`, which is scaled by
  // 1/sceneScale so the camera can work in normalised units (mirrors the
  // old scaleMat). Line widths stay in pixels regardless of this scale.
  const root = new Group();
  scene.add(root);

  const camera = new PerspectiveCamera(50, 1, 1e-4, 100);

  const resolution = new Vector2(1, 1);

  // ----- line groups -----------------------------------------------------
  const traj      = new ThickLines(root, resolution, { occluded: true });
  const future    = new ThickLines(root, resolution, { occluded: true, dashedVisible: true });
  const body      = new ThickLines(root, resolution, { occluded: true });
  const coast     = new ThickLines(root, resolution, { occluded: true });
  const manifold  = new ThickLines(root, resolution, { occluded: true });
  const secBody   = new ThickLines(root, resolution, { always: true, renderOrder: 10 });
  const apses     = new ThickLines(root, resolution, { always: true, renderOrder: 11 });
  const lagrange  = new ThickLines(root, resolution, { always: true, renderOrder: 11 });
  const axes      = new ThickLines(root, resolution, { always: true, renderOrder: 12 });
  const marker    = new ThickLines(root, resolution, { always: true, renderOrder: 13 });
  const allLines  = [traj, future, body, coast, manifold, secBody, apses, lagrange, axes, marker];

  // Solid (invisible) spheroid: writes depth only, so back-facing wireframe
  // and trajectory segments register as occluded. colorWrite is off so the
  // body still reads as a pure wireframe globe.
  const solidMat = new MeshBasicNodeMaterial();
  solidMat.colorWrite = false;
  const solidBody = new Mesh(new SphereGeometry(1, 48, 32), solidMat);
  solidBody.frustumCulled = false;
  solidBody.visible = false;
  solidBody.renderOrder = -1;
  root.add(solidBody);

  // ----- camera state ----------------------------------------------------
  let yaw = 0.6, pitch = 0.55, distance = 3.0;
  let sceneScale = 1;
  let camTarget: [number, number, number] = [0, 0, 0];

  function applySceneScale(): void {
    const s = 1 / sceneScale;
    root.scale.set(s, s, s);
  }

  function updateCamera(): void {
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cy = Math.cos(yaw),   sy = Math.sin(yaw);
    const tx = camTarget[0] / sceneScale;
    const ty = camTarget[1] / sceneScale;
    const tz = camTarget[2] / sceneScale;
    camera.position.set(
      tx + distance * cp * sy,
      ty + distance * cp * cy,
      tz + distance * sp,
    );
    camera.up.set(0, 0, 1);
    camera.lookAt(tx, ty, tz);
    // Adapt near/far to the current zoom so we keep useful depth precision
    // regardless of how close/far the camera is.
    camera.near = Math.max(distance * 0.005, 1e-4);
    camera.far  = Math.max(distance * 500, 100);
    camera.updateProjectionMatrix();
  }

  function resize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(canvas.clientWidth));
    const h = Math.max(1, Math.floor(canvas.clientHeight));
    renderer.setPixelRatio(dpr);
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    resolution.set(w * dpr, h * dpr);
    for (const l of allLines) l.setResolution(resolution);
  }

  applySceneScale();

  function frame(): void {
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }

  // ----- trajectory ------------------------------------------------------
  function drawTrajectory(
    positions: Float32Array<ArrayBuffer>,
    colors?: Float32Array<ArrayBuffer>,
    futureArg?: {
      positions: Float32Array<ArrayBuffer>;
      colors?: Float32Array<ArrayBuffer>;
    },
  ): void {
    traj.set(stripToSegList(positions, colors, TRAJ_COLOR));
    if (futureArg && futureArg.positions.length >= 6) {
      future.set(stripToSegList(futureArg.positions, futureArg.colors, TRAJ_COLOR));
    } else {
      future.clear();
    }
  }

  // ----- central body + Earth overlay -----------------------------------
  const COAST_COLOR: [number, number, number]     = [0.10, 0.85, 0.45];
  const GRATICULE_COLOR: [number, number, number] = [0.40, 1.00, 0.60];
  let coastPolys: ReadonlyArray<ReadonlyArray<LatLon>> = [];
  let lastBodyRadius = 0;       // equatorial
  let lastBodyPolarRadius = 0;  // along the spin axis; equals lastBodyRadius for sphere
  let lastBodyName: "EARTH" | "MOON" | undefined = undefined;

  function buildCoastlineList(r_eq: number, r_pol: number): Float32Array<ArrayBuffer> {
    // Place each (lat, lon) point on the oblate spheroid surface at 1.002 r
    // to stay just outside the wireframe and avoid z-fighting.
    const a = r_eq * 1.002;
    const c_pol = r_pol * 1.002;
    const segs: number[] = [];
    const emit = (polys: ReadonlyArray<ReadonlyArray<LatLon>>, col: [number, number, number]): void => {
      for (const poly of polys) {
        for (let i = 0; i < poly.length - 1; i++) {
          const [latA, lonA] = poly[i]!;
          const [latB, lonB] = poly[i + 1]!;
          const phiA = (latA * Math.PI) / 180, lamA = (lonA * Math.PI) / 180;
          const phiB = (latB * Math.PI) / 180, lamB = (lonB * Math.PI) / 180;
          const ax = a * Math.cos(phiA) * Math.cos(lamA);
          const ay = a * Math.cos(phiA) * Math.sin(lamA);
          const az = c_pol * Math.sin(phiA);
          const bx = a * Math.cos(phiB) * Math.cos(lamB);
          const by = a * Math.cos(phiB) * Math.sin(lamB);
          const bz = c_pol * Math.sin(phiB);
          segs.push(ax, ay, az, col[0], col[1], col[2],
                    bx, by, bz, col[0], col[1], col[2]);
        }
      }
    };
    emit(coastPolys, COAST_COLOR);
    emit(GRATICULE, GRATICULE_COLOR);
    return new Float32Array(segs);
  }

  let lastBodyOrientation = 0;
  const ORIENTATION_REBUILD_EPSILON = 0.0087;  // ~0.5°

  /** Rotate every (x, y) pair in an interleaved pos+color stride-6 buffer
   *  about the +Z axis by `theta`. z and color channels are untouched. */
  function rotateZInPlace(data: Float32Array<ArrayBuffer>, theta: number): Float32Array<ArrayBuffer> {
    if (theta === 0) return data;
    const c = Math.cos(theta), s = Math.sin(theta);
    for (let i = 0; i + 5 < data.length; i += 6) {
      const x = data[i]!, y = data[i + 1]!;
      data[i]     = x * c - y * s;
      data[i + 1] = x * s + y * c;
    }
    return data;
  }

  function rebuildBodyWireframe(): void {
    if (lastBodyRadius <= 0) { body.clear(); return; }
    body.set(rotateZInPlace(
      buildSphere(lastBodyRadius, lastBodyPolarRadius),
      lastBodyOrientation,
    ));
  }

  function rebuildEarthOverlay(): void {
    if (lastBodyName === "EARTH" && lastBodyRadius > 0) {
      coast.set(rotateZInPlace(
        buildCoastlineList(lastBodyRadius, lastBodyPolarRadius),
        lastBodyOrientation,
      ));
    } else {
      coast.clear();
    }
  }

  function setCentralBody(
    radiusMeters: number,
    bodyName?: "EARTH" | "MOON",
    polarRadiusMeters?: number,
  ): void {
    lastBodyRadius = radiusMeters;
    lastBodyPolarRadius = polarRadiusMeters ?? radiusMeters;
    lastBodyName = bodyName;

    rebuildBodyWireframe();

    // Solid spheroid for the depth pre-pass — shrink by 0.995 to stay inside
    // the wireframe and avoid z-fighting. It's rotationally symmetric about Z
    // so it never needs rebuilding on orientation change.
    if (lastBodyRadius > 0) {
      solidBody.scale.set(
        lastBodyRadius * 0.995,
        lastBodyRadius * 0.995,
        lastBodyPolarRadius * 0.995,
      );
      solidBody.visible = true;
    } else {
      solidBody.visible = false;
    }

    rebuildEarthOverlay();
  }

  function setEarthCoastline(polys: ReadonlyArray<ReadonlyArray<LatLon>> | null): void {
    coastPolys = polys ?? [];
    rebuildEarthOverlay();
  }

  function setCentralBodyOrientation(theta: number): void {
    const delta = Math.abs(theta - lastBodyOrientation);
    if (delta < ORIENTATION_REBUILD_EPSILON && delta < 2 * Math.PI - ORIENTATION_REBUILD_EPSILON) return;
    lastBodyOrientation = theta;
    rebuildBodyWireframe();
    rebuildEarthOverlay();
  }

  function setCameraTarget(target: [number, number, number] | null): void {
    camTarget = target ? [target[0], target[1], target[2]] : [0, 0, 0];
    updateCamera();
  }

  // ----- apse markers ----------------------------------------------------
  const APSE_PERI: [number, number, number] = [1.00, 0.30, 1.00]; // magenta — periapsis
  const APSE_APO:  [number, number, number] = [1.00, 1.00, 0.50]; // pale yellow — apoapsis

  function setApses(
    apsesIn: ReadonlyArray<{ position: [number, number, number]; isPeriapsis: boolean }>,
  ): void {
    cachedApses = apsesIn;
    if (apsesIn.length === 0) { apses.clear(); return; }
    const size = APSE_VISUAL_FRAC * Math.max(distance, 1e-3) * sceneScale;
    const out = new Float32Array(apsesIn.length * 3 * 2 * 6);
    let o = 0;
    for (const { position: [px, py, pz], isPeriapsis } of apsesIn) {
      const c = isPeriapsis ? APSE_PERI : APSE_APO;
      type Seg = [[number, number, number], [number, number, number]];
      const segs: [Seg, Seg, Seg] = [
        [[px - size, py, pz], [px + size, py, pz]],
        [[px, py - size, pz], [px, py + size, pz]],
        [[px, py, pz - size], [px, py, pz + size]],
      ];
      for (const [a, b] of segs) {
        out[o++] = a[0]; out[o++] = a[1]; out[o++] = a[2];
        out[o++] = c[0]; out[o++] = c[1]; out[o++] = c[2];
        out[o++] = b[0]; out[o++] = b[1]; out[o++] = b[2];
        out[o++] = c[0]; out[o++] = c[1]; out[o++] = c[2];
      }
    }
    apses.set(out);
  }

  // ----- Lagrange-point markers -----------------------------------------
  const LP_COLOR: [number, number, number] = [1.00, 0.55, 0.05]; // amber

  function setLagrangePoints(
    points: ReadonlyArray<{ position: [number, number, number]; label: string }>,
  ): void {
    cachedLagrange = points;
    if (points.length === 0) { lagrange.clear(); return; }
    // ✕ glyph: two diagonal segments at each point. The `label` field is
    // ignored by the renderer; callers wanting text should overlay via DOM.
    const size = LP_VISUAL_FRAC * Math.max(distance, 1e-3) * sceneScale;
    const out = new Float32Array(points.length * 2 * 2 * 6);
    let o = 0;
    for (const { position: [px, py, pz] } of points) {
      const c = LP_COLOR;
      const segs: [[number, number, number], [number, number, number]][] = [
        [[px - size, py - size, pz], [px + size, py + size, pz]],
        [[px - size, py + size, pz], [px + size, py - size, pz]],
      ];
      for (const [a, b] of segs) {
        out[o++] = a[0]; out[o++] = a[1]; out[o++] = a[2];
        out[o++] = c[0]; out[o++] = c[1]; out[o++] = c[2];
        out[o++] = b[0]; out[o++] = b[1]; out[o++] = b[2];
        out[o++] = c[0]; out[o++] = c[1]; out[o++] = c[2];
      }
    }
    lagrange.set(out);
  }

  // ----- manifold tubes --------------------------------------------------
  const MANIFOLD_COLOR_DEFAULT: [number, number, number] = [0.65, 0.30, 1.00]; // violet

  function setManifoldTubes(
    tubes: ReadonlyArray<Float32Array<ArrayBuffer>>,
    color?: [number, number, number],
  ): void {
    if (tubes.length === 0) { manifold.clear(); return; }
    const c = color ?? MANIFOLD_COLOR_DEFAULT;
    const parts: Float32Array[] = [];
    let total = 0;
    for (const tube of tubes) {
      if (tube.length < 6) continue;
      const seg = stripToSegList(tube, undefined, c);
      parts.push(seg);
      total += seg.length;
    }
    if (total === 0) { manifold.clear(); return; }
    const merged = new Float32Array(total);
    let o = 0;
    for (const p of parts) { merged.set(p, o); o += p.length; }
    manifold.set(merged);
  }

  // ----- secondary body --------------------------------------------------
  const SEC_BODY_COLOR: [number, number, number] = [0.55, 0.55, 0.55]; // moon-grey

  function setSecondaryBody(
    position: [number, number, number] | null,
    radius: number,
    color?: [number, number, number],
  ): void {
    if (position === null || radius <= 0) { secBody.clear(); return; }
    const wire = buildSphere(radius, 9, 12, 36, 18); // lower resolution for the secondary body
    const out = new Float32Array(wire.length);
    const c = color ?? SEC_BODY_COLOR;
    for (let i = 0; i < wire.length; i += 6) {
      out[i]     = wire[i]!     + position[0];
      out[i + 1] = wire[i + 1]! + position[1];
      out[i + 2] = wire[i + 2]! + position[2];
      out[i + 3] = c[0];
      out[i + 4] = c[1];
      out[i + 5] = c[2];
    }
    secBody.set(out);
  }

  // ----- zoom-dependent markers -----------------------------------------
  const AXIS_VISUAL_FRAC = 0.18;  // axis arm ≈ 18% of the camera radius
  const MKR_VISUAL_FRAC  = 0.03;  // spacecraft marker arms
  const APSE_VISUAL_FRAC = 0.015; // apse cross arms
  const LP_VISUAL_FRAC   = 0.025; // Lagrange ✕ arms

  let cachedMarkerPos:   [number, number, number] | null      = null;
  let cachedMarkerVel:   [number, number, number] | null | undefined = undefined;
  let cachedMarkerColor: [number, number, number] | undefined = undefined;
  let cachedApses:    ReadonlyArray<{ position: [number, number, number]; isPeriapsis: boolean }> = [];
  let cachedLagrange: ReadonlyArray<{ position: [number, number, number]; label: string }>        = [];

  function rebuildAxes(): void {
    const len = AXIS_VISUAL_FRAC * Math.max(distance, 1e-3) * sceneScale;
    axes.set(buildAxes(len));
  }

  function rebuildAllForZoom(): void {
    rebuildAxes();
    setMarker(cachedMarkerPos, cachedMarkerVel, cachedMarkerColor);
    setApses(cachedApses);
    setLagrangePoints(cachedLagrange);
  }

  function setSceneScale(metersPerUnit: number): void {
    sceneScale = metersPerUnit;
    applySceneScale();
    rebuildAllForZoom();
    updateCamera();
  }

  // RIC arm colours (match axis palette so they read clearly).
  const MKR_R: [number, number, number] = [1.00, 0.35, 0.20]; // radial      — red/orange
  const MKR_I: [number, number, number] = [0.20, 1.00, 0.30]; // in-track    — green
  const MKR_C: [number, number, number] = [0.20, 0.80, 1.00]; // cross-track — cyan
  const MKR_DEF: [number, number, number] = [1.0, 0.95, 0.25]; // fallback — yellow

  function setMarker(
    position: [number, number, number] | null,
    velocity?: [number, number, number] | null,
    color?: [number, number, number],
  ): void {
    cachedMarkerPos   = position;
    cachedMarkerVel   = velocity;
    cachedMarkerColor = color;
    if (position === null) { marker.clear(); return; }
    const size = MKR_VISUAL_FRAC * Math.max(distance, 1e-3) * sceneScale;
    const [px, py, pz] = position;

    let r_hat: [number, number, number] = [1, 0, 0];
    let i_hat: [number, number, number] = [0, 1, 0];
    let c_hat: [number, number, number] = [0, 0, 1];
    let cr = color ?? MKR_DEF;
    let ci = color ?? MKR_DEF;
    let cc = color ?? MKR_DEF;

    if (velocity != null) {
      const [vx, vy, vz] = velocity;
      const rMag = Math.hypot(px, py, pz);
      if (rMag > 0) {
        r_hat = [px / rMag, py / rMag, pz / rMag];
        const hx = py * vz - pz * vy;
        const hy = pz * vx - px * vz;
        const hz = px * vy - py * vx;
        const hMag = Math.hypot(hx, hy, hz);
        if (hMag > 0) {
          c_hat = [hx / hMag, hy / hMag, hz / hMag];
          i_hat = [
            c_hat[1] * r_hat[2] - c_hat[2] * r_hat[1],
            c_hat[2] * r_hat[0] - c_hat[0] * r_hat[2],
            c_hat[0] * r_hat[1] - c_hat[1] * r_hat[0],
          ];
          cr = MKR_R; ci = MKR_I; cc = MKR_C;
        }
      }
    }

    const segList = new Float32Array([
      px, py, pz,  cr[0], cr[1], cr[2],
      px + r_hat[0] * size, py + r_hat[1] * size, pz + r_hat[2] * size,  cr[0], cr[1], cr[2],
      px, py, pz,  ci[0], ci[1], ci[2],
      px + i_hat[0] * size, py + i_hat[1] * size, pz + i_hat[2] * size,  ci[0], ci[1], ci[2],
      px, py, pz,  cc[0], cc[1], cc[2],
      px + c_hat[0] * size, py + c_hat[1] * size, pz + c_hat[2] * size,  cc[0], cc[1], cc[2],
    ]);
    marker.set(segList);
  }

  // ----- camera controls -------------------------------------------------
  let dragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener("pointerdown", (e) => {
    dragging = true; lastX = e.clientX; lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    yaw   -= (e.clientX - lastX) * 0.005;
    pitch += (e.clientY - lastY) * 0.005;
    lastX = e.clientX; lastY = e.clientY;
    const lim = Math.PI / 2 - 0.05;
    pitch = Math.max(-lim, Math.min(lim, pitch));
    updateCamera();
  });
  const endDrag = (e: PointerEvent) => {
    dragging = false; canvas.releasePointerCapture(e.pointerId);
  };
  canvas.addEventListener("pointerup",     endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    distance = Math.max(1e-3, Math.min(1e4, distance * Math.exp(e.deltaY * 0.001)));
    rebuildAllForZoom();
    updateCamera();
  }, { passive: false });

  resize();
  updateCamera();
  window.addEventListener("resize", resize);
  requestAnimationFrame(frame);

  return {
    kind,
    setSceneScale, setCentralBody, setEarthCoastline, setCentralBodyOrientation,
    drawTrajectory, setMarker, setSecondaryBody, setCameraTarget, setApses,
    setLagrangePoints, setManifoldTubes, resize,
  };
}
