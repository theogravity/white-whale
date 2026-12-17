import * as THREE from 'three';
import { clamp, lerp, smooth, sampleKeys, linearKeys } from './utils.js';

export const V3 = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);

export const CAR = {
  trackX: 0.825,
  wheelY: 0.38,
  tireR: 0.38,
  tireW: 0.256,
  rimR: 0.257,
  axleF: 1.47,
  axleR: -1.45,
  archR: 0.44,
  floorY: 0.24,
  platformTop: 0.04,
  roofRearZ: -1.64,
  roofFrontCenterZ: 0.495,
};

export const SIDES = [1, -1]; // +X is the vehicle's left when facing forward (+Z).

export const DOORS = {
  fl: { s: 1, zFront: 1.08, zRear: -0.085, label: 'Front left', side: 'L', row: 'front' },
  fr: { s: -1, zFront: 1.08, zRear: -0.085, label: 'Front right', side: 'R', row: 'front' },
  rl: { s: 1, zFront: -0.105, zRear: -0.985, label: 'Rear left', side: 'L', row: 'rear' },
  rr: { s: -1, zFront: -0.105, zRear: -0.985, label: 'Rear right', side: 'R', row: 'rear' },
};

export const HOOD = { zStart: 1.33, zEnd: 2.385 };
export const ROOF_MESH = { zFrontCenter: 0.495, zRear: -1.64 };
export const SUNROOF = { xHalf: 0.54, zFront: 0.12, zRear: -1.15 };
export const WINDSHIELD = { yBase: 1.055, yTop: 1.678, zBase: 1.328, zTop: 0.488 };
export const SIDE_GLASS = {
  beltInset: 0.014,
  roofInset: 0.065,
  beltWidthFactor: 0.918,
  roofWidthInset: 0.012,
  tumbleBulge: 0.024,
};

export const HATCH = {
  pivot: V3(0, 1.62, -1.63),
  yBottom: 0.90,
  yTop: 1.62,
  yGlass0: 1.23,
  yGlass1: 1.545,
  yLowerTop: 1.24,
  ySideTop: 1.555,
  glassHalfKeys: [
    [1.23, 0.66],
    [1.32, 0.675],
    [1.43, 0.65],
    [1.49, 0.625],
    [1.55, 0.56],
  ],
};

export const FRONT = { yBottom: 0.275, yTop: 0.905, zCenter: 2.418 };
export const REAR = { yBottom: 0.285, yTop: 0.895, zCenter: -2.428 };

// ---------------------------------------------------------------------------
// Longitudinal profiles (keys sorted ascending in z)
// ---------------------------------------------------------------------------
const LOW_Y = [
  [-2.50, 0.42], [-2.36, 0.33], [-2.18, 0.255], [-2.04, 0.24],
  [1.98, 0.24], [2.14, 0.265], [2.30, 0.34], [2.50, 0.43],
];
const BELT_Y = [
  [-2.50, 0.98], [-2.36, 1.025], [-2.12, 1.06], [-1.75, 1.082],
  [-1.15, 1.075], [-0.50, 1.06], [0.50, 1.045], [1.22, 1.04],
  [1.45, 1.025], [1.85, 0.985], [2.15, 0.935], [2.33, 0.885], [2.50, 0.84],
];
const HALF_WIDTH = [
  [-2.50, 0.76], [-2.34, 0.84], [-2.10, 0.90], [-1.75, 0.94],
  [-1.25, 0.96], [0.0, 0.965], [1.20, 0.96], [1.65, 0.955],
  [2.05, 0.93], [2.25, 0.885], [2.44, 0.80], [2.50, 0.74],
];
const SIDE_FACTOR = [
  [0.0, 0.875], [0.06, 0.935], [0.15, 0.972], [0.30, 0.986],
  [0.42, 0.996], [0.53, 1.003], [0.60, 1.012], [0.66, 1.009],
  [0.72, 0.997], [0.80, 0.992], [0.88, 0.998], [0.94, 0.982],
  [0.98, 0.955], [1.0, 0.925],
];
const ROOF_ARC = [
  [-1.72, 1.585], [-1.65, 1.615], [-1.50, 1.655], [-1.25, 1.682],
  [-0.80, 1.697], [-0.20, 1.699], [0.20, 1.688], [0.50, 1.662], [0.60, 1.642],
];
const ROOF_HALF = [
  [-1.72, 0.675], [-1.62, 0.695], [-1.45, 0.728], [-1.15, 0.757],
  [-0.75, 0.77], [-0.20, 0.772], [0.20, 0.756], [0.48, 0.716], [0.60, 0.682],
];
export const ARCH_HALF_SPAN = Math.sqrt(CAR.archR * CAR.archR - (CAR.floorY - CAR.wheelY) ** 2);

export const lowY = (z) => sampleKeys(LOW_Y, z);
export const beltY = (z) => sampleKeys(BELT_Y, z);
export const bodyHalfWidth = (z) => sampleKeys(HALF_WIDTH, z);
export const roofArc = (z) => sampleKeys(ROOF_ARC, z);
export const roofHalf = (z) => sampleKeys(ROOF_HALF, z);

/** Outer side x (unsigned) at longitudinal z and height y. */
export function sideX(z, y) {
  const lo = lowY(z);
  const hi = beltY(z);
  const h = clamp((y - lo) / (hi - lo));
  return bodyHalfWidth(z) * sampleKeys(SIDE_FACTOR, h);
}

/** Height of the wheel-arch cut at z, or -Infinity outside it. */
export function archY(z, axleZ) {
  const dz = z - axleZ;
  if (Math.abs(dz) > ARCH_HALF_SPAN) return -Infinity;
  const inside = CAR.archR * CAR.archR - dz * dz;
  return CAR.wheelY + Math.sqrt(Math.max(0, inside));
}
export function sideBottomWithArch(z, axleZ) {
  return Math.max(lowY(z), archY(z, axleZ));
}

// ---------------------------------------------------------------------------
// Hood
// ---------------------------------------------------------------------------
export function hoodHalf(z) {
  return sideX(z, beltY(z)) - 0.018;
}
/** Plan-view front edge of the hood, wrapped back along the fascia corners. */
export function hoodFrontZ(x) {
  return frontZ(clamp(x, -0.83, 0.83), 0.875) + 0.008;
}
export function hoodPoint(u, v, target = new THREE.Vector3()) {
  const hwEnd = hoodHalf(HOOD.zEnd);
  const zFront = hoodFrontZ(u * hwEnd);
  const z = lerp(HOOD.zStart, zFront, v);
  const hw = hoodHalf(z);
  const x = u * hw;
  const edge = beltY(z) + 0.003;
  const crown = 0.034 * (1 - u * u) * (0.55 + 0.45 * smooth(HOOD.zStart, HOOD.zEnd - 0.2, z));
  const xc = 0.3 * (0.72 + 0.28 * (hw / 0.82));
  const creaseFade = 0.45 + 0.55 * smooth(1.7, 2.25, z);
  const d = Math.abs(x) - xc;
  const crease = 0.0155 * Math.exp(-(d * d) / (0.031 * 0.031)) * creaseFade;
  return target.set(x, edge + crown + crease, z);
}

// ---------------------------------------------------------------------------
// Greenhouse
// ---------------------------------------------------------------------------
export function roofY(z, x) {
  const hw = roofHalf(z);
  const u = clamp(Math.abs(x) / hw);
  return roofArc(z) + 0.018 * (1 - u * u) - 0.038 * Math.pow(u, 6);
}

export function roofPoint(u, v, target = new THREE.Vector3()) {
  const zFront = ROOF_MESH.zFrontCenter - 0.068 * u * u;
  const z = lerp(ROOF_MESH.zRear, zFront, v);
  const x = u * roofHalf(z);
  return target.set(x, roofY(z, x), z);
}

export function sunroofPoint(u, v, target = new THREE.Vector3()) {
  const z = lerp(SUNROOF.zRear, SUNROOF.zFront, v);
  const hw = Math.min(SUNROOF.xHalf, roofHalf(z) - 0.13);
  const x = u * hw;
  return target.set(x, roofY(z, x) + 0.007, z);
}

export function windshieldPoint(u, t, target = new THREE.Vector3()) {
  const st = Math.sin(Math.PI * clamp(t));
  const hw = 0.832 - 0.132 * t - 0.012 * st;
  const x = u * hw;
  const y = WINDSHIELD.yBase + 0.623 * t + 0.028 * st - 0.030 * u * u;
  const z = WINDSHIELD.zBase - 0.84 * t - 0.105 * u * u * (1 - 0.35 * t) + 0.026 * st;
  return target.set(x, y, z);
}

/** Side greenhouse surface: s = +/-1, z longitudinal, t = 0 at beltline, 1 at roof edge. */
export function sideGlassPoint(s, z, t, target = new THREE.Vector3()) {
  const yb = beltY(z) - SIDE_GLASS.beltInset;
  const yt = roofArc(z) - SIDE_GLASS.roofInset;
  const y = lerp(yb, yt, t);
  const xb = bodyHalfWidth(z) * SIDE_GLASS.beltWidthFactor;
  const xt = roofHalf(z) - SIDE_GLASS.roofWidthInset;
  const x = lerp(xb, xt, t) + SIDE_GLASS.tumbleBulge * Math.sin(Math.PI * t);
  return target.set(s * x, y, z);
}

// Window trapezoid edges: zFrontEdge is the larger z, zRearEdge the smaller z (both functions of t).
export const WINDOW_EDGES = {
  frontDoor: {
    zA: (t) => lerp(1.07, 0.535, t),
    zB: (t) => lerp(-0.065, -0.10, t),
  },
  rearDoor: {
    zA: (t) => lerp(-0.145, -0.18, t),
    zB: (t) => lerp(-0.955, -0.85, t),
  },
  quarter: {
    zA: (t) => lerp(-1.035, -0.93, t),
    zB: (t) => lerp(-1.9, -1.46, t),
  },
};

export function dPillarPoint(s, u, t, target = new THREE.Vector3()) {
  const edges = WINDOW_EDGES.quarter;
  const zF = clamp(edges.zB(clamp(t)), -1.72, 0.6);
  const tC = clamp(t);
  const front = sideGlassPoint(1, zF, tC);
  const zB0 = -2.145;
  const yB0 = beltY(zB0) - 0.008;
  const xB0 = sideX(zB0, yB0);
  const zB1 = -1.65;
  const yB1 = roofArc(zB1) - 0.022;
  const xB1 = roofHalf(zB1) - 0.004;
  const te = clamp(t);
  const zE = lerp(zB0, zB1, te);
  const yE = lerp(yB0, yB1, te);
  const xE = lerp(xB0, xB1, te) + 0.012 * Math.sin(Math.PI * te);
  const bulge = 0.016 * Math.sin(Math.PI * clamp(u)) * Math.sin(Math.PI * te);
  const x = lerp(front.x, xE, u) + bulge;
  const y = lerp(front.y, yE, u);
  const z = lerp(front.z, zE, u);
  return target.set(s * x, y, z);
}

// ---------------------------------------------------------------------------
// Front fascia
// ---------------------------------------------------------------------------
export const FRONT_TOP = 0.905;
export const FRONT_BOTTOM = 0.275;
export function frontHalfW(y) {
  const v = clamp((y - FRONT_BOTTOM) / (FRONT_TOP - FRONT_BOTTOM));
  return 0.80 + 0.072 * smooth(0, 0.45, v) - 0.050 * smooth(0.76, 1, v);
}
export function frontZ(x, y) {
  const ax = Math.abs(x) / 0.87;
  const ty = (y - 0.6) / 0.35;
  return 2.418 - 0.165 * Math.pow(ax, 2.4) - 0.030 * ty * ty - 0.012 * Math.pow(ax, 6);
}
export function frontPoint(u, v, target = new THREE.Vector3()) {
  const y = lerp(FRONT_BOTTOM, FRONT_TOP, v);
  const x = u * frontHalfW(y);
  return target.set(x, y, frontZ(x, y));
}

// ---------------------------------------------------------------------------
// Rear fascia and hatch (rear faces -Z)
// ---------------------------------------------------------------------------
export const REAR_TOP = 0.895;
export const REAR_BOTTOM = 0.285;
export function rearHalfW(y) {
  const v = clamp((y - REAR_BOTTOM) / (REAR_TOP - REAR_BOTTOM));
  return 0.80 + 0.082 * smooth(0, 0.42, v) - 0.02 * smooth(0.8, 1, v);
}
export function rearZ(x, y) {
  const ax = Math.abs(x) / 0.88;
  const ty = (y - 0.58) / 0.31;
  return -2.428 + 0.16 * Math.pow(ax, 2.4) + 0.035 * ty * ty - 0.012 * Math.pow(ax, 6);
}
export function rearPoint(u, v, target = new THREE.Vector3()) {
  const y = lerp(REAR_BOTTOM, REAR_TOP, v);
  const x = u * rearHalfW(y);
  return target.set(x, y, rearZ(x, y));
}

export function hatchHalfW(y) {
  return sampleKeys([
    [0.88, 0.852], [1.0, 0.85], [1.2, 0.838], [1.4, 0.795],
    [1.52, 0.755], [1.63, 0.70],
  ], y);
}
export function hatchCenterZ(y) {
  const t = clamp((y - HATCH.yBottom) / (HATCH.yTop - HATCH.yBottom), -0.2, 1.2);
  return -2.355 + 0.62 * Math.pow(Math.max(0, t), 1.52);
}
export function hatchZ(x, y) {
  const hw = hatchHalfW(y);
  const u = clamp(x / hw, -1.2, 1.2);
  return hatchCenterZ(y) + 0.095 * u * u;
}
export function hatchPoint(x, y, target = new THREE.Vector3()) {
  return target.set(x, y, hatchZ(x, y));
}
export function hatchGlassHalf(y) {
  return sampleKeys(HATCH.glassHalfKeys, y);
}
export function hatchGlassPoint(u, v, target = new THREE.Vector3()) {
  const y = lerp(HATCH.yGlass0, HATCH.yGlass1, v);
  const x = u * hatchGlassHalf(y);
  return target.set(x, y, hatchZ(x, y) - 0.006);
}

/** Skinny rear-corner wrap lens on the D-pillar. */
export function tailWrapPoint(s, u, t, target = new THREE.Vector3()) {
  const p = dPillarPoint(s, lerp(0.74 + 0.12 * t, 1.0, u), lerp(0.015, 0.9, t), target);
  p.x += s * 0.014;
  p.z -= 0.004 * Math.sin(Math.PI * u) * Math.sin(Math.PI * t);
  return p;
}

export const ROWS = { frontY: 0.30, cargoY: 0.64 };
