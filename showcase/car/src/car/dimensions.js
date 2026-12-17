import { clamp, lerp, smoothstep } from '../utils.js';

/**
 * Vehicle package. +Z is the front of the car, +Y is up, +X is the car's left.
 * All dimensions are in metres, matching a modern European 7-seat crossover MPV.
 */
export const DIM = {
  length: 4.68,
  width: 1.88,
  height: 1.70,
  zFront: 2.34,
  zRear: -2.34,
  zAxleF: 1.455,
  zAxleR: -1.42,
  wheelbase: 2.875,
  wheelCenterY: 0.365,
  wheelR: 0.365,
  tireW: 0.245,
  rimR: 0.255,
  trackHalf: 0.79,
  archR: 0.445,
  floorY: 0.285,
  beltY: 1.04,
  glassBottomY: 1.045,
  glassTopY: 1.585,
  zHullFrontStart: 0.94,
  zHullRearStart: -0.785,
  // Door shut lines
  zFrontDoorFront: 0.93,
  zFrontDoorRear: 0.085,
  zRearDoorFront: 0.07,
  zRearDoorRear: -0.77,
  zHingeFront: 0.94,
  zHingeRear: -0.775,
  doorBottomY: 0.35,
  doorTopY: 1.03,
  roofFrontZ: 0.24,
  roofRearZ: -1.68,
  roofHalf: 0.76,
  hingeRoofZ: -1.67,
  hingeRoofY: 1.632,
  plinthHeight: 0.018,
};

/** Plan-view body half width from nose to tail. */
export function halfWidth(z) {
  let w = 0.94;
  const sf = clamp((z - 1.62) / (DIM.zFront - 1.62), 0, 1);
  w -= 0.168 * Math.pow(smoothstep(0, 1, sf), 1.35);
  const sr = clamp((-z - 1.62) / (-DIM.zRear - 1.62), 0, 1);
  w -= 0.146 * Math.pow(smoothstep(0, 1, sr), 1.35);
  return w;
}

/** Top of the painted body side (beltline at cabin, falling toward the bonnet). */
export function sideTopY(z) {
  return 1.04 - 0.075 * smoothstep(1.25, DIM.zFront, z);
}

/** Crown height of the bonnet / shoulder deck at the centreline. */
export function topCrown(z) {
  return 0.052 - 0.022 * smoothstep(1.45, DIM.zFront, z);
}

/** Scaled body-side X coordinate for a given Z/Y. Includes tuck, shoulder line and door bulge. */
export function sideX(z, y) {
  const w = halfWidth(z);
  const u = (y - 0.66) / 0.52;
  let x = w - 0.062 * u * u;
  x += 0.004 * Math.exp(-Math.pow((y - 0.7) / 0.2, 2));
  x +=
    0.0055 *
    Math.exp(-Math.pow((y - 0.84) / 0.03, 2)) *
    smoothstep(0.9, 1.08, z) *
    (1 - smoothstep(2.15, 2.34, z));
  return x;
}

/** Bottom edge of a wheel-arch opening in the side heightfield (upper circle). */
export function archBottomY(z, axleZ) {
  const dz = z - axleZ;
  if (Math.abs(dz) >= DIM.archR) return DIM.floorY;
  return DIM.wheelCenterY + Math.sqrt(Math.max(0, DIM.archR * DIM.archR - dz * dz));
}

// ---------------------------------------------------------------------------
// Greenhouse geometry
// ---------------------------------------------------------------------------

/** Roof centreline curve along Z. */
export function roofCenterY(z) {
  const t = clamp((z - DIM.roofRearZ) / (DIM.roofFrontZ - DIM.roofRearZ), 0, 1);
  return 1.648 + 0.046 * 4 * t * (1 - t) - 0.006 * t;
}

/** Roof half width at the side edge. */
export function roofHalf(z) {
  const t = clamp((z - DIM.roofRearZ) / (DIM.roofFrontZ - DIM.roofRearZ), 0, 1);
  return DIM.roofHalf - 0.008 * Math.pow(Math.abs(2 * t - 1), 2);
}

/** Roof edge height (where painted roof meets the side rail). */
export function roofEdgeY(z) {
  return roofCenterY(z) - 0.052;
}

/** Roof surface height for any X/Z inside the roof footprint. */
export function roofYAt(x, z) {
  const w = roofHalf(z);
  const s = clamp(x / w, -1, 1);
  return roofCenterY(z) - 0.052 * s * s;
}

/** Side-glass surface X coordinate (tumblehome + gentle convex bulge). */
export function greenhouseX(z, y) {
  const xb = sideX(clamp(z, -1.95, 1.2), DIM.glassBottomY);
  const xt = roofHalf(z) - 0.006;
  const t = clamp((y - DIM.glassBottomY) / (DIM.glassTopY - DIM.glassBottomY), 0, 1);
  return xb - (xb - xt) * Math.pow(t, 1.08) + 0.012 * Math.sin(Math.PI * t);
}

/** 3D point on the side-glass envelope. */
export function greenhousePoint(z, y, side, offset = 0) {
  return { x: side * (greenhouseX(z, y) + offset), y, z };
}

/** Windscreen surface sampler. u∈[-1,1] across, v∈[0,1] bottom→top. */
export function windshieldPoint(s, v, offset = 0) {
  const half = lerp(0.9, 0.746, Math.pow(v, 0.88));
  const x = s * half;
  const yc = lerp(1.073, 1.64, v);
  const drop = lerp(0.028, 0.048, v);
  const y = yc - drop * s * s;
  const zc = lerp(1.0, 0.235, Math.pow(v, 0.97));
  // Wrap-around curvature fades to zero at the roof header so the top corners
  // meet the A-pillars and roof edge cleanly.
  const z = zc - 0.055 * s * s * (1 - v) + 0.012 * (1 - s * s) * Math.sin(Math.PI * v) + offset;
  return { x, y, z };
}

/** Bonnet height field. */
export function hoodY(z, x, lift = 0) {
  const w = sideX(z, sideTopY(z));
  const s = clamp(x / w, -1, 1);
  const crown = topCrown(z) * Math.pow(Math.max(0, 1 - s * s), 1.45);
  const as = clamp(Math.abs(x) / Math.max(0.01, w - 0.02), 0, 1.2);
  const fade = smoothstep(1.02, 1.16, z) * (1 - smoothstep(2.1, 2.2, z));
  const crease = 0.02 * Math.exp(-Math.pow((as - 0.46) / 0.095, 2)) * fade * (1 - 0.3 * Math.pow(as, 4));
  return sideTopY(z) + crown + crease + lift;
}

/** Bonnet overlay boundary Z range and edge width. */
export const HOOD = { z0: 1.03, z1: 2.22, inset: 0.02 };

/** Main wheel-arch angles. */
export const ARCH_START = -Math.asin((DIM.wheelCenterY - DIM.floorY) / DIM.archR);
