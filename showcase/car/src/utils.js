import * as THREE from 'three';
import { mergeVertices, mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

export const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
export const easeInOutCubic = (t) =>
  t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

/** Deterministic pseudo-random generator for repeatable procedural textures. */
export function seededRandom(seed = 1) {
  let s = seed >>> 0;
  return () => {
    s += 0x6d2b79f5;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function roundedRectShape(w, h, r, cx = 0, cy = 0) {
  const s = new THREE.Shape();
  const x = cx - w / 2;
  const y = cy - h / 2;
  r = Math.min(r, w / 2, h / 2);
  s.moveTo(x + r, y);
  s.lineTo(x + w - r, y);
  s.quadraticCurveTo(x + w, y, x + w, y + r);
  s.lineTo(x + w, y + h - r);
  s.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  s.lineTo(x + r, y + h);
  s.quadraticCurveTo(x, y + h, x, y + h - r);
  s.lineTo(x, y + r);
  s.quadraticCurveTo(x, y, x + r, y);
  return s;
}

export function polygonShape(points) {
  const s = new THREE.Shape();
  s.moveTo(points[0][0], points[0][1]);
  for (let i = 1; i < points.length; i++) s.lineTo(points[i][0], points[i][1]);
  s.closePath();
  return s;
}

/** Shape with softly rounded corners from a 2D polygon. */
export function roundedPolygonShape(points, radius = 0.02) {
  if (!radius) return polygonShape(points);
  const n = points.length;
  const s = new THREE.Shape();
  const corners = [];
  for (let i = 0; i < n; i++) {
    const prev = points[(i - 1 + n) % n];
    const cur = points[i];
    const next = points[(i + 1) % n];
    const v1x = prev[0] - cur[0];
    const v1y = prev[1] - cur[1];
    const v2x = next[0] - cur[0];
    const v2y = next[1] - cur[1];
    const l1 = Math.hypot(v1x, v1y) || 1;
    const l2 = Math.hypot(v2x, v2y) || 1;
    const d = Math.min(radius, l1 * 0.42, l2 * 0.42);
    corners.push({
      in: [cur[0] + (v1x / l1) * d, cur[1] + (v1y / l1) * d],
      corner: cur,
      out: [cur[0] + (v2x / l2) * d, cur[1] + (v2y / l2) * d],
    });
  }
  s.moveTo(corners[0].out[0], corners[0].out[1]);
  for (let i = 1; i <= n; i++) {
    const c = corners[i % n];
    s.lineTo(c.in[0], c.in[1]);
    s.quadraticCurveTo(c.corner[0], c.corner[1], c.out[0], c.out[1]);
  }
  s.closePath();
  return s;
}

/** Convert a 2D polyline into a flat mitered ribbon polygon. */
export function ribbonPolygon(points, width) {
  const hw = width / 2;
  const left = [];
  const right = [];
  for (let i = 0; i < points.length; i++) {
    const prev = points[Math.max(0, i - 1)];
    const next = points[Math.min(points.length - 1, i + 1)];
    let dx = next[0] - prev[0];
    let dy = next[1] - prev[1];
    const l = Math.hypot(dx, dy) || 1;
    dx /= l;
    dy /= l;
    const nx = -dy;
    const ny = dx;
    let scale = 1;
    if (i > 0 && i < points.length - 1) {
      const ax = points[i][0] - prev[0];
      const ay = points[i][1] - prev[1];
      const bx = next[0] - points[i][0];
      const by = next[1] - points[i][1];
      const al = Math.hypot(ax, ay) || 1;
      const bl = Math.hypot(bx, by) || 1;
      const dot = clamp((ax * bx + ay * by) / (al * bl), -1, 1);
      scale = 1 / Math.max(0.5, Math.sqrt((1 + dot) / 2));
    }
    left.push([points[i][0] + nx * hw * scale, points[i][1] + ny * hw * scale]);
    right.push([points[i][0] - nx * hw * scale, points[i][1] - ny * hw * scale]);
  }
  return [...left, ...right.reverse()];
}

/** Fixed-conformity 4-way subdivision followed by displacement and welding. */
export function surfaceFromShape(shape, mapFn, options = {}) {
  const { curveSegments = 24, subdivisions = 2, weld = true } = options;
  const base = new THREE.ShapeGeometry(shape, curveSegments);
  let pos = Array.from(base.attributes.position.array);
  let idx = base.index ? Array.from(base.index.array) : Array.from({ length: pos.length / 3 }, (_, i) => i);
  base.dispose();

  for (let s = 0; s < subdivisions; s++) {
    const nextPos = [];
    const nextIdx = [];
    for (let i = 0; i < idx.length; i += 3) {
      const ia = idx[i];
      const ib = idx[i + 1];
      const ic = idx[i + 2];
      const a = [pos[ia * 3], pos[ia * 3 + 1], pos[ia * 3 + 2]];
      const b = [pos[ib * 3], pos[ib * 3 + 1], pos[ib * 3 + 2]];
      const c = [pos[ic * 3], pos[ic * 3 + 1], pos[ic * 3 + 2]];
      const mid = (p, q) => [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, 0];
      const ab = mid(a, b);
      const bc = mid(b, c);
      const ca = mid(c, a);
      const o = nextPos.length / 3;
      nextPos.push(...a, ...b, ...c, ...ab, ...bc, ...ca);
      nextIdx.push(o, o + 3, o + 5, o + 3, o + 1, o + 4, o + 5, o + 4, o + 2, o + 3, o + 4, o + 5);
    }
    pos = nextPos;
    idx = nextIdx;
  }

  const mapped = new Float32Array(pos.length);
  for (let i = 0; i < pos.length; i += 3) {
    const p = mapFn(pos[i], pos[i + 1]);
    mapped[i] = p.x;
    mapped[i + 1] = p.y;
    mapped[i + 2] = p.z;
  }
  let geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(mapped, 3));
  geo.setIndex(idx);
  if (weld) geo = mergeVertices(geo, 1e-4);
  geo.computeVertexNormals();
  return geo;
}

/** Extrude a 2D shape in XY along +/-Z. Returned mesh origin is at the shape's 2D coords. */
export function extrudeFacing(points, depth, material, options = {}) {
  const { radius = 0, bevelSize = 0.004, bevelThickness = 0.004, bevelSegments = 2, facing = 1 } = options;
  let shape;
  if (Array.isArray(points)) {
    shape = radius ? roundedPolygonShape(points, radius) : polygonShape(points);
    if (facing < 0) {
      // Flip X before rotating so the final world X matches the supplied points.
      shape = new THREE.Shape(
        shape.getPoints(10).map((p) => new THREE.Vector2(-p.x, p.y))
      );
    }
  } else {
    shape = points;
  }
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: bevelSize > 0 || bevelThickness > 0,
    bevelSize,
    bevelThickness,
    bevelSegments,
    curveSegments: 8,
    steps: 1,
  });
  if (facing < 0) geo.rotateY(Math.PI);
  const mesh = new THREE.Mesh(geo, material);
  return mesh;
}

/** Smooth tube along a list of [x,y,z] points. */
export function tubeFromPoints(points, radius, material, options = {}) {
  const { tubularSegments = 64, radialSegments = 8, closed = false, tension = 0.5 } = options;
  const curve = new THREE.CatmullRomCurve3(
    points.map((p) => (p.isVector3 ? p : new THREE.Vector3(p[0], p[1], p[2]))),
    closed,
    'catmullrom',
    tension
  );
  const geo = new THREE.TubeGeometry(curve, tubularSegments, radius, radialSegments, closed);
  return new THREE.Mesh(geo, material);
}

/** Build a parametric BufferGeometry grid. */
export function gridSurface({ nu, nv, pointFn, flip = false }) {
  const cols = nu + 1;
  const rows = nv + 1;
  const positions = new Float32Array(cols * rows * 3);
  let k = 0;
  for (let j = 0; j < rows; j++) {
    const v = j / nv;
    for (let i = 0; i < cols; i++) {
      const u = i / nu;
      const p = pointFn(u, v);
      positions[k++] = p.x;
      positions[k++] = p.y;
      positions[k++] = p.z;
    }
  }
  const indices = [];
  for (let j = 0; j < nv; j++) {
    for (let i = 0; i < nu; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      if (flip) indices.push(a, b, c, b, d, c);
      else indices.push(a, c, b, b, c, d);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

export function roundedBox(w, h, d, material, radius = 0.02, segments = 4) {
  const geo = new RoundedBoxGeometry(w, h, d, segments, Math.min(radius, w / 2, h / 2, d / 2));
  return new THREE.Mesh(geo, material);
}

/**
 * Bakes opaque static meshes under one group into a few merged meshes grouped
 * by material. Cuts draw calls dramatically for cabins, doors and fascia parts.
 * Transparent surfaces (glass, lenses), lights and sprites are left untouched.
 */
export function mergeStaticMeshes(root) {
  root.updateMatrixWorld(true);
  const invRoot = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const buckets = new Map();
  const remove = [];

  root.traverse((o) => {
    if (!o.isMesh || o.isInstancedMesh || Array.isArray(o.material)) return;
    if (o.userData.noMerge) return;
    const mat = o.material;
    if (mat.transparent) return;

    let g = o.geometry.index ? o.geometry.toNonIndexed() : o.geometry.clone();
    const m = new THREE.Matrix4().multiplyMatrices(invRoot, o.matrixWorld);
    g.applyMatrix4(m);

    // Normalise attributes so mergeGeometries never trips over UV mismatches.
    if (!g.attributes.normal) g.computeVertexNormals();
    const count = g.attributes.position.count;
    const uv = g.attributes.uv || new THREE.BufferAttribute(new Float32Array(count * 2), 2);
    const clean = new THREE.BufferGeometry();
    clean.setAttribute('position', g.attributes.position);
    clean.setAttribute('normal', g.attributes.normal);
    clean.setAttribute('uv', uv);
    g.dispose();

    if (!buckets.has(mat)) buckets.set(mat, { geos: [], cast: false, receive: false });
    const b = buckets.get(mat);
    b.geos.push(clean);
    b.cast = b.cast || o.castShadow;
    b.receive = b.receive || o.receiveShadow;
    remove.push(o);
  });

  for (const o of remove) {
    if (o.parent) o.parent.remove(o);
  }
  // Remove any now-empty helper groups left behind (mirror shells etc.).
  const prune = (node) => {
    for (const child of [...node.children]) {
      prune(child);
      if (child.isGroup && child.children.length === 0) node.remove(child);
    }
  };
  prune(root);

  for (const [mat, b] of buckets) {
    let merged;
    if (b.geos.length === 1) {
      merged = b.geos[0];
    } else {
      merged = mergeGeometries(b.geos, false);
      if (!merged) {
        // Extremely defensive fallback: add pieces individually.
        b.geos.forEach((g) => {
          const mesh = new THREE.Mesh(g, mat);
          mesh.castShadow = b.cast;
          mesh.receiveShadow = b.receive;
          root.add(mesh);
        });
        continue;
      }
      b.geos.forEach((g) => g.dispose());
    }
    const mesh = new THREE.Mesh(merged, mat);
    mesh.castShadow = b.cast;
    mesh.receiveShadow = b.receive;
    mesh.name = 'batched';
    root.add(mesh);
  }
}
