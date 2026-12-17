import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, t) => a + (b - a) * t;
export const smooth = (a, b, x) => {
  if (a === b) return x >= b ? 1 : 0;
  const t = clamp((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
export const ease = (t) => t * t * (3 - 2 * t);

/** Piecewise C1 interpolation between [x, y] keyframes. Keys must be sorted by x. */
export function sampleKeys(keys, x) {
  if (x <= keys[0][0]) return keys[0][1];
  const last = keys[keys.length - 1];
  if (x >= last[0]) return last[1];
  for (let i = 0; i < keys.length - 1; i++) {
    const [x0, y0] = keys[i];
    const [x1, y1] = keys[i + 1];
    if (x <= x1) {
      const t = (x - x0) / (x1 - x0);
      return lerp(y0, y1, t * t * (3 - 2 * t));
    }
  }
  return last[1];
}

export function linearKeys(keys, x) {
  if (x <= keys[0][0]) return keys[0][1];
  const last = keys[keys.length - 1];
  if (x >= last[0]) return last[1];
  for (let i = 0; i < keys.length - 1; i++) {
    const [x0, y0] = keys[i];
    const [x1, y1] = keys[i + 1];
    if (x <= x1) return lerp(y0, y1, (x - x0) / (x1 - x0));
  }
  return last[1];
}

/**
 * Parametric grid surface. fn(u, v, target) fills target with the point at u,v in [0,1].
 * `outward` is a rough outward direction; winding is flipped automatically to match it.
 */
export function gridGeometry(nu, nv, fn, { outward = null, uvScale = [1, 1] } = {}) {
  const cols = nu + 1;
  const rows = nv + 1;
  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const tmp = new THREE.Vector3();
  for (let j = 0; j < rows; j++) {
    const v = j / nv;
    for (let i = 0; i < cols; i++) {
      const u = i / nu;
      fn(u, v, tmp);
      const idx = j * cols + i;
      positions[idx * 3] = tmp.x;
      positions[idx * 3 + 1] = tmp.y;
      positions[idx * 3 + 2] = tmp.z;
      uvs[idx * 2] = u * uvScale[0];
      uvs[idx * 2 + 1] = v * uvScale[1];
    }
  }
  const indices = [];
  for (let j = 0; j < nv; j++) {
    for (let i = 0; i < nu; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices.push(a, b, d, a, d, c);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  if (outward) {
    const n = geo.getAttribute('normal');
    const mid = Math.floor(nv * 0.5) * cols + Math.floor(nu * 0.5);
    const dot = n.getX(mid) * outward.x + n.getY(mid) * outward.y + n.getZ(mid) * outward.z;
    if (dot < 0) {
      const idx = geo.getIndex().array;
      for (let i = 0; i < idx.length; i += 3) {
        const t = idx[i + 1];
        idx[i + 1] = idx[i + 2];
        idx[i + 2] = t;
      }
      geo.getIndex().needsUpdate = true;
      geo.computeVertexNormals();
    }
  }
  return geo;
}

/** Convex-ish disk patch (superellipse, circle) built as a polar grid. */
export function diskPatch(pointFn, rings = 8, segs = 64, outward = new THREE.Vector3(0, 0, 1)) {
  const positions = [0, 0, 0];
  const uvs = [0.5, 0.5];
  const tmp = new THREE.Vector3();
  pointFn(0, 0, tmp);
  positions[0] = tmp.x;
  positions[1] = tmp.y;
  positions[2] = tmp.z;
  const ringCount = segs;
  for (let j = 1; j <= rings; j++) {
    const r = j / rings;
    for (let i = 0; i < ringCount; i++) {
      const th = (i / ringCount) * Math.PI * 2;
      pointFn(r, th, tmp);
      positions.push(tmp.x, tmp.y, tmp.z);
      uvs.push(0.5 + 0.5 * r * Math.cos(th), 0.5 + 0.5 * r * Math.sin(th));
    }
  }
  const indices = [];
  const ring = (j, i) => 1 + (j - 1) * ringCount + (i % ringCount);
  for (let i = 0; i < ringCount; i++) {
    indices.push(0, ring(1, i), ring(1, i + 1));
  }
  for (let j = 1; j < rings; j++) {
    for (let i = 0; i < ringCount; i++) {
      const a = ring(j, i);
      const b = ring(j, i + 1);
      const c = ring(j + 1, i);
      const d = ring(j + 1, i + 1);
      indices.push(a, c, d, a, d, b);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  const n = geo.getAttribute('normal');
  // Use a vertex on the second ring for orientation (center can have a singular normal).
  const probe = 1 + ringCount + Math.floor(ringCount * 0.1);
  const dot = n.getX(probe) * outward.x + n.getY(probe) * outward.y + n.getZ(probe) * outward.z;
  if (dot < 0) {
    const idx = geo.getIndex().array;
    for (let i = 0; i < idx.length; i += 3) {
      const t = idx[i + 1];
      idx[i + 1] = idx[i + 2];
      idx[i + 2] = t;
    }
    geo.getIndex().needsUpdate = true;
    geo.computeVertexNormals();
  }
  return geo;
}

export function superellipsePoint(cx, cy, a, b, n = 4) {
  return (r, th, target) => {
    const ct = Math.cos(th);
    const st = Math.sin(th);
    const px = cx + a * r * Math.sign(ct) * Math.pow(Math.abs(ct), 2 / n);
    const py = cy + b * r * Math.sign(st) * Math.pow(Math.abs(st), 2 / n);
    return target.set(px, py, 0);
  };
}

/** Superellipse boundary points in the XY plane. */
export function superellipseBoundary(cx, cy, a, b, n = 4, count = 96) {
  const pts = [];
  for (let i = 0; i < count; i++) {
    const th = (i / count) * Math.PI * 2;
    const ct = Math.cos(th);
    const st = Math.sin(th);
    pts.push([
      cx + a * Math.sign(ct) * Math.pow(Math.abs(ct), 2 / n),
      cy + b * Math.sign(st) * Math.pow(Math.abs(st), 2 / n),
    ]);
  }
  return pts;
}

export function tube(points, radius, material, { closed = false, segments = 64, radialSegments = 8, tension = 0.5 } = {}) {
  const curve = new THREE.CatmullRomCurve3(points, closed, 'catmullrom', tension);
  curve.arcLengthDivisions = 400;
  const geo = new THREE.TubeGeometry(curve, segments, radius, radialSegments, closed);
  return new THREE.Mesh(geo, material);
}

export function tubeFromVectors(points, radius, material, opts) {
  return tube(points.map((p) => p.clone()), radius, material, opts);
}

export function rbox(w, h, d, radius, material, segments = 4) {
  const r = Math.min(radius, Math.min(w, h, d) * 0.49);
  return new THREE.Mesh(new RoundedBoxGeometry(w, h, d, segments, r), material);
}

export function mesh(geometry, material, { pos, rot, scale, cast = true, receive = true, name } = {}) {
  const m = new THREE.Mesh(geometry, material);
  if (pos) m.position.set(pos[0], pos[1], pos[2]);
  if (rot) m.rotation.set(rot[0], rot[1], rot[2]);
  if (scale) {
    if (Array.isArray(scale)) m.scale.set(scale[0], scale[1], scale[2]);
    else m.scale.setScalar(scale);
  }
  m.castShadow = cast;
  m.receiveShadow = receive;
  if (name) m.name = name;
  return m;
}

export function group(name, ...children) {
  const g = new THREE.Group();
  if (name) g.name = name;
  for (const c of children) if (c) g.add(c);
  return g;
}

export function canvasTexture(w, h, draw, { srgb = true, anisotropy = 8, wrapS = THREE.ClampToEdgeWrapping, wrapT = THREE.ClampToEdgeWrapping } = {}) {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  draw(ctx, w, h);
  const tex = new THREE.CanvasTexture(canvas);
  if (srgb) tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = anisotropy;
  tex.wrapS = wrapS;
  tex.wrapT = wrapT;
  tex.needsUpdate = true;
  return tex;
}

export function roundRectPath(ctx, x, y, w, h, r) {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

export function radialGlowTexture(size = 256, inner = 'rgba(255,255,255,1)', mid = 'rgba(255,255,255,0.35)', outer = 'rgba(255,255,255,0)') {
  return canvasTexture(size, size, (ctx, w, h) => {
    const g = ctx.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
    g.addColorStop(0, inner);
    g.addColorStop(0.35, mid);
    g.addColorStop(1, outer);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
  }, { srgb: true });
}

/** Soft elliptical shadow drawn in a canvas. */
export function contactShadowTexture(w = 256, h = 512) {
  return canvasTexture(w, h, (ctx, cw, ch) => {
    ctx.clearRect(0, 0, cw, ch);
    ctx.save();
    ctx.translate(cw / 2, ch / 2);
    ctx.scale(1, ch / cw);
    const g = ctx.createRadialGradient(0, 0, cw * 0.08, 0, 0, cw * 0.5);
    g.addColorStop(0, 'rgba(0,0,0,0.96)');
    g.addColorStop(0.38, 'rgba(0,0,0,0.72)');
    g.addColorStop(0.68, 'rgba(0,0,0,0.28)');
    g.addColorStop(0.88, 'rgba(0,0,0,0.07)');
    g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 0, cw * 0.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }, { srgb: true });
}

export function addDiamond(w, h, radius, material, depth = 0.035) {
  const shape = new THREE.Shape();
  const pts = [[0, h], [w, 0], [0, -h], [-w, 0]];
  shape.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < 4; i++) shape.lineTo(pts[i][0], pts[i][1]);
  shape.closePath();
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: true,
    bevelThickness: 0.006,
    bevelSize: 0.006,
    bevelSegments: 2,
    curveSegments: 2,
  });
  geo.translate(0, 0, -depth / 2);
  return mesh(geo, material, { cast: true, receive: false });
}
