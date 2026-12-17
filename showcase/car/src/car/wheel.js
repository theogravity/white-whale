import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { DIM } from './dimensions.js';
import { roundedBox } from '../utils.js';

function makeTireProfile() {
  const R = DIM.wheelR;
  const b = DIM.rimR;
  const g = 0.0105;
  const P = [
    [b, -0.088],
    [b + 0.006, -0.106],
    [b + 0.022, -0.119],
    [b + 0.048, -0.1225],
    [R - 0.036, -0.121],
    [R - 0.017, -0.113],
    [R - 0.004, -0.096],
    [R - 0.0005, -0.078],
    // circumferential groove 1
    [R, -0.057],
    [R - g, -0.052],
    [R - g, -0.04],
    [R, -0.035],
    [R, -0.011],
    // centre groove
    [R - g, -0.006],
    [R - g, 0.006],
    [R, 0.011],
    [R, 0.035],
    // groove 3
    [R, 0.04],
    [R - g, 0.052],
    [R, 0.057],
    [R, 0.078],
    [R - 0.0005, 0.096],
    [R - 0.004, 0.113],
    [R - 0.017, 0.121],
    [R - 0.036, 0.1225],
    [b + 0.048, 0.119],
    [b + 0.022, 0.106],
    [b + 0.006, 0.088],
    [b, 0.082],
  ];
  return P.map(([r, a]) => new THREE.Vector2(r, a));
}

let _tireGeo = null;
function getTireGeometry() {
  if (!_tireGeo) {
    _tireGeo = new THREE.LatheGeometry(makeTireProfile(), 96, 0, Math.PI * 2);
    _tireGeo.rotateZ(-Math.PI / 2);
    _tireGeo.computeVertexNormals();
  }
  return _tireGeo;
}

/**
 * Every wheel is merged into a handful of draw calls grouped by material:
 * tire, machined alloy, gloss black, barrel, brake rotor, brake hat, drilled holes, cap.
 */
function makeWheelGeometry(materials, side) {
  const buckets = new Map();
  const _m = new THREE.Matrix4();
  const _q = new THREE.Quaternion();
  const _e = new THREE.Euler();
  const _p = new THREE.Vector3();
  const _s = new THREE.Vector3(1, 1, 1);

  const add = (geo, mat, x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0) => {
    // Always transform a private copy: non-indexed reusable templates
    // (RoundedBoxGeometry spokes/inserts) must not accumulate earlier matrices.
    const g = geo.index ? geo.toNonIndexed() : geo.clone();
    _e.set(rx, ry, rz);
    _q.setFromEuler(_e);
    _p.set(x, y, z);
    _m.compose(_p, _q, _s);
    g.applyMatrix4(_m);
    if (!buckets.has(mat)) buckets.set(mat, []);
    buckets.get(mat).push(g);
  };

  const group = new THREE.Group();
  group.name = 'wheelAssembly';

  // Tire with real circumferential tread grooves.
  add(getTireGeometry(), materials.tire);

  // Rim barrel and lips.
  {
    const barrelGeo = new THREE.CylinderGeometry(0.247, 0.247, 0.2, 64, 1, true);
    barrelGeo.rotateZ(Math.PI / 2);
    add(barrelGeo, materials.rimInner, -0.002, 0, 0);

    const lipGeo = new THREE.TorusGeometry(0.252, 0.0135, 14, 72);
    lipGeo.rotateY(Math.PI / 2);
    add(lipGeo, materials.wheelSilver, 0.103, 0, 0);
    add(lipGeo, materials.rimInner, -0.097, 0, 0);
  }

  // Brake rotor, hat, drilled holes and machined slots.
  {
    const discGeo = new THREE.CylinderGeometry(0.182, 0.182, 0.028, 56);
    discGeo.rotateZ(Math.PI / 2);
    add(discGeo, materials.brakeDisc, -0.035, 0, 0);

    const hatGeo = new THREE.CylinderGeometry(0.078, 0.086, 0.045, 32);
    hatGeo.rotateZ(Math.PI / 2);
    add(hatGeo, materials.brakeHat, -0.018, 0, 0);

    const holeGeo = new THREE.CylinderGeometry(0.0052, 0.0052, 0.004, 8);
    holeGeo.rotateZ(Math.PI / 2);
    for (let ring = 0; ring < 2; ring++) {
      const rr = ring === 0 ? 0.122 : 0.152;
      const count = ring === 0 ? 12 : 18;
      for (let i = 0; i < count; i++) {
        const a = (i / count) * Math.PI * 2 + ring * 0.13;
        add(holeGeo, materials.matteBlack, -0.019, Math.cos(a) * rr, Math.sin(a) * rr);
      }
    }
    const slotGeo = new THREE.BoxGeometry(0.003, 0.036, 0.006);
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2 + 0.2;
      add(slotGeo, materials.matteBlack, -0.02, Math.cos(a) * 0.133, Math.sin(a) * 0.133, a + 0.45, 0, 0);
    }
  }

  // Five twin-spoke sets: gloss-black inserts + polished machined split spokes.
  {
    const spokeGeo = new RoundedBoxGeometry(0.028, 0.196, 0.028, 2, 0.0075);
    spokeGeo.translate(0, 0.148, 0);
    const insertGeo = new RoundedBoxGeometry(0.05, 0.172, 0.018, 2, 0.006);
    insertGeo.translate(0, 0.147, 0);

    for (let k = 0; k < 5; k++) {
      const base = (k / 5) * Math.PI * 2 + Math.PI * 0.1;
      add(insertGeo, materials.wheelBlack, 0.075, 0, 0, base, 0, 0);
      for (const dir of [-1, 1]) {
        add(spokeGeo, materials.wheelSilver, 0.091, 0, 0, base + dir * 0.102, 0, 0);
      }
    }
  }

  // Hub, chrome cap ring, cap badge, lug bolts.
  {
    const hubGeo = new THREE.CylinderGeometry(0.064, 0.07, 0.054, 32);
    hubGeo.rotateZ(Math.PI / 2);
    add(hubGeo, materials.wheelSilver, 0.091, 0, 0);

    const capRing = new THREE.TorusGeometry(0.05, 0.006, 10, 48);
    capRing.rotateY(Math.PI / 2);
    add(capRing, materials.chrome, 0.12, 0, 0);

    const capGeo = new THREE.CircleGeometry(0.044, 32);
    capGeo.rotateY(Math.PI / 2);
    add(capGeo, materials.wheelCap, 0.1205, 0, 0);

    const boltGeo = new THREE.CylinderGeometry(0.0068, 0.0068, 0.012, 6);
    boltGeo.rotateZ(Math.PI / 2);
    const boltHeadGeo = new THREE.CylinderGeometry(0.009, 0.009, 0.005, 6);
    boltHeadGeo.rotateZ(Math.PI / 2);
    for (let i = 0; i < 5; i++) {
      const a = (i / 5) * Math.PI * 2 + Math.PI / 5;
      add(boltGeo, materials.brakeHat, 0.1215, Math.cos(a) * 0.063, Math.sin(a) * 0.063);
      add(boltHeadGeo, materials.wheelSilver, 0.129, Math.cos(a) * 0.063, Math.sin(a) * 0.063);
    }

    const markGeo = new THREE.BoxGeometry(0.008, 0.0035, 0.02);
    for (let i = 0; i < 10; i++) {
      const a = (i / 10) * Math.PI * 2 + 0.2;
      add(markGeo, materials.brakeDisc, 0.118, Math.cos(a) * 0.226, Math.sin(a) * 0.226, a, 0, 0);
    }
  }

  // Merge each material bucket into one draw call.
  for (const [mat, geos] of buckets) {
    const merged = geos.length === 1 ? geos[0] : mergeGeometries(geos, false);
    if (!merged) {
      // Fallback should never happen, but keep every part visible if it does.
      geos.forEach((g) => group.add(new THREE.Mesh(g, mat)));
      continue;
    }
    if (geos.length > 1) geos.forEach((g) => g.dispose());
    const mesh = new THREE.Mesh(merged, mat);
    if (
      mat === materials.tire ||
      mat === materials.wheelSilver ||
      mat === materials.wheelBlack ||
      mat === materials.brakeDisc ||
      mat === materials.rimInner
    ) {
      mesh.castShadow = true;
      mesh.receiveShadow = true;
    }
    if (mat === materials.tire) mesh.name = 'tire';
    if (mat === materials.wheelSilver) mesh.name = 'machinedAlloy';
    group.add(mesh);
  }

  // Brake caliper stays fixed on the upright (merged into two calls where possible).
  {
    const radialAngle = -1.28;
    const cy = Math.cos(radialAngle) * 0.147;
    const cz = Math.sin(radialAngle) * 0.147;
    const bodyMesh = roundedBox(0.064, 0.118, 0.078, materials.caliper, 0.022, 3);
    bodyMesh.position.set(-0.008, cy, cz);
    bodyMesh.rotation.x = radialAngle;
    bodyMesh.castShadow = true;
    bodyMesh.name = 'brakeCaliper';
    group.add(bodyMesh);

    const bridge = roundedBox(0.07, 0.03, 0.088, materials.gunmetal, 0.008, 2);
    bridge.position.set(0.024, cy, cz);
    bridge.rotation.x = radialAngle;
    group.add(bridge);

    const stripe = roundedBox(0.004, 0.062, 0.026, materials.satinSilver, 0.005, 2);
    stripe.position.set(0.026, cy + 0.035, cz);
    stripe.rotation.x = radialAngle;
    group.add(stripe);
  }

  return group;
}

/**
 * Creates one corner unit. Hierarchy:
 * root (positioned at hub centre) → steerPivot (Y rotation) → mirror (flips left side)
 * → spin (wheel geometry). Outer wheel face is +X inside the mirror group.
 */
export function createWheelCorner(materials, side, steerable) {
  const root = new THREE.Group();
  const steerPivot = new THREE.Group();
  root.add(steerPivot);
  const mirror = new THREE.Group();
  mirror.rotation.y = side > 0 ? 0 : Math.PI;
  steerPivot.add(mirror);

  const spin = new THREE.Group();
  spin.add(makeWheelGeometry(materials, side));
  mirror.add(spin);

  return { root, steerPivot, spin, mirror, side, steerable };
}

export { makeWheelGeometry };
