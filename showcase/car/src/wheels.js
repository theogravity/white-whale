import * as THREE from 'three';
import { CAR } from './dims.js';
import { gridGeometry, rbox, mesh, addDiamond } from './utils.js';

const TREAD_INDEX_LO = 5;
const TREAD_INDEX_HI = 19;
const TREAD_POINTS = 24;

function buildTire(materials) {
  const R = CAR.tireR;
  // (radius, axial) profile from inner bead across the tread to the outer bead.
  const profile = [
    [0.262, -0.122], [0.285, -0.129], [0.322, -0.129], [0.352, -0.122],
    [0.371, -0.106], [0.379, -0.083], [0.380, -0.070], [0.371, -0.060],
    [0.380, -0.050], [0.380, -0.022], [0.372, -0.014], [0.380, -0.006],
    [0.380, 0.006], [0.372, 0.014], [0.380, 0.022], [0.380, 0.050],
    [0.371, 0.060], [0.380, 0.070], [0.379, 0.083], [0.371, 0.106],
    [0.352, 0.122], [0.322, 0.129], [0.285, 0.129], [0.262, 0.122],
  ];
  const pts = profile.map(([r, axial]) => new THREE.Vector2(r, axial));
  const geo = new THREE.LatheGeometry(pts, 96);
  geo.rotateZ(Math.PI / 2);

  // Remap V so the tread bump texture's pattern lands exactly on the tread.
  const uv = geo.getAttribute('uv');
  const vLo = TREAD_INDEX_LO / (TREAD_POINTS - 1);
  const vHi = TREAD_INDEX_HI / (TREAD_POINTS - 1);
  for (let i = 0; i < uv.count; i++) {
    const v = uv.getY(i);
    let nv;
    if (v <= vLo) nv = (v / vLo) * 0.33;
    else if (v >= vHi) nv = 0.67 + ((v - vHi) / (1 - vHi)) * 0.33;
    else nv = 0.335 + ((v - vLo) / (vHi - vLo)) * 0.33;
    uv.setY(i, nv);
  }
  uv.needsUpdate = true;
  geo.computeVertexNormals();

  const tire = new THREE.Mesh(geo, materials.tire);
  tire.castShadow = true;
  tire.receiveShadow = true;
  tire.name = 'tire';
  return tire;
}

function buildSidewallRing(side, materials) {
  const outX = side * 0.1305;
  const r0 = 0.266;
  const r1 = 0.35;
  const geo = gridGeometry(
    96,
    2,
    (u, v, p) => {
      const a = u * Math.PI * 2;
      const r = r0 + (r1 - r0) * v;
      p.set(outX, r * Math.cos(a), r * Math.sin(a));
    },
    { outward: new THREE.Vector3(side, 0, 0) },
  );
  const ring = new THREE.Mesh(geo, materials.sidewall);
  ring.castShadow = false;
  ring.receiveShadow = false;
  ring.name = 'tire-sidewall';
  return ring;
}

function buildRim(side, materials) {
  const g = new THREE.Group();
  g.name = 'rim';
  const rimR = CAR.rimR;

  // Inner barrel.
  const barrelMat = materials.rimDark.clone();
  barrelMat.side = THREE.DoubleSide;
  const barrelGeo = new THREE.CylinderGeometry(rimR - 0.004, rimR - 0.004, 0.21, 64, 1, true);
  barrelGeo.rotateZ(Math.PI / 2);
  const barrel = mesh(barrelGeo, barrelMat, { cast: true, receive: true });
  g.add(barrel);

  // Backing disc so you cannot see straight through the wheel.
  const backMat = new THREE.MeshStandardMaterial({ color: 0x050607, roughness: 0.6, metalness: 0.4 });
  const backGeo = new THREE.CircleGeometry(rimR - 0.004, 48);
  backGeo.rotateY(side * Math.PI / 2);
  g.add(mesh(backGeo, backMat, { pos: [side * 0.048, 0, 0], cast: false, receive: false }));

  // Machined outer lip.
  const lipGeo = new THREE.TorusGeometry(rimR - 0.009, 0.0125, 14, 80);
  lipGeo.rotateY(Math.PI / 2);
  g.add(mesh(lipGeo, materials.rimSilver, { pos: [side * 0.107, 0, 0], cast: true }));
  const innerLipGeo = new THREE.TorusGeometry(rimR - 0.033, 0.006, 10, 80);
  innerLipGeo.rotateY(Math.PI / 2);
  g.add(mesh(innerLipGeo, materials.glossBlack, { pos: [side * 0.101, 0, 0], cast: false }));

  // Brake disc + hat + caliper behind the spokes.
  const discGeo = new THREE.CylinderGeometry(0.198, 0.198, 0.024, 64);
  discGeo.rotateZ(Math.PI / 2);
  const discBodyMat = new THREE.MeshStandardMaterial({ color: 0x3e4146, metalness: 0.85, roughness: 0.42, envMapIntensity: 1.0 });
  g.add(mesh(discGeo, discBodyMat, { pos: [side * 0.022, 0, 0], cast: false }));
  const discFace = new THREE.CircleGeometry(0.197, 64);
  discFace.rotateY(side * Math.PI / 2);
  g.add(mesh(discFace, materials.brakeDisc, { pos: [side * 0.036, 0, 0], cast: false, receive: false }));
  const hatGeo = new THREE.CylinderGeometry(0.079, 0.079, 0.034, 40);
  hatGeo.rotateZ(Math.PI / 2);
  g.add(mesh(hatGeo, discBodyMat, { pos: [side * 0.046, 0, 0], cast: false }));

  const caliperAngle = 0.72;
  const caliper = rbox(0.058, 0.165, 0.084, 0.024, materials.caliper, 4);
  caliper.position.set(side * 0.03, Math.cos(caliperAngle) * 0.146, Math.sin(caliperAngle) * 0.146);
  caliper.rotation.x = caliperAngle;
  caliper.castShadow = false;
  g.add(caliper);
  const caliperBadge = rbox(0.012, 0.08, 0.038, 0.006, materials.chrome, 2);
  caliperBadge.position.set(side * 0.063, caliper.position.y, caliper.position.z);
  caliperBadge.rotation.x = caliperAngle;
  caliperBadge.castShadow = false;
  g.add(caliperBadge);

  // Five twin-spoke pairs: ten machined silver spokes.
  const pairBase = 0.12;
  const faceX = side * 0.09;
  for (let k = 0; k < 5; k++) {
    const center = (k / 5) * Math.PI * 2 + pairBase;
    for (const off of [-0.122, 0.122]) {
      const a = center + off;
      const spoke = rbox(0.029, 0.212, 0.041, 0.013, materials.rimSilver, 3);
      spoke.position.set(faceX, Math.cos(a) * 0.146, Math.sin(a) * 0.146);
      spoke.rotation.x = a;
      g.add(spoke);
    }
    // Small machined bridge joining each twin pair near the hub.
    const bridge = rbox(0.026, 0.075, 0.092, 0.014, materials.rimSilver, 3);
    bridge.position.set(faceX - side * 0.004, Math.cos(center) * 0.086, Math.sin(center) * 0.086);
    bridge.rotation.x = center;
    g.add(bridge);
  }

  // Five wide gloss-black aero blades sitting between the twin-spoke pairs.
  for (let k = 0; k < 5; k++) {
    const a = (k / 5) * Math.PI * 2 + pairBase + Math.PI / 5;
    const blade = rbox(0.027, 0.178, 0.098, 0.02, materials.rimDark, 4);
    blade.position.set(side * 0.064, Math.cos(a) * 0.133, Math.sin(a) * 0.133);
    blade.rotation.x = a;
    g.add(blade);
    const bladeEdge = rbox(0.014, 0.152, 0.012, 0.005, materials.rimSilver, 2);
    bladeEdge.position.set(side * 0.081, Math.cos(a) * 0.14, Math.sin(a) * 0.14);
    bladeEdge.rotation.x = a;
    g.add(bladeEdge);
  }

  // Hub and centre cap.
  const hubGeo = new THREE.CylinderGeometry(0.079, 0.088, 0.066, 48);
  hubGeo.rotateZ(Math.PI / 2);
  const hub = mesh(hubGeo, materials.rimSilver, { pos: [side * 0.092, 0, 0], cast: true });
  g.add(hub);
  const hubBevel = new THREE.TorusGeometry(0.081, 0.005, 8, 48);
  hubBevel.rotateY(Math.PI / 2);
  g.add(mesh(hubBevel, materials.rimDark, { pos: [side * 0.123, 0, 0], cast: false }));
  const capGeo = new THREE.CylinderGeometry(0.045, 0.047, 0.02, 40);
  capGeo.rotateZ(Math.PI / 2);
  g.add(mesh(capGeo, materials.glossBlack, { pos: [side * 0.131, 0, 0], cast: false }));
  const capRing = new THREE.TorusGeometry(0.046, 0.005, 8, 44);
  capRing.rotateY(Math.PI / 2);
  g.add(mesh(capRing, materials.chrome, { pos: [side * 0.138, 0, 0], cast: false }));
  const emblem = addDiamond(0.024, 0.037, 0.004, materials.chrome, 0.007);
  emblem.rotation.y = side * Math.PI / 2;
  emblem.position.set(side * 0.143, 0, 0);
  emblem.castShadow = false;
  g.add(emblem);

  // Five lug bolts.
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2 + Math.PI / 2;
    const boltGeo = new THREE.CylinderGeometry(0.009, 0.009, 0.016, 6);
    boltGeo.rotateZ(Math.PI / 2);
    const bolt = mesh(boltGeo, materials.chromeDark, {
      pos: [side * 0.128, Math.cos(a) * 0.059, Math.sin(a) * 0.059],
      cast: false,
    });
    g.add(bolt);
  }

  return g;
}

/** Build one wheel at the origin. Axis is X and `side` (+1 left, -1 right) picks the outer face. */
export function createWheel(materials, side) {
  const wheel = new THREE.Group();
  wheel.name = 'wheel';
  wheel.add(buildTire(materials));
  wheel.add(buildSidewallRing(side, materials));
  wheel.add(buildRim(side, materials));
  return wheel;
}
