import * as THREE from 'three';
import {
  CAR, SIDES, DOORS, HOOD, HATCH, SUNROOF, WINDSHIELD, WINDOW_EDGES,
  beltY, lowY, sideX, archY, sideBottomWithArch, ARCH_HALF_SPAN,
  roofArc, roofHalf, roofY, roofPoint, sunroofPoint,
  hoodPoint, hoodHalf, windshieldPoint, sideGlassPoint, dPillarPoint,
  tailWrapPoint, frontPoint, frontZ,
  rearPoint, rearZ, hatchHalfW, hatchZ,
  hatchGlassHalf, hatchGlassPoint,
} from './dims.js';
import {
  gridGeometry, diskPatch, superellipsePoint, superellipseBoundary,
  tube, rbox, mesh, addDiamond, lerp, clamp, smooth, mesh as makeMesh,
} from './utils.js';
import { createWheel } from './wheels.js';

const OUT = {
  posX: new THREE.Vector3(1, 0, 0),
  negX: new THREE.Vector3(-1, 0, 0),
  posY: new THREE.Vector3(0, 1, 0),
  negY: new THREE.Vector3(0, -1, 0),
  posZ: new THREE.Vector3(0, 0, 1),
  negZ: new THREE.Vector3(0, 0, -1),
};

function addMesh(parent, geo, mat, opts = {}) {
  const m = makeMesh(geo, mat, opts);
  parent.add(m);
  return m;
}

function superellipseOnPlane(cx, cy, a, b, n, mapZ, offset, rings = 8, segs = 64, bulge = 0) {
  const base = superellipsePoint(cx, cy, a, b, n);
  const tmp = new THREE.Vector3();
  return diskPatch((r, th, target) => {
    base(r, th, tmp);
    const z = mapZ(tmp.x, tmp.y) + offset + bulge * (1 - r * r);
    return target.set(tmp.x, tmp.y, z);
  }, rings, segs, OUT.posZ);
}

function superellipseOnRear(cx, cy, a, b, n, mapZ, offset, rings = 8, segs = 64) {
  const base = superellipsePoint(cx, cy, a, b, n);
  const tmp = new THREE.Vector3();
  return diskPatch((r, th, target) => {
    base(r, th, tmp);
    const z = mapZ(tmp.x, tmp.y) - offset;
    return target.set(tmp.x, tmp.y, z);
  }, rings, segs, OUT.negZ);
}

// ---------------------------------------------------------------------------
// Side panels
// ---------------------------------------------------------------------------
function sideStripGeometry(s, z0, z1, bottomFn, topFn, offset, nu, nv) {
  return gridGeometry(nu, nv, (u, v, p) => {
    const z = lerp(z0, z1, u);
    const y = lerp(bottomFn(z), topFn(z), v);
    p.set(s * (sideX(z, y) + offset), y, z);
  }, { outward: new THREE.Vector3(s, 0, 0) });
}

function addArchDetails(parent, s, materials) {
  for (const zc of [CAR.axleF, CAR.axleR]) {
    // Rolled body-colour arch lip.
    const pts = [];
    for (let i = 0; i <= 30; i++) {
      const z = zc + lerp(-ARCH_HALF_SPAN, ARCH_HALF_SPAN, i / 30);
      const y = archY(z, zc);
      if (!Number.isFinite(y)) continue;
      pts.push(new THREE.Vector3(s * (sideX(z, y) + 0.006), y, z));
    }
    const lip = tube(pts, 0.0095, materials.paint, { segments: 64, radialSegments: 8 });
    lip.castShadow = false;
    parent.add(lip);

    // Dark wheel-house liner (a curved tunnel around the tyre).
    const th0 = Math.asin((CAR.floorY - CAR.wheelY) / (CAR.archR - 0.012));
    const linerGeo = gridGeometry(2, 44, (u, v, p) => {
      const th = lerp(th0, Math.PI - th0, v);
      const R = CAR.archR - 0.012;
      const z = zc + R * Math.cos(th);
      const y = CAR.wheelY + R * Math.sin(th);
      const x = s * lerp(0.58, 0.928, u);
      p.set(x, y, z);
    }, { outward: OUT.negY });
    const liner = makeMesh(linerGeo, materials.well, { cast: false, receive: false });
    parent.add(liner);

    // Inner wheel-house wall, clipped at the floor line so it never pokes below the sill.
    const wallR = CAR.archR - 0.005;
    const wallStart = Math.asin((CAR.wheelY - CAR.floorY) / wallR);
    const wall = mesh(new THREE.CircleGeometry(wallR, 36, wallStart, Math.PI - 2 * wallStart), materials.well, {
      pos: [s * 0.585, CAR.wheelY, zc],
      rot: [0, s * Math.PI / 2, 0],
      cast: false,
      receive: false,
    });
    parent.add(wall);
  }
}

// ---------------------------------------------------------------------------
// Window assembly
// ---------------------------------------------------------------------------
function loopPoints(fn, vMin = 0.012, vMax = 0.988, n = 12) {
  const pts = [];
  for (let i = 0; i <= n; i++) pts.push(fn(i / n, vMin));
  for (let i = 1; i <= n; i++) pts.push(fn(1, lerp(vMin, vMax, i / n)));
  for (let i = 1; i <= n; i++) pts.push(fn(1 - i / n, vMax));
  for (let i = 1; i < n; i++) pts.push(fn(0, lerp(vMax, vMin, i / n)));
  return pts;
}

function makeWindowAssembly(s, edges, materials, glassMat) {
  const glassFn = (u, v, target = new THREE.Vector3()) => {
    const z = lerp(edges.zA(v), edges.zB(v), u);
    return sideGlassPoint(s, z, v, target);
  };
  const geo = gridGeometry(18, 26, (u, v, p) => glassFn(u, v, p), {
    outward: new THREE.Vector3(s, 0, 0),
  });
  const glass = makeMesh(geo, glassMat, { cast: false, receive: false });
  glass.renderOrder = 3;
  glass.name = 'side-glass';

  const pts = loopPoints(glassFn);
  const black = tube(pts, 0.021, materials.glossBlack, {
    closed: true, segments: 170, radialSegments: 6, tension: 0.25,
  });
  black.castShadow = false;
  const chromePts = pts.map((p) => p.clone().add(new THREE.Vector3(s * 0.028, 0, 0)));
  const chrome = tube(chromePts, 0.006, materials.windowChrome, {
    closed: true, segments: 170, radialSegments: 7, tension: 0.25,
  });
  chrome.castShadow = false;

  const trim = new THREE.Group();
  trim.name = 'window-trim';
  trim.add(black, chrome);
  return { glass, trim, glassFn };
}

// ---------------------------------------------------------------------------
// Fixed greenhouse
// ---------------------------------------------------------------------------
function addGreenhouseFixed(fixed, materials) {
  // A-pillars (outer paint, inner trim) plus windshield and frit.
  for (const s of SIDES) {
    const pts = [];
    const innerPts = [];
    for (let i = 0; i <= 16; i++) {
      const tt = (i / 16) * 0.985;
      const st = Math.sin(Math.PI * tt);
      const hw = 0.832 - 0.132 * tt - 0.012 * st;
      const z = WINDSHIELD.zBase - 0.84 * tt - 0.105 * (1 - 0.35 * tt) + 0.026 * st;
      const y = WINDSHIELD.yBase + 0.623 * tt + 0.028 * st - 0.030;
      pts.push(new THREE.Vector3(s * (hw + 0.024), y + 0.001 - 0.003 * tt, z + 0.014));
      innerPts.push(new THREE.Vector3(s * (hw - 0.005), y - 0.004, z - 0.024));
    }
    const pillar = tube(pts, 0.0245, materials.paint, { segments: 44, radialSegments: 10 });
    pillar.castShadow = true;
    fixed.add(pillar);
    const inner = tube(innerPts, 0.02, materials.headliner, { segments: 36, radialSegments: 8 });
    inner.castShadow = false;
    fixed.add(inner);
  }

  // Panoramic windshield.
  const wsGeo = gridGeometry(38, 42, (u, t, p) => windshieldPoint(u * 2 - 1, t, p), {
    outward: new THREE.Vector3(0, 0.7, 0.7),
  });
  const ws = makeMesh(wsGeo, materials.windshield, { cast: false, receive: false });
  ws.renderOrder = 3;
  ws.name = 'windshield';
  fixed.add(ws);

  // Black ceramic frit around windshield.
  const fritPts = [];
  for (let i = 0; i <= 16; i++) fritPts.push(windshieldPoint(lerp(-0.985, 0.985, i / 16), 0.012));
  for (let i = 0; i <= 12; i++) fritPts.push(windshieldPoint(0.985, lerp(0.012, 0.988, i / 12)));
  for (let i = 0; i <= 16; i++) fritPts.push(windshieldPoint(lerp(0.985, -0.985, i / 16), 0.988));
  for (let i = 0; i <= 12; i++) fritPts.push(windshieldPoint(-0.985, lerp(0.988, 0.012, i / 12)));
  const frit = tube(fritPts, 0.011, materials.matteBlack, {
    closed: true, segments: 190, radialSegments: 6, tension: 0.22,
  });
  frit.castShadow = false;
  fixed.add(frit);

  // Rain/light sensor and camera pod at the top of the glass.
  const camPos = windshieldPoint(0, 0.91);
  const cam = rbox(0.125, 0.042, 0.10, 0.022, materials.glossBlack, 4);
  cam.position.copy(camPos).add(new THREE.Vector3(0, 0.018, 0.018));
  cam.rotation.x = 0.68;
  fixed.add(cam);
  const camLens = mesh(new THREE.CylinderGeometry(0.018, 0.018, 0.02, 20), materials.glossBlack, {
    pos: [0, cam.position.y + 0.017, cam.position.z + 0.05],
    rot: [0.68, 0, 0],
    cast: false,
  });
  fixed.add(camLens);

  // Cowl panel beneath the windshield.
  const cowlGeo = gridGeometry(28, 6, (u, v, p) => {
    const x = lerp(-0.855, 0.855, u);
    const z = lerp(1.255, 1.34, v);
    const y = 1.052 + 0.012 * Math.sin(Math.PI * v) - 0.025 * Math.pow(Math.abs(x) / 0.855, 4);
    p.set(x, y, z);
  }, { outward: OUT.posY });
  addMesh(fixed, cowlGeo, materials.matteBlack, { cast: false });

  // Windscreen wipers resting at the base of the glass.
  const wiperMat = materials.matteBlack;
  const glassUp = (u, t, off = 0.012) => windshieldPoint(u, t).add(new THREE.Vector3(0, off * 0.65, off));
  const addWiper = (pivotU, bladeUs, bladeT) => {
    const pivot = glassUp(pivotU, 0.018, 0.016);
    const a = glassUp(bladeUs[0], bladeT, 0.015);
    const b = glassUp(bladeUs[1], bladeT, 0.015);
    const bladePts = [];
    for (let i = 0; i <= 6; i++) {
      bladePts.push(glassUp(lerp(bladeUs[0], bladeUs[1], i / 6), bladeT + 0.008 * Math.sin(i * 0.6), 0.018));
    }
    const blade = tube(bladePts, 0.008, wiperMat, { segments: 20, radialSegments: 6 });
    blade.castShadow = false;
    fixed.add(blade);
    const mid = bladePts[3].clone();
    const armPts = [pivot, pivot.clone().lerp(mid, 0.5).add(new THREE.Vector3(0, 0.008, 0.008)), mid];
    const arm = tube(armPts, 0.0065, wiperMat, { segments: 16, radialSegments: 6 });
    arm.castShadow = false;
    fixed.add(arm);
    const hub = mesh(new THREE.CylinderGeometry(0.017, 0.02, 0.035, 16), wiperMat, {
      pos: [pivot.x, pivot.y - 0.01, pivot.z - 0.006],
      rot: [0.7, 0, 0],
      cast: false,
    });
    fixed.add(hub);
    void a;
    void b;
  };
  addWiper(0.48, [0.16, -0.36], 0.028);
  addWiper(-0.28, [-0.36, -0.83], 0.038);

  // Fixed quarter glass.
  for (const s of SIDES) {
    const q = makeWindowAssembly(s, WINDOW_EDGES.quarter, materials, materials.glass);
    fixed.add(q.glass, q.trim);

    // Gloss-black B-pillar between front and rear door glass.
    const bPillarGeo = gridGeometry(5, 24, (u, v, p) => {
      const z0 = WINDOW_EDGES.frontDoor.zB(v) - 0.012;
      const z1 = WINDOW_EDGES.rearDoor.zA(v) + 0.012;
      const z = lerp(z0, z1, u);
      sideGlassPoint(s, z, v, p);
      p.x += s * 0.006;
    }, { outward: new THREE.Vector3(s, 0, 0) });
    addMesh(fixed, bPillarGeo, materials.glossBlack, { cast: false });

    // Body-colour C-pillar between rear door glass and quarter glass.
    const cPillarGeo = gridGeometry(5, 24, (u, v, p) => {
      const z0 = WINDOW_EDGES.rearDoor.zB(v) - 0.008;
      const z1 = WINDOW_EDGES.quarter.zA(v) + 0.008;
      const z = lerp(z0, z1, u);
      sideGlassPoint(s, z, v, p);
      p.x += s * 0.004;
    }, { outward: new THREE.Vector3(s, 0, 0) });
    addMesh(fixed, cPillarGeo, materials.paint, { cast: true });

    // Sculpted D-pillar.
    const dGeo = gridGeometry(7, 26, (u, t, p) => dPillarPoint(s, u, t, p), {
      outward: new THREE.Vector3(s, 0, 0),
    });
    addMesh(fixed, dGeo, materials.paint, { cast: true });

    // Tall taillight wrap on the rear corner of the D-pillar.
    const wrapGeo = gridGeometry(6, 24, (u, t, p) => tailWrapPoint(s, u, t, p), {
      outward: new THREE.Vector3(s, 0, 0),
    });
    const wrapHousing = gridGeometry(6, 24, (u, t, p) => {
      tailWrapPoint(s, lerp(0.05, 0.95, u), lerp(0.02, 0.9, t), p);
      p.x -= s * 0.002;
    }, { outward: new THREE.Vector3(s, 0, 0) });
    void wrapHousing;
    const wrapLens = makeMesh(wrapGeo, materials.lensTail, { cast: false, receive: false });
    wrapLens.renderOrder = 4;
    fixed.add(wrapLens);
    const wrapBladePts = [];
    for (let i = 0; i <= 14; i++) {
      const t = lerp(0.06, 0.84, i / 14);
      const p = tailWrapPoint(s, 0.52, t);
      p.x -= s * 0.011;
      wrapBladePts.push(p);
    }
    const wrapBlade = tube(wrapBladePts, 0.011, materials.tailLED, { segments: 28, radialSegments: 6 });
    wrapBlade.castShadow = false;
    fixed.add(wrapBlade);
    const wrapBlade2Pts = [];
    for (let i = 0; i <= 14; i++) {
      const t = lerp(0.14, 0.72, i / 14);
      const p = tailWrapPoint(s, 0.22, t);
      p.x -= s * 0.011;
      wrapBlade2Pts.push(p);
    }
    const wrapBlade2 = tube(wrapBlade2Pts, 0.007, materials.tailLED, { segments: 24, radialSegments: 6 });
    wrapBlade2.castShadow = false;
    fixed.add(wrapBlade2);
  }
}

// ---------------------------------------------------------------------------
// Roof, sunroof, spoiler, rails
// ---------------------------------------------------------------------------
function addRoofGroup(roofGroup, materials, roofLiner) {
  const roofGeo = gridGeometry(30, 66, (u, v, p) => roofPoint(u * 2 - 1, v, p), { outward: OUT.posY });
  addMesh(roofGroup, roofGeo, materials.paint, { cast: true });

  // Panoramic glass sunroof.
  const srGeo = gridGeometry(24, 42, (u, v, p) => sunroofPoint(u * 2 - 1, v, p), { outward: OUT.posY });
  const sunroof = makeMesh(srGeo, materials.sunroof, { cast: false, receive: false });
  sunroof.renderOrder = 3;
  roofGroup.add(sunroof);

  const srHalfAt = (z) => Math.min(SUNROOF.xHalf, roofHalf(z) - 0.13);
  const framePts = [];
  const push = (x, z) => framePts.push(new THREE.Vector3(x, roofY(z, x) + 0.012, z));
  const N = 10;
  for (let i = 0; i <= N; i++) {
    const z = lerp(SUNROOF.zRear, SUNROOF.zFront, i / N);
    push(-srHalfAt(z), z);
  }
  for (let i = 1; i <= 4; i++) push(lerp(-srHalfAt(SUNROOF.zFront), srHalfAt(SUNROOF.zFront), i / 4), SUNROOF.zFront);
  for (let i = 1; i <= N; i++) {
    const z = lerp(SUNROOF.zFront, SUNROOF.zRear, i / N);
    push(srHalfAt(z), z);
  }
  for (let i = 1; i <= 4; i++) push(lerp(srHalfAt(SUNROOF.zRear), -srHalfAt(SUNROOF.zRear), i / 4), SUNROOF.zRear);
  const srFrame = tube(framePts, 0.021, materials.glossBlack, {
    closed: true, segments: 180, radialSegments: 7, tension: 0.18,
  });
  srFrame.castShadow = false;
  roofGroup.add(srFrame);
  // Centre divider bar.
  const divPts = [];
  const zDiv = -0.5;
  for (let i = 0; i <= 10; i++) {
    const x = lerp(-srHalfAt(zDiv), srHalfAt(zDiv), i / 10);
    divPts.push(new THREE.Vector3(x, roofY(zDiv, x) + 0.013, zDiv));
  }
  const divider = tube(divPts, 0.012, materials.glossBlack, { segments: 40, radialSegments: 7 });
  divider.castShadow = false;
  roofGroup.add(divider);

  // Roof rails (satin silver) and feet.
  for (const s of SIDES) {
    const pts = [];
    for (let i = 0; i <= 18; i++) {
      const z = lerp(0.12, -1.37, i / 18);
      const x = s * (roofHalf(z) - 0.062);
      pts.push(new THREE.Vector3(x, roofY(z, x) + 0.031, z));
    }
    const rail = tube(pts, 0.0115, materials.rail, { segments: 72, radialSegments: 10 });
    rail.castShadow = true;
    roofGroup.add(rail);
    for (const zf of [0.06, -0.62, -1.31]) {
      const x = s * (roofHalf(zf) - 0.062);
      const foot = rbox(0.028, 0.032, 0.095, 0.012, materials.rail, 3);
      foot.position.set(x, roofY(zf, x) + 0.014, zf);
      foot.castShadow = false;
      roofGroup.add(foot);
    }
  }

  // Rear roof spoiler.
  const spGeo = gridGeometry(28, 16, (u, v, p) => {
    const uu = u * 2 - 1;
    const z = lerp(-1.565, -1.865, v);
      const hw = lerp(roofHalf(-1.565), 0.625, smooth(0, 1, v));
    const x = uu * hw;
    const y = roofArc(-1.565) + 0.012 - 0.05 * Math.pow(v, 1.55) - 0.038 * Math.pow(Math.abs(uu), 4);
    p.set(x, y, z);
  }, { outward: OUT.posY });
  addMesh(roofGroup, spGeo, materials.paint, { cast: true });
  const spLipPts = [];
  for (let i = 0; i <= 20; i++) {
    const uu = lerp(-1, 1, i / 20);
    const x = uu * 0.625;
    const y = roofArc(-1.565) + 0.012 - 0.05 - 0.038 * Math.pow(Math.abs(uu), 4);
    spLipPts.push(new THREE.Vector3(x, y - 0.008, -1.862));
  }
  const spLip = tube(spLipPts, 0.009, materials.matteBlack, { segments: 44, radialSegments: 6 });
  spLip.castShadow = false;
  roofGroup.add(spLip);

  // High-mounted brake light under the spoiler lip.
  const hmb = rbox(0.5, 0.012, 0.032, 0.006, materials.tailLED, 2);
  hmb.position.set(0, roofArc(-1.565) + 0.012 - 0.05 - 0.04, -1.83);
  hmb.castShadow = false;
  roofGroup.add(hmb);

  roofGroup.add(roofLiner);
}

// ---------------------------------------------------------------------------
// Doors
// ---------------------------------------------------------------------------
function buildDoors(materials, interiorData) {
  const doors = {};
  for (const [key, door] of Object.entries(DOORS)) {
    const s = door.s;
    const hinge = new THREE.Vector3(s * 0.895, 0, door.zFront + 0.008);
    const pivot = new THREE.Group();
    pivot.name = `door-${key}`;
    pivot.position.copy(hinge);
    const content = new THREE.Group();
    content.position.copy(hinge).multiplyScalar(-1);
    pivot.add(content);

    // Outer skin.
    const skinGeo = sideStripGeometry(
      s, door.zRear, door.zFront,
      (z) => lowY(z) + 0.115, (z) => beltY(z) - 0.024, 0.006, 46, 24,
    );
    const skin = makeMesh(skinGeo, materials.paint, { cast: true, receive: true });
    skin.name = 'door-skin';
    content.add(skin);

    // Chrome lower-door spear.
    const trimGeo = gridGeometry(36, 2, (u, v, p) => {
      const z = lerp(door.zRear + 0.085, door.zFront - 0.085, u);
      const y = lerp(0.502, 0.531, v);
      p.set(s * (sideX(z, y) + 0.018), y, z);
    }, { outward: new THREE.Vector3(s, 0, 0) });
    addMesh(content, trimGeo, materials.chrome, { cast: false });

    // Body-coloured door handle over a gloss-black recess.
    const zh = door.zRear + 0.175;
    const yh = 0.934;
    const sxh = sideX(zh, yh) + 0.006;
    const recess = rbox(0.026, 0.05, 0.185, 0.021, materials.glossBlack, 3);
    recess.position.set(s * (sxh + 0.006), yh, zh);
    recess.castShadow = false;
    content.add(recess);
    const handle = rbox(0.042, 0.043, 0.172, 0.021, materials.paint, 5);
    handle.position.set(s * (sxh + 0.036), yh, zh);
    content.add(handle);
    const handleChrome = rbox(0.009, 0.007, 0.108, 0.003, materials.chrome, 2);
    handleChrome.position.set(s * (sxh + 0.056), yh - 0.021, zh);
    handleChrome.castShadow = false;
    content.add(handleChrome);
    const handleBase = rbox(0.032, 0.028, 0.036, 0.01, materials.paintDeep, 2);
    handleBase.position.set(s * (sxh + 0.021), yh - 0.003, zh + 0.085);
    content.add(handleBase);

    // Window glass + black/chrome frame.
    const edges = door.row === 'front' ? WINDOW_EDGES.frontDoor : WINDOW_EDGES.rearDoor;
    const win = makeWindowAssembly(s, edges, materials, materials.glass);
    content.add(win.glass, win.trim);

    // Sculpted door mirror on front doors.
    if (door.row === 'front') {
      const baseX = sideX(0.95, 1.04) + 0.016;
      const sail = rbox(0.085, 0.052, 0.115, 0.024, materials.glossBlack, 4);
      sail.position.set(s * baseX, 1.055, 0.955);
      content.add(sail);
      const arm = rbox(0.09, 0.04, 0.07, 0.022, materials.glossBlack, 4);
      arm.position.set(s * (baseX + 0.048), 1.095, 0.915);
      arm.rotation.z = s * -0.35;
      content.add(arm);

      const mg = new THREE.Group();
      mg.position.set(s * 1.08, 1.145, 0.895);
      mg.rotation.y = s * -0.12;
      mg.rotation.z = s * 0.035;
      const cap = mesh(new THREE.SphereGeometry(1, 32, 20), materials.paint, {
        scale: [0.105, 0.058, 0.07],
        cast: true,
        receive: true,
      });
      mg.add(cap);
      const lower = mesh(new THREE.SphereGeometry(1, 24, 16), materials.glossBlack, {
        pos: [0, -0.036, 0.004],
        scale: [0.094, 0.026, 0.058],
        cast: true,
      });
      mg.add(lower);
      const back = mesh(new THREE.SphereGeometry(1, 24, 16), materials.glossBlack, {
        pos: [0, -0.002, -0.04],
        scale: [0.097, 0.051, 0.034],
        cast: false,
      });
      mg.add(back);
      const glass = mesh(new THREE.PlaneGeometry(0.168, 0.072), materials.mirrorGlass, {
        pos: [0, 0.001, -0.0752],
        rot: [0, Math.PI, 0],
        cast: false,
        receive: false,
      });
      mg.add(glass);
      const indicator = rbox(0.095, 0.008, 0.012, 0.004, materials.amberLED, 2);
      indicator.position.set(s * 0.022, 0.016, 0.064);
      indicator.rotation.y = s * -0.25;
      indicator.castShadow = false;
      mg.add(indicator);
      content.add(mg);
    }

    // Inner trim with armrest, speaker, handles and ambient ribbon.
    const trim = interiorData.buildDoorTrim(door, materials);
    content.add(trim);

    doors[key] = { pivot, content, hinge, s, door };
  }
  return doors;
}

// ---------------------------------------------------------------------------
// Front fascia, grille, and headlights
// ---------------------------------------------------------------------------
function buildHeadlight(s, materials, textures, frontGroup) {
  const g = new THREE.Group();
  g.name = 'headlight';
  const xOf = (u) => s * (0.445 + 0.378 * u);
  const ycOf = (u) => 0.853 + 0.012 * u;
  const hhOf = (u) => 0.022 + 0.014 * Math.pow(u, 0.75);
  const pt = (u, v, off = 0, bulge = 0, target = new THREE.Vector3()) => {
    const x = xOf(u);
    const y = ycOf(u) + (v * 2 - 1) * hhOf(u);
    const z = frontZ(x, y) + 0.042 + off + bulge * Math.sin(Math.PI * u) * Math.sin(Math.PI * v);
    return target.set(x, y, z);
  };

  // Gloss-black housing following the bumper wrap.
  const housingGeo = gridGeometry(22, 6, (u, v, p) => pt(u, v, -0.026, 0, p), { outward: OUT.posZ });
  addMesh(g, housingGeo, materials.glossBlack, { cast: false });

  // Bright bezel framing the lens.
  const ring = [];
  for (let i = 0; i <= 12; i++) ring.push(pt(lerp(0.015, 0.985, i / 12), 0.05, -0.018));
  for (let i = 1; i <= 4; i++) ring.push(pt(0.985, lerp(0.05, 0.95, i / 4), -0.018));
  for (let i = 1; i <= 12; i++) ring.push(pt(lerp(0.985, 0.015, i / 12), 0.95, -0.018));
  for (let i = 1; i < 4; i++) ring.push(pt(0.015, lerp(0.95, 0.05, i / 4), -0.018));
  const bezel = tube(ring, 0.0048, materials.windowChrome, {
    closed: true, segments: 120, radialSegments: 6, tension: 0.14,
  });
  bezel.castShadow = false;
  g.add(bezel);

  // Angular LED daytime-running signature: top blade, outer hook, lower accent.
  const line = (pts, radius, mat) => {
    const m = tube(pts, radius, mat, { segments: pts.length * 2 + 4, radialSegments: 6 });
    m.castShadow = false;
    g.add(m);
  };
  const drlTop = [];
  for (let i = 0; i <= 14; i++) drlTop.push(pt(lerp(0.055, 0.93, i / 14), 0.79, -0.006));
  line(drlTop, 0.0062, materials.drlLED);
  const drlHook = [];
  for (let i = 0; i <= 6; i++) drlHook.push(pt(0.93, lerp(0.79, 0.2, i / 6), -0.006));
  line(drlHook, 0.0062, materials.drlLED);
  const drlLow = [];
  for (let i = 0; i <= 8; i++) drlLow.push(pt(lerp(0.09, 0.5, i / 8), 0.22, -0.006));
  line(drlLow, 0.0042, materials.drlLED);

  // Twin LED projector modules with machined chrome bowls.
  for (const [uu, vv, rad] of [[0.31, 0.46, 0.021], [0.6, 0.49, 0.0195]]) {
    const p = pt(uu, vv, -0.008);
    const bowl = mesh(new THREE.CylinderGeometry(rad, rad * 0.92, 0.026, 24), materials.chrome, {
      pos: [p.x, p.y, p.z],
      rot: [Math.PI / 2, 0, 0],
      cast: false,
    });
    g.add(bowl);
    const lens = mesh(new THREE.CircleGeometry(rad * 0.74, 24), materials.headLED, {
      pos: [p.x, p.y, p.z + 0.016],
      cast: false,
      receive: false,
    });
    lens.renderOrder = 1;
    g.add(lens);
    const trimRing = mesh(new THREE.TorusGeometry(rad, 0.004, 8, 26), materials.chrome, {
      pos: [p.x, p.y, p.z + 0.018],
      cast: false,
    });
    g.add(trimRing);
  }

  // Satin inner blade and amber side marker.
  const accent = [];
  for (let i = 0; i <= 8; i++) accent.push(pt(lerp(0.08, 0.43, i / 8), 0.33, -0.007));
  line(accent, 0.0035, materials.satin);
  const marker = [];
  for (let i = 0; i <= 4; i++) marker.push(pt(0.84, lerp(0.22, 0.43, i / 4), -0.006));
  line(marker, 0.0042, materials.amberLED);

  // Clear outer lens cover.
  const lensGeo = gridGeometry(26, 8, (u, v, p) => pt(u, v, -0.004, 0.008, p), { outward: OUT.posZ });
  const lens = makeMesh(lensGeo, materials.lensClear, { cast: false, receive: false });
  lens.renderOrder = 5;
  g.add(lens);

  // Additive glow sprite (animated with the headlight toggle).
  const glowPos = pt(0.58, 0.52, 0.09);
  const glowMat = new THREE.SpriteMaterial({
    map: textures.glowWhite,
    color: 0xdbeaff,
    transparent: true,
    opacity: 0,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const glow = new THREE.Sprite(glowMat);
  glow.position.copy(glowPos);
  glow.scale.set(0.8, 0.52, 1);
  glow.userData.baseScale = [0.8, 0.52];
  g.add(glow);

  frontGroup.add(g);
  return { group: g, glow, glowPos, center: pt(0.58, 0.5, 0) };
}

function buildFrontGroup(materials, textures) {
  const frontGroup = new THREE.Group();
  frontGroup.name = 'front-fascia';

  // Sculpted bumper / fascia skin.
  const fasciaGeo = gridGeometry(44, 30, (u, v, p) => frontPoint(u * 2 - 1, v, p), { outward: OUT.posZ });
  addMesh(frontGroup, fasciaGeo, materials.paint, { cast: true });

  // --- Wide rounded grille ---
  const gcx = 0;
  const gcy = 0.646;
  const ga = 0.515;
  const gb = 0.148;
  const gn = 5.2;
  addMesh(frontGroup, superellipseOnPlane(gcx, gcy, ga, gb, gn, frontZ, 0.012, 10, 72), materials.glossBlack, { cast: false });

  const gBoundary = superellipseBoundary(gcx, gcy, ga + 0.005, gb + 0.005, gn, 96)
    .map(([x, y]) => new THREE.Vector3(x, y, frontZ(x, y) + 0.026));
  const gSurround = tube(gBoundary, 0.0052, materials.satin, {
    closed: true, segments: 150, radialSegments: 7, tension: 0.25,
  });
  gSurround.castShadow = false;
  frontGroup.add(gSurround);

  // Horizontal satin-chrome blades.
  for (const dy of [-0.112, -0.056, 0, 0.056, 0.112]) {
    const yc = gcy + dy;
    const xMax = ga * Math.pow(Math.max(0.05, 1 - Math.pow(Math.abs(dy) / gb, gn)), 1 / gn) * 0.955;
    const bladeGeo = gridGeometry(40, 2, (u, v, p) => {
      const x = lerp(-xMax, xMax, u);
      const y = yc + (v - 0.5) * 0.011;
      p.set(x, y, frontZ(x, y) + 0.031 + 0.004 * (1 - Math.pow(Math.abs(u * 2 - 1), 3)));
    }, { outward: OUT.posZ });
    addMesh(frontGroup, bladeGeo, materials.windowChrome, { cast: false });
  }

  // Subtle parametric diamond mesh between the blades.
  const studGeo = new THREE.BoxGeometry(0.0115, 0.0115, 0.008);
  const studRows = [-0.084, -0.028, 0.028, 0.084];
  const studs = [];
  for (const dy of studRows) {
    const y = gcy + dy;
    const xMax = ga * Math.pow(Math.max(0.05, 1 - Math.pow(Math.abs(dy) / gb, gn)), 1 / gn) * 0.9;
    for (let i = -5; i <= 5; i++) {
      const x = (i / 5) * xMax;
      studs.push({ x, y, z: frontZ(x, y) + 0.027 });
    }
  }
  const studMesh = new THREE.InstancedMesh(studGeo, materials.chromeDark, studs.length);
  const dummy = new THREE.Object3D();
  studs.forEach((st, i) => {
    dummy.position.set(st.x, st.y, st.z);
    dummy.rotation.set(0, 0, Math.PI / 4);
    dummy.updateMatrix();
    studMesh.setMatrixAt(i, dummy.matrix);
  });
  studMesh.instanceMatrix.needsUpdate = true;
  studMesh.castShadow = false;
  frontGroup.add(studMesh);

  // Central diamond emblem.
  const emY = gcy;
  const emBaseZ = frontZ(0, emY) + 0.034;
  const emOuter = addDiamond(0.07, 0.088, 0.008, materials.chrome, 0.014);
  emOuter.position.set(0, emY, emBaseZ + 0.008);
  emOuter.castShadow = false;
  frontGroup.add(emOuter);
  const emInner = addDiamond(0.047, 0.06, 0.006, materials.glossBlack, 0.009);
  emInner.position.set(0, emY, emBaseZ + 0.017);
  emInner.castShadow = false;
  frontGroup.add(emInner);
  const emCore = addDiamond(0.011, 0.038, 0.003, materials.chrome, 0.007);
  emCore.position.set(0, emY, emBaseZ + 0.024);
  emCore.castShadow = false;
  frontGroup.add(emCore);

  // --- Wide lower intake ---
  const icy = 0.362;
  const ia = 0.565;
  const ib = 0.055;
  const inn = 5.2;
  addMesh(frontGroup, superellipseOnPlane(0, icy, ia, ib, inn, frontZ, 0.012, 8, 64), materials.glossBlack, { cast: false });
  const iBoundary = superellipseBoundary(0, icy, ia + 0.005, ib + 0.005, inn, 72)
    .map(([x, y]) => new THREE.Vector3(x, y, frontZ(x, y) + 0.026));
  const iSurround = tube(iBoundary, 0.0055, materials.satin, {
    closed: true, segments: 120, radialSegments: 6, tension: 0.25,
  });
  iSurround.castShadow = false;
  frontGroup.add(iSurround);
  const intakeBladeGeo = gridGeometry(28, 2, (u, v, p) => {
    const x = lerp(-0.42, 0.42, u);
    const y = icy + (v - 0.5) * 0.013;
    p.set(x, y, frontZ(x, y) + 0.032);
  }, { outward: OUT.posZ });
  addMesh(frontGroup, intakeBladeGeo, materials.satin, { cast: false });
  for (const fx of [-0.24, 0.24]) {
    const finGeo = gridGeometry(2, 5, (u, v, p) => {
      const x = fx + (u - 0.5) * 0.013;
      const y = lerp(icy - 0.04, icy + 0.04, v);
      p.set(x, y, frontZ(x, y) + 0.032);
    }, { outward: OUT.posZ });
    addMesh(frontGroup, finGeo, materials.chromeDark, { cast: false });
  }

  // --- Corner air curtains ---
  for (const s of SIDES) {
    const cx = s * 0.7;
    const cy = 0.512;
    addMesh(frontGroup, superellipseOnPlane(cx, cy, 0.048, 0.102, 3.6, frontZ, 0.012, 6, 40), materials.glossBlack, { cast: false });
    for (const ox of [-0.012, 0.012]) {
      const vGeo = gridGeometry(2, 6, (u, v, p) => {
        const x = cx + ox + (u - 0.5) * 0.011;
        const y = lerp(cy - 0.07, cy + 0.07, v);
        p.set(x, y, frontZ(x, y) + 0.028);
      }, { outward: OUT.posZ });
      addMesh(frontGroup, vGeo, ox < 0 ? materials.satin : materials.chromeDark, { cast: false });
    }
  }

  // Low front splitter and satin skid accent.
  const splitter = rbox(1.44, 0.026, 0.075, 0.012, materials.cladding, 4);
  splitter.position.set(0, 0.264, 2.32);
  splitter.castShadow = true;
  frontGroup.add(splitter);
  const splitterTrim = rbox(0.54, 0.012, 0.02, 0.005, materials.satin, 2);
  splitterTrim.position.set(0, 0.279, 2.375);
  splitterTrim.castShadow = false;
  frontGroup.add(splitterTrim);

  // Parking sensors.
  for (const px of [-0.55, -0.2, 0.2, 0.55]) {
    const sensor = mesh(new THREE.CircleGeometry(0.011, 16), materials.chromeDark, {
      pos: [px, 0.445, frontZ(px, 0.445) + 0.012],
      cast: false,
    });
    frontGroup.add(sensor);
  }

  const headlights = SIDES.map((s) => buildHeadlight(s, materials, textures, frontGroup));
  return { frontGroup, headlights };
}

// ---------------------------------------------------------------------------
// Rear bumper group
// ---------------------------------------------------------------------------
function buildRearGroup(materials) {
  const rearGroup = new THREE.Group();
  rearGroup.name = 'rear-fascia';

  const fasciaGeo = gridGeometry(40, 26, (u, v, p) => rearPoint(u * 2 - 1, v, p), { outward: OUT.negZ });
  addMesh(rearGroup, fasciaGeo, materials.paint, { cast: true });

  // Lower valance and brushed skid plate.
  addMesh(rearGroup, superellipseOnRear(0, 0.405, 0.58, 0.078, 4.2, rearZ, 0.012, 8, 64), materials.cladding, { cast: false });
  const skidGeo = gridGeometry(24, 2, (u, v, p) => {
    const x = lerp(-0.31, 0.31, u);
    const y = 0.312 + v * 0.018;
    p.set(x, y, rearZ(x, y) - 0.026);
  }, { outward: OUT.negZ });
  addMesh(rearGroup, skidGeo, materials.satin, { cast: false });

  // Full-width chrome accent.
  const stripGeo = gridGeometry(30, 2, (u, v, p) => {
    const x = lerp(-0.44, 0.44, u);
    const y = 0.585 + v * 0.018;
    p.set(x, y, rearZ(x, y) - 0.015);
  }, { outward: OUT.negZ });
  addMesh(rearGroup, stripGeo, materials.chrome, { cast: false });

  // Corner reflectors.
  for (const s of SIDES) {
    addMesh(rearGroup, superellipseOnRear(s * 0.67, 0.455, 0.058, 0.018, 3.2, rearZ, 0.016, 5, 36), materials.reflectorRed, { cast: false });
    addMesh(rearGroup, superellipseOnRear(s * 0.68, 0.585, 0.038, 0.09, 3.2, rearZ, 0.012, 6, 40), materials.glossBlack, { cast: false });
    const vGeo = gridGeometry(2, 6, (u, v, p) => {
      const x = s * 0.68 + (u - 0.5) * 0.017;
      const y = lerp(0.525, 0.645, v);
      p.set(x, y, rearZ(x, y) - 0.026);
    }, { outward: OUT.negZ });
    addMesh(rearGroup, vGeo, materials.satin, { cast: false });
  }

  // Dual exhaust finishers.
  for (const s of SIDES) {
    addMesh(rearGroup, superellipseOnRear(s * 0.46, 0.468, 0.086, 0.027, 3.6, rearZ, 0.024, 5, 40), materials.satin, { cast: false });
    addMesh(rearGroup, superellipseOnRear(s * 0.46, 0.468, 0.072, 0.018, 3.6, rearZ, 0.032, 4, 36), materials.glossBlack, { cast: false });
  }

  // Rear parking sensors.
  for (const px of [-0.6, -0.22, 0.22, 0.6]) {
    const sensor = mesh(new THREE.CircleGeometry(0.012, 16), materials.chromeDark, {
      pos: [px, 0.72, rearZ(px, 0.72) - 0.01],
      rot: [0, Math.PI, 0],
      cast: false,
    });
    rearGroup.add(sensor);
  }

  return rearGroup;
}

// ---------------------------------------------------------------------------
// Tailgate / hatch
// ---------------------------------------------------------------------------
function buildHatch(materials, textures) {
  const pivot = new THREE.Group();
  pivot.name = 'hatch';
  pivot.position.copy(HATCH.pivot);
  const content = new THREE.Group();
  content.position.copy(HATCH.pivot).multiplyScalar(-1);
  pivot.add(content);

  // Lower outer panel.
  const lowerGeo = gridGeometry(36, 18, (u, v, p) => {
    const y = lerp(HATCH.yBottom, HATCH.yLowerTop, v);
    const x = (u * 2 - 1) * hatchHalfW(y);
    p.set(x, y, hatchZ(x, y));
  }, { outward: OUT.negZ });
  addMesh(content, lowerGeo, materials.paint, { cast: true });

  // Side rails around the rear glass.
  for (const s of SIDES) {
    const railGeo = gridGeometry(6, 26, (u, v, p) => {
      const y = lerp(HATCH.yLowerTop - 0.01, HATCH.ySideTop, v);
      const xIn = hatchGlassHalf(y) - 0.02;
      const xOut = hatchHalfW(y);
      const x = s * lerp(xIn, xOut, u);
      p.set(x, y, hatchZ(x, y));
    }, { outward: OUT.negZ });
    addMesh(content, railGeo, materials.paint, { cast: true });
  }

  // Top rail.
  const topGeo = gridGeometry(32, 10, (u, v, p) => {
    const y = lerp(HATCH.ySideTop - 0.008, HATCH.yTop, v);
    const x = (u * 2 - 1) * hatchHalfW(y);
    p.set(x, y, hatchZ(x, y));
  }, { outward: OUT.negZ });
  addMesh(content, topGeo, materials.paint, { cast: true });

  // Rear glass.
  const glassGeo = gridGeometry(26, 26, (u, v, p) => hatchGlassPoint(u * 2 - 1, v, p), { outward: OUT.negZ });
  const glass = makeMesh(glassGeo, materials.hatchGlass, { cast: false, receive: false });
  glass.renderOrder = 3;
  content.add(glass);

  // Frit border around hatch glass.
  const fritPts = [];
  const gp = (x, y) => new THREE.Vector3(x, y, hatchZ(x, y) - 0.012);
  for (let i = 0; i <= 12; i++) {
    const y = HATCH.yGlass0 + 0.006;
    fritPts.push(gp(lerp(-hatchGlassHalf(y), hatchGlassHalf(y), i / 12), y));
  }
  for (let i = 1; i <= 10; i++) {
    const y = lerp(HATCH.yGlass0 + 0.006, HATCH.yGlass1 - 0.006, i / 10);
    fritPts.push(gp(hatchGlassHalf(y) - 0.004, y));
  }
  for (let i = 1; i <= 12; i++) {
    const y = HATCH.yGlass1 - 0.006;
    fritPts.push(gp(lerp(hatchGlassHalf(y), -hatchGlassHalf(y), i / 12), y));
  }
  for (let i = 1; i < 10; i++) {
    const y = lerp(HATCH.yGlass1 - 0.006, HATCH.yGlass0 + 0.006, i / 10);
    fritPts.push(gp(-hatchGlassHalf(y) + 0.004, y));
  }
  const frit = tube(fritPts, 0.017, materials.matteBlack, {
    closed: true, segments: 170, radialSegments: 6, tension: 0.2,
  });
  frit.castShadow = false;
  content.add(frit);

  // Rear wiper.
  const wiperPivot = gp(0.14, 1.265);
  wiperPivot.z -= 0.02;
  const armEnd = gp(-0.08, 1.288);
  armEnd.z -= 0.02;
  const arm = tube([wiperPivot, wiperPivot.clone().lerp(armEnd, 0.55).add(new THREE.Vector3(0, 0, -0.01)), armEnd], 0.0065, materials.matteBlack, { segments: 16, radialSegments: 6 });
  arm.castShadow = false;
  content.add(arm);
  const bladePts = [];
  for (let i = 0; i <= 8; i++) {
    const x = lerp(-0.24, 0.025, i / 8);
    const p = gp(x, 1.294 + 0.004 * Math.sin(i / 8 * Math.PI));
    p.z -= 0.024;
    bladePts.push(p);
  }
  const blade = tube(bladePts, 0.008, materials.matteBlack, { segments: 22, radialSegments: 6 });
  blade.castShadow = false;
  content.add(blade);
  const wHub = mesh(new THREE.CylinderGeometry(0.022, 0.024, 0.034, 16), materials.matteBlack, {
    pos: [wiperPivot.x, wiperPivot.y, wiperPivot.z + 0.012],
    rot: [Math.PI / 2, 0, 0],
    cast: false,
  });
  content.add(wHub);

  // Inner trim panels (visible when the hatch opens).
  const innerLower = gridGeometry(28, 14, (u, v, p) => {
    const y = lerp(HATCH.yBottom + 0.02, HATCH.yLowerTop - 0.015, v);
    const x = (u * 2 - 1) * (hatchHalfW(y) - 0.035);
    p.set(x, y, hatchZ(x, y) + 0.048);
  }, { outward: OUT.posZ });
  addMesh(content, innerLower, materials.plasticDark, { cast: false });
  for (const s of SIDES) {
    const innerRail = gridGeometry(5, 24, (u, v, p) => {
      const y = lerp(HATCH.yLowerTop + 0.01, HATCH.ySideTop - 0.01, v);
      const x0 = hatchGlassHalf(y) + 0.01;
      const x1 = hatchHalfW(y) - 0.035;
      const x = s * lerp(x0, x1, u);
      p.set(x, y, hatchZ(x, y) + 0.048);
    }, { outward: OUT.posZ });
    addMesh(content, innerRail, materials.plasticDark, { cast: false });
  }
  const innerTop = gridGeometry(26, 8, (u, v, p) => {
    const y = lerp(HATCH.ySideTop + 0.012, HATCH.yTop - 0.015, v);
    const x = (u * 2 - 1) * (hatchHalfW(y) - 0.035);
    p.set(x, y, hatchZ(x, y) + 0.048);
  }, { outward: OUT.posZ });
  addMesh(content, innerTop, materials.plasticDark, { cast: false });
  const innerHandle = rbox(0.34, 0.032, 0.042, 0.014, materials.brushed, 3);
  innerHandle.position.set(0, 1.09, hatchZ(0, 1.09) + 0.072);
  innerHandle.castShadow = false;
  content.add(innerHandle);
  const innerGlow = rbox(0.52, 0.011, 0.012, 0.005, materials.ambient, 2);
  innerGlow.position.set(0, 1.2, hatchZ(0, 1.2) + 0.068);
  innerGlow.castShadow = false;
  content.add(innerGlow);

  // License plate, chrome strip, wordmark.
  const plateZ = hatchZ(0, 1.04);
  const plateFrame = rbox(0.545, 0.148, 0.022, 0.018, materials.glossBlack, 4);
  plateFrame.position.set(0, 1.04, plateZ - 0.016);
  plateFrame.rotation.x = -0.1;
  plateFrame.castShadow = false;
  content.add(plateFrame);
  const plate = mesh(new THREE.PlaneGeometry(0.5, 0.112), materials.plate, {
    pos: [0, 1.041, plateZ - 0.03],
    rot: [0, Math.PI, 0],
    cast: false,
    receive: false,
  });
  content.add(plate);

  const stripGeo = gridGeometry(20, 2, (u, v, p) => {
    const x = lerp(-0.34, 0.34, u);
    const y = 1.178 + v * 0.016;
    p.set(x, y, hatchZ(x, y) - 0.017);
  }, { outward: OUT.negZ });
  addMesh(content, stripGeo, materials.chrome, { cast: false });

  const wordmark = mesh(new THREE.PlaneGeometry(0.34, 0.053), materials.wordmark, {
    pos: [0, 1.136, hatchZ(0, 1.136) - 0.02],
    rot: [0, Math.PI, 0],
    cast: false,
    receive: false,
  });
  content.add(wordmark);

  // Tall, tapering rear LED clusters.
  const glowSprites = [];
  for (const s of SIDES) {
    const y0 = 0.942;
    const y1 = 1.525;
    const innerX = (y, vNorm) => {
      const lower = 0.59 + 0.035 * vNorm;
      const blend = smooth(1.195, 1.29, y);
      return lerp(lower, hatchGlassHalf(y) + 0.008, blend);
    };
    const clusterPoint = (u, v, off = 0, bulge = 0, target = new THREE.Vector3()) => {
      const y = lerp(y0, y1, v);
      const xIn = innerX(y, v);
      const xOut = hatchHalfW(y) - 0.014;
      const x = s * lerp(xIn, xOut, u);
      const z = hatchZ(x, y) - off - bulge * Math.sin(Math.PI * u) * Math.sin(Math.PI * v);
      return target.set(x, y, z);
    };

    // Dark housing.
    const housingGeo = gridGeometry(6, 26, (u, v, p) => clusterPoint(lerp(0.02, 0.98, u), lerp(0.015, 0.985, v), 0.004, 0, p), { outward: OUT.negZ });
    addMesh(content, housingGeo, materials.glossBlack, { cast: false });

    // LED blades inside the housing.
    const makeBlade = (uFn, v0, v1, radius, segs = 22) => {
      const pts = [];
      for (let i = 0; i <= segs; i++) {
        const t = i / segs;
        const v = lerp(v0, v1, t);
        pts.push(clusterPoint(clamp(uFn(v), 0.06, 0.94), v, 0.011, 0));
      }
      const m = tube(pts, radius, materials.tailLED, { segments: 36, radialSegments: 6 });
      m.castShadow = false;
      content.add(m);
    };
    makeBlade((v) => 0.22 + 0.09 * Math.sin(v * Math.PI), 0.06, 0.94, 0.0095, 18);
    makeBlade((v) => 0.52 - 0.03 * Math.sin(v * Math.PI), 0.05, 0.95, 0.0105, 18);
    makeBlade((v) => 0.8 - 0.1 * v * v, 0.1, 0.92, 0.007, 16);
    for (const vv of [0.3, 0.58, 0.82]) {
      const pts = [];
      for (let i = 0; i <= 8; i++) pts.push(clusterPoint(lerp(0.12, 0.88, i / 8), vv, 0.0125, 0));
      const bar = tube(pts, 0.0055, materials.tailLED, { segments: 18, radialSegments: 6 });
      bar.castShadow = false;
      content.add(bar);
    }

    // Dark-chrome bezel.
    const bezelPts = [];
    for (let i = 0; i <= 10; i++) bezelPts.push(clusterPoint(lerp(0.03, 0.97, i / 10), 0.025, 0.012, 0));
    for (let i = 1; i <= 8; i++) bezelPts.push(clusterPoint(0.97, lerp(0.025, 0.975, i / 8), 0.012, 0));
    for (let i = 1; i <= 10; i++) bezelPts.push(clusterPoint(lerp(0.97, 0.03, i / 10), 0.975, 0.012, 0));
    for (let i = 1; i < 8; i++) bezelPts.push(clusterPoint(0.03, lerp(0.975, 0.025, i / 8), 0.012, 0));
    const bezel = tube(bezelPts, 0.006, materials.chromeDark, { closed: true, segments: 120, radialSegments: 6, tension: 0.15 });
    bezel.castShadow = false;
    content.add(bezel);

    // Outer lens.
    const lensGeo = gridGeometry(10, 28, (u, v, p) => clusterPoint(u, v, 0.02, 0.011, p), { outward: OUT.negZ });
    const lens = makeMesh(lensGeo, materials.lensTail, { cast: false, receive: false });
    lens.renderOrder = 5;
    content.add(lens);

    // Glow sprite.
    const glowPos = clusterPoint(0.5, 0.42, 0.115);
    const glowMat = new THREE.SpriteMaterial({
      map: textures.glowRed,
      color: 0xff2a22,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const glow = new THREE.Sprite(glowMat);
    glow.position.copy(glowPos);
    glow.scale.set(0.65, 0.9, 1);
    glow.userData.baseScale = [0.65, 0.9];
    content.add(glow);
    glowSprites.push(glow);
  }

  return { pivot, content, glowSprites };
}

// ---------------------------------------------------------------------------
// Hood
// ---------------------------------------------------------------------------
function buildHoodGroup(materials) {
  const hoodGroup = new THREE.Group();
  hoodGroup.name = 'hood';
  const geo = gridGeometry(46, 58, (u, v, p) => hoodPoint(u * 2 - 1, v, p), { outward: OUT.posY });
  addMesh(hoodGroup, geo, materials.paint, { cast: true });

  // Dark shut lines along both edges of the hood (ending where the hood wraps around the nose).
  for (const s of SIDES) {
    const seamGeo = gridGeometry(56, 2, (u, v, p) => {
      const z = lerp(HOOD.zStart, 2.235, u);
      const xIn = s * hoodHalf(z);
      const xOut = s * (sideX(z, beltY(z)) + 0.001);
      const x = lerp(xIn, xOut, v);
      p.set(x, beltY(z) + 0.002, z);
    }, { outward: OUT.posY });
    addMesh(hoodGroup, seamGeo, materials.matteBlack, { cast: false });
  }
  return hoodGroup;
}

// ---------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------
export function buildCarBody(materials, textures, interiorData) {
  const fixed = new THREE.Group();
  fixed.name = 'body-fixed';

  // Side panels.
  for (const s of SIDES) {
    // Front fender with wheel arch.
    const fenderGeo = sideStripGeometry(
      s, 1.103, 2.24,
      (z) => sideBottomWithArch(z, CAR.axleF), (z) => beltY(z), 0.0, 76, 28,
    );
    addMesh(fixed, fenderGeo, materials.paint, { cast: true });

    // Rear quarter with wheel arch.
    const quarterGeo = sideStripGeometry(
      s, -2.16, -0.998,
      (z) => sideBottomWithArch(z, CAR.axleR), (z) => beltY(z), 0.0, 76, 28,
    );
    addMesh(fixed, quarterGeo, materials.paint, { cast: true });

    // Rocker panel under the doors.
    const rockerGeo = sideStripGeometry(
      s, -0.998, 1.103,
      (z) => lowY(z), (z) => lowY(z) + 0.105, 0.002, 44, 6,
    );
    addMesh(fixed, rockerGeo, materials.paint, { cast: true });

    // Matte lower cladding on the rocker.
    const cladGeo = gridGeometry(42, 3, (u, v, p) => {
      const z = lerp(-0.99, 1.095, u);
      const y = lowY(z) + 0.006 + v * 0.048;
      p.set(s * (sideX(z, y) + 0.006), y, z);
    }, { outward: new THREE.Vector3(s, 0, 0) });
    addMesh(fixed, cladGeo, materials.cladding, { cast: false });

    addArchDetails(fixed, s, materials);
  }

  // Underbody core / wheel-well backing.
  const under = rbox(1.38, 0.11, 3.7, 0.04, materials.matteBlack, 3);
  under.position.set(0, 0.238, -0.02);
  under.castShadow = false;
  fixed.add(under);

  // Small structural shelf under the front clip so hood gaps never show sky.
  const innerShelf = rbox(1.34, 0.05, 0.9, 0.03, materials.matteBlack, 2);
  innerShelf.position.set(0, 0.9, 1.78);
  innerShelf.visible = false;
  fixed.add(innerShelf);

  // Greenhouse fixed pieces.
  addGreenhouseFixed(fixed, materials);

  // Doors.
  const doors = buildDoors(materials, interiorData);

  // Front fascia + headlights.
  const { frontGroup, headlights } = buildFrontGroup(materials, textures);

  // Rear bumper.
  const rearGroup = buildRearGroup(materials);

  // Roof assembly (roof panel, sunroof, rails, spoiler, headliner).
  const roofGroup = new THREE.Group();
  roofGroup.name = 'roof';
  addRoofGroup(roofGroup, materials, interiorData.roofLiner);

  // Hood.
  const hoodGroup = buildHoodGroup(materials);

  // Hatch.
  const hatch = buildHatch(materials, textures);

  // Wheels.
  const wheels = [];
  const wheelDefs = [
    { key: 'fl', s: 1, z: CAR.axleF, front: true },
    { key: 'fr', s: -1, z: CAR.axleF, front: true },
    { key: 'rl', s: 1, z: CAR.axleR, front: false },
    { key: 'rr', s: -1, z: CAR.axleR, front: false },
  ];
  for (const def of wheelDefs) {
    const root = new THREE.Group();
    root.name = `wheel-${def.key}`;
    root.position.set(def.s * CAR.trackX, CAR.wheelY, def.z);
    root.add(createWheel(materials, def.s));
    wheels.push({ ...def, root, baseX: def.s * CAR.trackX, baseY: CAR.wheelY, baseZ: def.z });
  }

  // Hatch gas strut anchors (world coordinates when closed).
  const struts = SIDES.map((s) => {
    const bodyAnchor = new THREE.Vector3(s * 0.675, 1.13, -1.82);
    const hatchAnchorClosed = new THREE.Vector3(s * 0.66, 1.49, hatchZ(s * 0.66, 1.49) + 0.055);
    return { bodyAnchor, hatchAnchorClosed };
  });

  return {
    fixed, doors, frontGroup, rearGroup, roofGroup, hoodGroup, hatch, wheels,
    headlights, glowSpritesHead: headlights.map((h) => h.glow), glowSpritesTail: hatch.glowSprites,
    struts, hatchPivot: HATCH.pivot.clone(),
  };
}
