import * as THREE from 'three';
import {
  CAR, SIDES, beltY, lowY, sideX, roofY, roofArc, roofHalf,
  SUNROOF, WINDOW_EDGES,
} from './dims.js';
import {
  gridGeometry, rbox, mesh, tube, addDiamond, group, clamp, lerp,
} from './utils.js';

function pipeLine(points, radius, material) {
  return tube(points.map((p) => new THREE.Vector3(...p)), radius, material, { segments: 24, radialSegments: 6 });
}

function addSeat(parent, materials, opts) {
  const {
    x, z, ws = 1, floorTop = 0.30, cushionY = 0.635, depth = 0.52,
    backH = 0.64, backAngle = -0.17, headrest = true, piping = true,
  } = opts;
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  g.name = 'seat';

  const pedH = cushionY - 0.085 - floorTop - 0.015;
  const ped = rbox(0.42 * ws, Math.max(0.02, pedH), depth * 0.8, 0.03, materials.plasticDark, 2);
  ped.position.set(0, floorTop + 0.015 + pedH / 2, -0.01);
  g.add(ped);

  for (const sx of [-1, 1]) {
    const rail = rbox(0.032, 0.035, depth * 0.92, 0.012, materials.brushed, 2);
    rail.position.set(sx * 0.165 * ws, floorTop + 0.018, -0.005);
    g.add(rail);
  }

  // Cushion.
  const cushion = rbox(0.47 * ws, 0.16, depth, 0.066, materials.leather, 5);
  cushion.position.set(0, cushionY, 0);
  g.add(cushion);
  const insert = rbox(0.25 * ws, 0.034, depth * 0.72, 0.016, materials.leatherInsert, 4);
  insert.position.set(0, cushionY + 0.076, 0.018);
  g.add(insert);
  for (const sx of [-1, 1]) {
    const bolster = rbox(0.072, 0.115, depth * 0.86, 0.036, materials.leather, 4);
    bolster.position.set(sx * 0.223 * ws, cushionY + 0.025, -0.006);
    g.add(bolster);
  }
  const thigh = rbox(0.39 * ws, 0.052, 0.085, 0.024, materials.leather, 4);
  thigh.position.set(0, cushionY + 0.048, depth / 2 - 0.072);
  g.add(thigh);
  if (piping) {
    for (const sx of [-1, 1]) {
      const seam = pipeLine([
        [sx * 0.142 * ws, cushionY + 0.092, -depth * 0.3],
        [sx * 0.142 * ws, cushionY + 0.094, 0.0],
        [sx * 0.142 * ws, cushionY + 0.088, depth * 0.27],
      ], 0.0045, materials.piping);
      g.add(seam);
    }
  }

  // Backrest.
  const back = new THREE.Group();
  back.position.set(0, cushionY + 0.018, -depth * 0.42);
  back.rotation.x = backAngle;
  g.add(back);

  const backMain = rbox(0.47 * ws, backH, 0.155, 0.062, materials.leather, 5);
  backMain.position.set(0, 0.04 + backH / 2, 0);
  back.add(backMain);

  const backInsert = rbox(0.25 * ws, backH * 0.7, 0.032, 0.015, materials.leatherInsert, 4);
  backInsert.position.set(0, 0.04 + backH * 0.48, 0.074);
  back.add(backInsert);

  for (const sx of [-1, 1]) {
    const bolster = rbox(0.074, backH * 0.84, 0.195, 0.037, materials.leather, 4);
    bolster.position.set(sx * 0.218 * ws, 0.04 + backH * 0.43, 0.026);
    back.add(bolster);
    if (piping) {
      const seam = pipeLine([
        [sx * 0.136 * ws, 0.06 + backH * 0.13, 0.092],
        [sx * 0.138 * ws, 0.06 + backH * 0.45, 0.094],
        [sx * 0.136 * ws, 0.06 + backH * 0.8, 0.09],
      ], 0.0045, materials.piping);
      back.add(seam);
    }
  }
  if (piping) {
    for (const f of [0.22, 0.34, 0.46]) {
      const stitch = rbox(0.235 * ws, 0.006, 0.008, 0.003, materials.piping, 1);
      stitch.position.set(0, 0.04 + backH * f, 0.093);
      back.add(stitch);
    }
  }

  // Top shoulder roll.
  const shoulder = rbox(0.41 * ws, 0.075, 0.17, 0.05, materials.leather, 4);
  shoulder.position.set(0, 0.035 + backH - 0.015, -0.002);
  back.add(shoulder);

  // Back shell.
  const shell = rbox(0.42 * ws, backH * 0.82, 0.035, 0.018, materials.plasticDark, 3);
  shell.position.set(0, 0.05 + backH * 0.46, -0.083);
  back.add(shell);

  if (headrest) {
    for (const sx of [-1, 1]) {
      const post = mesh(new THREE.CylinderGeometry(0.011, 0.011, 0.15, 10), materials.chromeDark, {
        pos: [sx * 0.085 * ws, 0.035 + backH + 0.06, -0.015],
        cast: false,
      });
      back.add(post);
    }
    const hr = rbox(0.275 * ws, 0.205, 0.11, 0.046, materials.leather, 5);
    hr.position.set(0, 0.035 + backH + 0.185, -0.005);
    hr.rotation.x = 0.08;
    back.add(hr);
    const hrInsert = rbox(0.15 * ws, 0.13, 0.024, 0.012, materials.leatherInsert, 4);
    hrInsert.position.set(0, 0.035 + backH + 0.18, 0.052);
    hrInsert.rotation.x = 0.08;
    back.add(hrInsert);
  }

  parent.add(g);
  return g;
}

function addVent(parent, materials, x, y, z, w, h, ry = 0) {
  const g = new THREE.Group();
  g.position.set(x, y, z);
  g.rotation.y = ry;
  const frame = rbox(w + 0.022, h + 0.022, 0.028, 0.014, materials.brushed, 3);
  g.add(frame);
  const hole = rbox(w, h, 0.026, 0.008, materials.matteBlack, 2);
  hole.position.z = -0.004;
  g.add(hole);
  const slatCount = 4;
  for (let i = 0; i < slatCount; i++) {
    const slat = rbox(w - 0.012, 0.006, 0.016, 0.003, materials.chromeDark, 1);
    slat.position.set(0, lerp(-h / 2 + 0.011, h / 2 - 0.011, i / (slatCount - 1)), -0.019);
    slat.rotation.x = 0.25;
    g.add(slat);
  }
  parent.add(g);
  return g;
}

function buildDashboard(parent, materials) {
  const dash = new THREE.Group();
  dash.name = 'dashboard';

  // Main sculpted pad and lower fascia.
  const upper = rbox(1.56, 0.13, 0.33, 0.045, materials.dash, 6);
  upper.position.set(0, 0.972, 1.085);
  dash.add(upper);

  const fascia = rbox(1.545, 0.12, 0.29, 0.04, materials.dash, 4);
  fascia.position.set(0, 0.852, 1.09);
  dash.add(fascia);

  // Passenger-side sculpted knee pad.
  const knee = rbox(0.62, 0.045, 0.15, 0.02, materials.leather, 3);
  knee.position.set(-0.42, 0.80, 0.955);
  dash.add(knee);

  // Brushed trim blade + ambient light ribbon.
  const trimBlade = rbox(1.34, 0.024, 0.026, 0.009, materials.brushed, 2);
  trimBlade.position.set(0, 0.834, 0.932);
  dash.add(trimBlade);
  const ambientLine = rbox(1.28, 0.011, 0.011, 0.005, materials.ambient, 2);
  ambientLine.position.set(0, 0.813, 0.936);
  ambientLine.castShadow = false;
  dash.add(ambientLine);

  // Subtle stitching seam across passenger side.
  const seam = rbox(0.55, 0.004, 0.008, 0.002, materials.piping, 1);
  seam.position.set(-0.40, 0.955, 0.917);
  dash.add(seam);

  // Glovebox shut line + handle.
  const gloveLine = rbox(0.47, 0.006, 0.01, 0.003, materials.glossBlack, 1);
  gloveLine.position.set(-0.40, 0.785, 0.943);
  dash.add(gloveLine);
  const gloveHandle = rbox(0.11, 0.018, 0.02, 0.008, materials.brushed, 2);
  gloveHandle.position.set(-0.40, 0.762, 0.942);
  dash.add(gloveHandle);

  // Floating infotainment display.
  const info = new THREE.Group();
  info.position.set(0, 1.012, 0.938);
  info.rotation.x = 0.16;
  const infoHousing = rbox(0.41, 0.235, 0.03, 0.026, materials.glossBlack, 5);
  info.add(infoHousing);
  const infoBezel = rbox(0.385, 0.207, 0.014, 0.02, materials.matteBlack, 4);
  infoBezel.position.z = -0.011;
  info.add(infoBezel);
  const infoScreen = mesh(new THREE.PlaneGeometry(0.372, 0.186), materials.screenInfo, {
    pos: [0, 0, -0.021],
    rot: [0, Math.PI, 0],
    cast: false,
    receive: false,
  });
  info.add(infoScreen);
  const infoTrim = rbox(0.36, 0.012, 0.012, 0.005, materials.brushed, 2);
  infoTrim.position.set(0, -0.126, -0.014);
  info.add(infoTrim);
  dash.add(info);

  // Digital instrument cluster behind the wheel.
  const cluster = new THREE.Group();
  cluster.position.set(0.42, 1.03, 0.985);
  cluster.rotation.x = 0.18;
  const clusterHood = rbox(0.335, 0.15, 0.12, 0.038, materials.dash, 4);
  clusterHood.position.set(0, 0.014, 0.04);
  cluster.add(clusterHood);
  const clusterHousing = rbox(0.305, 0.132, 0.024, 0.02, materials.glossBlack, 4);
  clusterHousing.position.z = -0.03;
  cluster.add(clusterHousing);
  const clusterScreen = mesh(new THREE.PlaneGeometry(0.285, 0.107), materials.screenCluster, {
    pos: [0, 0, -0.044],
    rot: [0, Math.PI, 0],
    cast: false,
    receive: false,
  });
  cluster.add(clusterScreen);
  dash.add(cluster);

  // Vents.
  addVent(dash, materials, 0, 0.878, 0.936, 0.34, 0.038);
  addVent(dash, materials, 0.69, 0.95, 0.925, 0.125, 0.052, 0.22);
  addVent(dash, materials, -0.69, 0.95, 0.925, 0.125, 0.052, -0.22);

  // Climate control strip under the centre vent.
  const climatePlate = rbox(0.52, 0.046, 0.026, 0.014, materials.glossBlack, 3);
  climatePlate.position.set(0, 0.776, 0.938);
  dash.add(climatePlate);
  for (const kx of [-0.18, -0.06, 0.06, 0.18]) {
    const knob = mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.016, 20), materials.chrome, {
      pos: [kx, 0.776, 0.922],
      rot: [Math.PI / 2, 0, 0],
      cast: false,
    });
    dash.add(knob);
  }
  // Hazard/start button.
  const startRing = mesh(new THREE.TorusGeometry(0.018, 0.0045, 8, 28), materials.chrome, {
    pos: [0.605, 0.862, 0.934],
    cast: false,
  });
  dash.add(startRing);
  const startBtn = mesh(new THREE.CircleGeometry(0.015, 24), materials.lightLens, {
    pos: [0.605, 0.862, 0.932],
    rot: [0, Math.PI, 0],
    cast: false,
  });
  dash.add(startBtn);

  // Driver-side switch bank / headlight rotary dial.
  const switchBank = rbox(0.19, 0.04, 0.02, 0.01, materials.glossBlack, 2);
  switchBank.position.set(0.42, 0.776, 0.94);
  dash.add(switchBank);

  // Footwell glow and pedals.
  const footGlowL = rbox(0.30, 0.009, 0.018, 0.004, materials.ambientWarm, 2);
  footGlowL.position.set(0.40, 0.54, 1.06);
  dash.add(footGlowL);
  const footGlowR = footGlowL.clone();
  footGlowR.position.x = -0.40;
  dash.add(footGlowR);

  for (let i = 0; i < 3; i++) {
    const pedal = rbox(i === 2 ? 0.045 : 0.06, 0.095, 0.014, 0.012, materials.satin, 2);
    pedal.position.set(0.42 + [-0.085, 0, 0.095][i] * (i === 2 ? 0.35 : 1), 0.45 + (i === 2 ? 0.02 : 0), 1.11);
    pedal.rotation.x = -0.38;
    dash.add(pedal);
    const pad = rbox(i === 2 ? 0.036 : 0.048, 0.055, 0.01, 0.006, materials.rubber, 2);
    pad.position.copy(pedal.position);
    pad.position.z -= 0.006;
    pad.rotation.x = -0.38;
    dash.add(pad);
  }

  parent.add(dash);
}

function buildSteeringWheel(parent, materials) {
  const wheel = new THREE.Group();
  wheel.name = 'steering-wheel';
  wheel.position.set(0.42, 0.982, 0.835);
  wheel.rotation.x = Math.PI + 0.3;

  // Rim (local -Y is world up).
  const rim = mesh(new THREE.TorusGeometry(0.173, 0.0185, 18, 80), materials.leather, { cast: false });
  wheel.add(rim);
  for (const sx of [-1, 1]) {
    const grip = rbox(0.038, 0.112, 0.034, 0.017, materials.leather, 4);
    grip.position.set(sx * 0.171, 0.0, 0);
    wheel.add(grip);
  }
  // Subtle centre stripe on the rim crown.
  const topMark = rbox(0.018, 0.01, 0.018, 0.005, materials.piping, 2);
  topMark.position.set(0, -0.191, 0);
  wheel.add(topMark);

  // Hub.
  const hub = rbox(0.1, 0.082, 0.042, 0.032, materials.plasticDark, 5);
  hub.position.set(0, 0, 0.01);
  wheel.add(hub);
  const hubRing = mesh(new THREE.TorusGeometry(0.036, 0.0045, 8, 36), materials.windowChrome, { pos: [0, 0, 0.032], cast: false });
  wheel.add(hubRing);
  const emblem = addDiamond(0.021, 0.034, 0.0035, materials.windowChrome, 0.005);
  emblem.position.set(0, 0, 0.036);
  wheel.add(emblem);

  // Spokes: left, right and bottom (local +Y is down).
  for (const sx of [-1, 1]) {
    const spoke = rbox(0.112, 0.027, 0.026, 0.011, materials.brushed, 3);
    spoke.position.set(sx * 0.099, 0.006, 0.004);
    spoke.rotation.z = -sx * 0.09;
    wheel.add(spoke);
    const inlay = rbox(0.07, 0.011, 0.013, 0.004, materials.glossBlack, 2);
    inlay.position.set(sx * 0.102, 0.006, 0.019);
    inlay.rotation.z = -sx * 0.09;
    wheel.add(inlay);
  }
  const bottomSpoke = rbox(0.031, 0.112, 0.026, 0.012, materials.brushed, 3);
  bottomSpoke.position.set(0, 0.102, 0.004);
  wheel.add(bottomSpoke);
  const bottomInlay = rbox(0.014, 0.068, 0.013, 0.005, materials.glossBlack, 2);
  bottomInlay.position.set(0, 0.107, 0.019);
  wheel.add(bottomInlay);

  // Column, stalks, paddles.
  const column = mesh(new THREE.CylinderGeometry(0.036, 0.045, 0.25, 24), materials.plasticDark, {
    pos: [0, 0, -0.13],
    rot: [Math.PI / 2, 0, 0],
    cast: false,
  });
  wheel.add(column);
  for (const sx of [-1, 1]) {
    const stalk = rbox(0.026, 0.03, 0.11, 0.012, materials.plasticDark, 3);
    stalk.position.set(sx * 0.108, 0.015, -0.055);
    stalk.rotation.x = 0.2;
    wheel.add(stalk);
    const paddle = rbox(0.028, 0.095, 0.012, 0.008, materials.brushed, 2);
    paddle.position.set(sx * 0.13, 0.012, -0.038);
    paddle.rotation.z = -sx * 0.08;
    wheel.add(paddle);
  }

  parent.add(wheel);
  return wheel;
}

function buildConsole(parent, materials) {
  const c = new THREE.Group();
  c.name = 'center-console';

  const body = rbox(0.29, 0.39, 0.74, 0.055, materials.plasticDark, 5);
  body.position.set(0, 0.505, 0.5);
  c.add(body);
  const bodySideL = rbox(0.055, 0.34, 0.62, 0.026, materials.leather, 4);
  bodySideL.position.set(0.145, 0.48, 0.43);
  c.add(bodySideL);
  const bodySideR = bodySideL.clone();
  bodySideR.position.x = -0.145;
  c.add(bodySideR);

  // Raised glossy bridge toward the dash.
  const bridge = rbox(0.27, 0.09, 0.34, 0.032, materials.dash, 4);
  bridge.position.set(0, 0.71, 0.72);
  bridge.rotation.x = -0.13;
  c.add(bridge);
  const bridgePlate = rbox(0.21, 0.022, 0.32, 0.012, materials.glossBlack, 3);
  bridgePlate.position.set(0, 0.762, 0.715);
  bridgePlate.rotation.x = -0.13;
  c.add(bridgePlate);
  const bridgeTrimL = rbox(0.012, 0.02, 0.33, 0.006, materials.brushed, 2);
  bridgeTrimL.position.set(0.112, 0.76, 0.715);
  bridgeTrimL.rotation.x = -0.13;
  c.add(bridgeTrimL);
  const bridgeTrimR = bridgeTrimL.clone();
  bridgeTrimR.position.x = -0.112;
  c.add(bridgeTrimR);

  // Gear selector.
  const gearBase = rbox(0.125, 0.022, 0.145, 0.011, materials.satin, 3);
  gearBase.position.set(0, 0.776, 0.67);
  gearBase.rotation.x = -0.1;
  c.add(gearBase);
  const gearKnob = rbox(0.048, 0.07, 0.086, 0.028, materials.glossBlack, 5);
  gearKnob.position.set(0, 0.823, 0.675);
  gearKnob.rotation.x = -0.1;
  c.add(gearKnob);
  const gearAccent = rbox(0.05, 0.01, 0.088, 0.005, materials.windowChrome, 2);
  gearAccent.position.set(0, 0.849, 0.67);
  gearAccent.rotation.x = -0.1;
  c.add(gearAccent);

  // Cupholders.
  for (const cx of [-0.058, 0.058]) {
    const ring = mesh(new THREE.TorusGeometry(0.036, 0.0055, 10, 38), materials.windowChrome, {
      pos: [cx, 0.762, 0.55],
      rot: [Math.PI / 2, 0, 0],
      cast: false,
    });
    c.add(ring);
    const slot = mesh(new THREE.CylinderGeometry(0.033, 0.031, 0.01, 28), materials.matteBlack, {
      pos: [cx, 0.746, 0.55],
      cast: false,
    });
    c.add(slot);
  }

  // Armrest.
  const armrest = rbox(0.272, 0.075, 0.34, 0.036, materials.leather, 5);
  armrest.position.set(0, 0.735, 0.265);
  c.add(armrest);
  const armInsert = rbox(0.18, 0.02, 0.27, 0.01, materials.leatherInsert, 4);
  armInsert.position.set(0, 0.773, 0.265);
  c.add(armInsert);
  for (const sx of [-1, 1]) {
    const seam = pipeLine([
      [sx * 0.092, 0.778, 0.15],
      [sx * 0.092, 0.782, 0.265],
      [sx * 0.092, 0.778, 0.38],
    ], 0.004, materials.piping);
    c.add(seam);
  }

  // Rear climate panel facing second-row passengers.
  const rearPanel = rbox(0.24, 0.16, 0.03, 0.02, materials.glossBlack, 3);
  rearPanel.position.set(0, 0.50, 0.185);
  c.add(rearPanel);
  for (let i = 0; i < 3; i++) {
    const slat = rbox(0.16, 0.007, 0.018, 0.003, materials.chromeDark, 1);
    slat.position.set(0, 0.53 - i * 0.018, 0.168);
    c.add(slat);
  }
  const rearGlow = rbox(0.16, 0.008, 0.012, 0.003, materials.ambient, 2);
  rearGlow.position.set(0, 0.45, 0.168);
  c.add(rearGlow);

  parent.add(c);
}

function buildRearView(parent, materials) {
  const g = new THREE.Group();
  g.position.set(0, 1.515, 0.735);
  g.rotation.x = 0.1;
  const housing = rbox(0.245, 0.07, 0.045, 0.022, materials.plasticDark, 4);
  g.add(housing);
  const glass = mesh(new THREE.PlaneGeometry(0.215, 0.05), materials.mirrorGlass, {
    pos: [0, 0, -0.024],
    rot: [0, Math.PI, 0],
    cast: false,
  });
  g.add(glass);
  const stem = rbox(0.036, 0.08, 0.036, 0.012, materials.plasticDark, 3);
  stem.position.set(0, 0.06, 0.02);
  stem.rotation.x = -0.25;
  g.add(stem);
  parent.add(g);
}

/** Inner door trim built in vehicle coordinates for the given door definition. */
export function buildDoorTrim(door, materials) {
  const g = new THREE.Group();
  g.name = `door-trim-${door.label}`;
  const s = door.s;
  const zHi = door.zFront - 0.035;
  const zLo = door.zRear + 0.035;
  const len = zHi - zLo;
  const innerOffset = 0.082;
  const zAt = (u) => lerp(zLo, zHi, u);
  const xInner = (z, y) => s * (sideX(z, y) - innerOffset);

  // Main inner panel skin.
  const panelGeo = gridGeometry(44, 18, (u, v, p) => {
    const z = zAt(u);
    const y0 = lowY(z) + 0.14;
    const y1 = beltY(z) - 0.055;
    const y = lerp(y0, y1, v);
    p.set(s * (sideX(z, y) - innerOffset), y, z);
  }, { outward: new THREE.Vector3(-s, 0, 0) });
  const panel = new THREE.Mesh(panelGeo, materials.doorTrim);
  panel.castShadow = false;
  panel.receiveShadow = true;
  g.add(panel);

  // Window sill cap joining the outer skin to the trim.
  const sillGeo = gridGeometry(44, 4, (u, v, p) => {
    const z = zAt(u);
    const xOuter = s * (sideX(z, beltY(z) - 0.022) + 0.004);
    const xIn = s * (sideX(z, beltY(z) - 0.04) - innerOffset);
    p.set(lerp(xIn, xOuter, v), beltY(z) - 0.022 + 0.012 * Math.sin(Math.PI * v), z);
  }, { outward: new THREE.Vector3(0, 1, 0) });
  const sill = new THREE.Mesh(sillGeo, materials.doorTrim);
  sill.castShadow = false;
  g.add(sill);

  // Front and rear door shell edges (give the door visible thickness when open).
  for (const [zEdge, dir] of [[door.zFront - 0.012, 1], [door.zRear + 0.012, -1]]) {
    const edgeGeo = gridGeometry(3, 18, (u, v, p) => {
      const y0 = lowY(zEdge) + 0.115;
      const y1 = beltY(zEdge) - 0.02;
      const y = lerp(y0, y1, v);
      const xo = s * (sideX(zEdge, y) + 0.006);
      const xi = s * (sideX(zEdge, y) - innerOffset);
      p.set(lerp(xi, xo, u), y, zEdge);
    }, { outward: new THREE.Vector3(0, 0, dir) });
    const edge = new THREE.Mesh(edgeGeo, materials.matteBlack);
    edge.castShadow = false;
    g.add(edge);
  }
  // Bottom edge between outer skin and inner trim.
  const bottomGeo = gridGeometry(40, 2, (u, v, p) => {
    const z = zAt(u);
    const yo = lowY(z) + 0.115;
    const yi = lowY(z) + 0.14;
    const y = lerp(yo, yi, v);
    const xo = s * (sideX(z, yo) + 0.006);
    const xi = s * (sideX(z, yi) - innerOffset);
    p.set(lerp(xo, xi, v), y, z);
  }, { outward: new THREE.Vector3(0, -1, 0) });
  const bottom = new THREE.Mesh(bottomGeo, materials.plasticDark);
  bottom.castShadow = false;
  g.add(bottom);

  // Upper trim band (leather) and brushed inlay strip.
  const upperGeo = gridGeometry(40, 5, (u, v, p) => {
    const z = zAt(u);
    const y = lerp(0.93, beltY(z) - 0.052, v);
    p.set(s * (sideX(z, y) - innerOffset - 0.008), y, z);
  }, { outward: new THREE.Vector3(-s, 0, 0) });
  const upperTrim = new THREE.Mesh(upperGeo, materials.doorTrim);
  upperTrim.castShadow = false;
  g.add(upperTrim);

  const inlayGeo = gridGeometry(40, 2, (u, v, p) => {
    const z = zAt(u);
    const y = lerp(0.892, 0.915, v);
    p.set(s * (sideX(z, y) - innerOffset - 0.014), y, z);
  }, { outward: new THREE.Vector3(-s, 0, 0) });
  const inlay = new THREE.Mesh(inlayGeo, materials.brushed);
  inlay.castShadow = false;
  g.add(inlay);

  // Ambient light ribbon.
  const glowGeo = gridGeometry(40, 1, (u, v, p) => {
    const z = zAt(u);
    const y = 0.876 + v * 0.007;
    p.set(s * (sideX(z, y) - innerOffset - 0.019), y, z);
  }, { outward: new THREE.Vector3(-s, 0, 0) });
  const glow = new THREE.Mesh(glowGeo, materials.ambient);
  glow.castShadow = false;
  g.add(glow);

  // Armrest built from three overlapping padded segments following the door curvature.
  const armZ0 = zLo + len * 0.28;
  const armZ1 = zLo + len * 0.8;
  const segs = 3;
  const segLen = (armZ1 - armZ0) / segs;
  for (let i = 0; i < segs; i++) {
    const zc = armZ0 + segLen * (i + 0.5);
    const arm = rbox(0.09, 0.062, segLen + 0.035, 0.03, materials.leather, 4);
    arm.position.set(s * (sideX(zc, 0.795) - innerOffset - 0.05), 0.795, zc);
    arm.castShadow = false;
    g.add(arm);
  }

  // Door pull grab handle in brushed metal near the leading edge.
  const grabZ0 = door.zFront - 0.34;
  const grabZ1 = door.zFront - 0.14;
  const grabPts = [];
  for (let i = 0; i <= 4; i++) {
    const z = lerp(grabZ0, grabZ1, i / 4);
    grabPts.push(new THREE.Vector3(s * (sideX(z, 0.842) - innerOffset - 0.048), 0.842, z));
  }
  const grab = tube(grabPts, 0.0105, materials.brushed, { segments: 24, radialSegments: 8 });
  grab.castShadow = false;
  g.add(grab);
  for (const z of [grabZ0, grabZ1]) {
    const post = rbox(0.05, 0.022, 0.024, 0.009, materials.brushed, 2);
    post.position.set(s * (sideX(z, 0.842) - innerOffset - 0.024), 0.842, z);
    post.castShadow = false;
    g.add(post);
    const recess = mesh(new THREE.CircleGeometry(0.023, 20), materials.glossBlack, {
      pos: [s * (sideX(z, 0.842) - innerOffset - 0.008), 0.842, z],
      rot: [0, -s * Math.PI / 2, 0],
      cast: false,
    });
    g.add(recess);
  }

  // Door release lever.
  const leverZ = door.zFront - 0.21;
  const lever = rbox(0.028, 0.022, 0.105, 0.01, materials.chrome, 3);
  lever.position.set(s * (sideX(leverZ, 0.86) - innerOffset - 0.055), 0.86, leverZ);
  lever.castShadow = false;
  g.add(lever);
  const leverBase = rbox(0.016, 0.062, 0.125, 0.012, materials.glossBlack, 3);
  leverBase.position.set(s * (sideX(leverZ, 0.86) - innerOffset - 0.026), 0.86, leverZ);
  leverBase.castShadow = false;
  g.add(leverBase);

  // Window switch pod on the armrest.
  const podZ = armZ1 - 0.09;
  const pod = rbox(0.026, 0.014, 0.14, 0.006, materials.glossBlack, 2);
  pod.position.set(s * (sideX(podZ, 0.827) - innerOffset - 0.048), 0.827, podZ);
  pod.castShadow = false;
  g.add(pod);
  for (const d of [-0.035, 0.035]) {
    const sw = rbox(0.03, 0.008, 0.03, 0.004, materials.chrome, 1);
    sw.position.set(s * (sideX(podZ + d, 0.835) - innerOffset - 0.048), 0.835, podZ + d);
    sw.castShadow = false;
    g.add(sw);
  }

  // Speaker with machined ring and concentric grille ribs.
  const spkZ = door.zFront - 0.18;
  const spkY = 0.49;
  const spkX = s * (sideX(spkZ, spkY) - innerOffset - 0.009);
  const spk = mesh(new THREE.CircleGeometry(0.088, 40), materials.matteBlack, {
    pos: [spkX, spkY, spkZ],
    rot: [0, -s * Math.PI / 2, 0],
    cast: false,
  });
  g.add(spk);
  for (const [rad, tubeR, mat] of [[0.09, 0.006, materials.brushed], [0.056, 0.004, materials.chromeDark], [0.024, 0.006, materials.brushed]]) {
    const ring = mesh(new THREE.TorusGeometry(rad, tubeR, 8, 40), mat, {
      pos: [spkX - s * 0.004, spkY, spkZ],
      rot: [0, Math.PI / 2, 0],
      cast: false,
    });
    g.add(ring);
  }

  // Map pocket below the armrest.
  const pocketZ0 = zLo + len * 0.22;
  const pocketZ1 = armZ0 - 0.02;
  const pz = (pocketZ0 + pocketZ1) / 2;
  const pocket = rbox(0.035, 0.16, Math.max(0.18, pocketZ1 - pocketZ0), 0.02, materials.dash, 3);
  pocket.position.set(s * (sideX(pz, 0.52) - innerOffset - 0.024), 0.52, pz);
  pocket.castShadow = false;
  g.add(pocket);
  const pocketLip = rbox(0.045, 0.026, Math.max(0.18, pocketZ1 - pocketZ0) + 0.01, 0.012, materials.brushed, 2);
  pocketLip.position.set(s * (sideX(pz, 0.605) - innerOffset - 0.03), 0.605, pz);
  pocketLip.castShadow = false;
  g.add(pocketLip);

  return g;
}

function buildRoofLiner(materials) {
  const liner = new THREE.Group();
  liner.name = 'roof-liner';
  const off = 0.06;
  const innerHalf = (z) => roofHalf(z) - 0.045;
  const linerY = (z, x) => roofY(z, x) - off;
  const xRoof = SUNROOF.xHalf;
  const zFront = 0.43;
  const zRear = -1.58;

  const outDown = new THREE.Vector3(0, -1, 0);
  // Left and right headliner cheeks around the panoramic opening.
  for (const s of SIDES) {
    const geo = gridGeometry(6, 44, (u, v, p) => {
      const z = lerp(zRear, zFront, v);
      const hw = innerHalf(z);
      const xIn = Math.min(xRoof, hw - 0.01);
      const x = s * lerp(xIn, hw, u);
      p.set(x, linerY(z, x), z);
    }, { outward: outDown });
    const m = new THREE.Mesh(geo, materials.headliner);
    m.receiveShadow = true;
    liner.add(m);
  }
  // Front and rear cross panels.
  {
    const geo = gridGeometry(30, 6, (u, v, p) => {
      const z = lerp(SUNROOF.zFront, zFront, v);
      const hw = Math.min(xRoof, innerHalf(z));
      const x = lerp(-hw, hw, u);
      p.set(x, linerY(z, x), z);
    }, { outward: outDown });
    liner.add(new THREE.Mesh(geo, materials.headliner));
  }
  {
    const geo = gridGeometry(30, 8, (u, v, p) => {
      const z = lerp(zRear, SUNROOF.zRear, v);
      const hw = Math.min(xRoof, innerHalf(z));
      const x = lerp(-hw, hw, u);
      p.set(x, linerY(z, x), z);
    }, { outward: outDown });
    liner.add(new THREE.Mesh(geo, materials.headliner));
  }

  // Panoramic roof centre cross-member (visible through the glass roof).
  const cross = rbox(2 * xRoof, 0.026, 0.06, 0.012, materials.plasticDark, 2);
  cross.position.set(0, roofArc(-0.5) - 0.07, -0.5);
  liner.add(cross);
  const crossRear = rbox(2 * xRoof, 0.022, 0.05, 0.01, materials.plasticDark, 2);
  crossRear.position.set(0, roofArc(-1.15) - 0.07, -1.155);
  liner.add(crossRear);

  // Overhead console and reading lights.
  const consoleBox = rbox(0.2, 0.032, 0.1, 0.016, materials.plasticDark, 3);
  consoleBox.position.set(0, roofArc(0.22) - 0.08, 0.22);
  liner.add(consoleBox);
  for (const sx of [-1, 1]) {
    const lens = rbox(0.048, 0.012, 0.034, 0.006, materials.lightLens, 2);
    lens.position.set(sx * 0.055, roofArc(0.22) - 0.1, 0.22);
    lens.castShadow = false;
    liner.add(lens);
  }

  // Sun visors.
  for (const sx of [-1, 1]) {
    const visor = rbox(0.33, 0.026, 0.145, 0.02, materials.headliner, 4);
    visor.position.set(sx * 0.385, roofArc(0.33) - 0.115, 0.35);
    visor.rotation.x = 0.16;
    visor.rotation.z = sx * 0.035;
    liner.add(visor);
    const hinge = rbox(0.024, 0.024, 0.13, 0.008, materials.plasticDark, 2);
    hinge.position.set(sx * 0.548, roofArc(0.33) - 0.105, 0.35);
    hinge.rotation.x = 0.16;
    liner.add(hinge);
  }

  // Door grab handles.
  for (const s of SIDES) {
    for (const [zc, len] of [[0.02, 0.34], [-0.55, 0.34]]) {
      const pts = [];
      for (let i = 0; i <= 4; i++) {
        const z = zc + lerp(-len / 2, len / 2, i / 4);
        const x = s * (roofHalf(z) - 0.09);
        pts.push(new THREE.Vector3(x, roofY(z, x) - 0.08, z));
      }
      const handle = tube(pts, 0.012, materials.headliner, { segments: 20, radialSegments: 7 });
      handle.castShadow = false;
      liner.add(handle);
    }
  }

  return liner;
}

export function buildInterior(materials) {
  const interior = new THREE.Group();
  interior.name = 'interior';

  // Floor pan and cabin carpet.
  const floorPan = rbox(1.6, 0.05, 3.35, 0.015, materials.carpet, 2);
  floorPan.position.set(0, 0.275, -0.42);
  interior.add(floorPan);

  const tunnel = rbox(0.24, 0.13, 0.72, 0.045, materials.carpet, 3);
  tunnel.position.set(0, 0.345, 0.63);
  interior.add(tunnel);

  // Inner sills and footwell bulkhead.
  for (const s of SIDES) {
    const sill = rbox(0.075, 0.22, 1.9, 0.025, materials.plasticDark, 3);
    sill.position.set(s * 0.785, 0.405, 0.0);
    interior.add(sill);
    const rearSide = rbox(0.075, 0.34, 0.55, 0.025, materials.carpet, 3);
    rearSide.position.set(s * 0.765, 0.43, -2.0);
    interior.add(rearSide);
  }
  const firewall = rbox(1.5, 0.52, 0.05, 0.02, materials.plasticDark, 2);
  firewall.position.set(0, 0.56, 1.17);
  interior.add(firewall);

  // Third-row platform and cargo floor.
  const thirdPlatform = rbox(1.46, 0.22, 0.68, 0.03, materials.carpet, 3);
  thirdPlatform.position.set(0, 0.42, -1.4);
  interior.add(thirdPlatform);
  const cargoFloor = rbox(1.48, 0.06, 0.5, 0.02, materials.carpet, 3);
  cargoFloor.position.set(0, 0.57, -2.0);
  interior.add(cargoFloor);
  const cargoSill = rbox(1.5, 0.33, 0.055, 0.02, materials.plasticDark, 3);
  cargoSill.position.set(0, 0.735, -2.275);
  interior.add(cargoSill);
  const cargoLip = rbox(1.44, 0.03, 0.09, 0.012, materials.brushed, 2);
  cargoLip.position.set(0, 0.905, -2.25);
  interior.add(cargoLip);
  for (const s of SIDES) {
    const cargoWall = rbox(0.065, 0.34, 0.48, 0.025, materials.carpet, 3);
    cargoWall.position.set(s * 0.76, 0.76, -1.97);
    interior.add(cargoWall);
  }

  // Seats: 2 + 3 + 2 = 7.
  addSeat(interior, materials, { x: 0.42, z: 0.42, ws: 1.0, cushionY: 0.635, depth: 0.52, backH: 0.64 });
  addSeat(interior, materials, { x: -0.42, z: 0.42, ws: 1.0, cushionY: 0.635, depth: 0.52, backH: 0.64 });

  addSeat(interior, materials, { x: 0.5, z: -0.48, ws: 0.92, cushionY: 0.635, depth: 0.5, backH: 0.61 });
  addSeat(interior, materials, { x: 0.0, z: -0.47, ws: 0.8, cushionY: 0.635, depth: 0.5, backH: 0.59, backAngle: -0.15 });
  addSeat(interior, materials, { x: -0.5, z: -0.48, ws: 0.92, cushionY: 0.635, depth: 0.5, backH: 0.61 });

  addSeat(interior, materials, { x: 0.355, z: -1.41, ws: 0.95, floorTop: 0.53, cushionY: 0.712, depth: 0.46, backH: 0.55 });
  addSeat(interior, materials, { x: -0.355, z: -1.41, ws: 0.95, floorTop: 0.53, cushionY: 0.712, depth: 0.46, backH: 0.55 });

  buildDashboard(interior, materials);
  buildSteeringWheel(interior, materials);
  buildConsole(interior, materials);
  buildRearView(interior, materials);

  // Seatbelt buckles / stalks between seats for cabin realism.
  for (const [x, z] of [[0.15, 0.36], [-0.15, 0.36], [0.24, -0.5], [-0.13, -0.5]]) {
    const stalk = rbox(0.028, 0.09, 0.045, 0.012, materials.plasticDark, 2);
    stalk.position.set(x, 0.68, z);
    stalk.rotation.x = -0.2;
    interior.add(stalk);
    const buckle = rbox(0.03, 0.022, 0.038, 0.006, materials.chrome, 1);
    buckle.position.set(x, 0.735, z - 0.012);
    interior.add(buckle);
  }

  const roofLiner = buildRoofLiner(materials);

  // Interior trim does not need to cast shadow-map shadows; saves draw cost.
  interior.traverse((o) => {
    if (o.isMesh) {
      o.castShadow = false;
      o.receiveShadow = true;
    }
  });

  return { interior, roofLiner, buildDoorTrim };
}
