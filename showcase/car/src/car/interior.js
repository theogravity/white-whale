import * as THREE from 'three';
import { roundedBox, surfaceFromShape, roundedPolygonShape, clamp } from '../utils.js';
import { sideX, roofYAt } from './dimensions.js';
import { createCrest } from './badge.js';

function rbox(parent, material, w, h, d, x, y, z, radius = 0.02, rot = null, segments = 3) {
  const mesh = roundedBox(w, h, d, material, radius, segments);
  mesh.position.set(x, y, z);
  if (rot) mesh.rotation.set(rot[0] || 0, rot[1] || 0, rot[2] || 0);
  parent.add(mesh);
  return mesh;
}

function addSeat(mats, opts) {
  const {
    x,
    z,
    width = 0.48,
    depth = 0.48,
    raise = 0,
    compact = false,
    centerArmrest = false,
    twoTone = true,
  } = opts;
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  const baseY = 0.6 + raise;
  const W = width;
  const D = depth;

  // Cushion.
  rbox(g, mats.leather, W, 0.15, D, 0, baseY, 0, 0.062, [0.015, 0, 0], 4);
  // Side bolsters.
  rbox(g, mats.leather, 0.085, 0.165, D * 0.86, W / 2 - 0.055, baseY + 0.035, 0, 0.038, [0.015, 0, -0.1], 4);
  rbox(g, mats.leather, 0.085, 0.165, D * 0.86, -W / 2 + 0.055, baseY + 0.035, 0, 0.038, [0.015, 0, 0.1], 4);
  // Perforated centre insert.
  if (twoTone) {
    rbox(g, mats.leatherInsert, W - 0.2, 0.028, D * 0.63, 0, baseY + 0.078, 0.035, 0.012, [0.015, 0, 0], 4);
    // Contrast piping across the cushion.
    for (const zz of [-D * 0.24, D * 0.31]) {
      rbox(g, mats.stitch, W - 0.23, 0.0035, 0.006, 0, baseY + 0.091, zz, 0.001, null, 1);
    }
  }
  // Seat rails.
  rbox(g, mats.gunmetal, 0.034, 0.034, D + 0.1, W * 0.27, baseY - 0.125, -0.02, 0.007, null, 2);
  rbox(g, mats.gunmetal, 0.034, 0.034, D + 0.1, -W * 0.27, baseY - 0.125, -0.02, 0.007, null, 2);

  // Backrest group, leaning rearwards.
  const back = new THREE.Group();
  back.position.set(0, baseY + 0.085, -D * 0.5 + 0.045);
  back.rotation.x = -0.17;
  g.add(back);
  const backH = compact ? 0.59 : 0.65;
  rbox(back, mats.leather, W * 0.95, backH, 0.15, 0, backH * 0.5, 0, 0.06, null, 4);
  // Sculpted side bolsters.
  rbox(back, mats.leather, 0.08, backH * 0.96, 0.21, W / 2 - 0.046, backH * 0.48, 0.025, 0.036, [0, 0, 0.045], 4);
  rbox(back, mats.leather, 0.08, backH * 0.96, 0.21, -W / 2 + 0.046, backH * 0.48, 0.025, 0.036, [0, 0, -0.045], 4);
  // Centre insert with stitching.
  if (twoTone) {
    const insertW = W - 0.205;
    rbox(back, mats.leatherInsert, insertW, backH * 0.7, 0.042, 0, backH * 0.5, 0.078, 0.02, null, 4);
    const topY = backH * 0.5 + (backH * 0.7) / 2 - 0.014;
    const botY = backH * 0.5 - (backH * 0.7) / 2 + 0.014;
    for (const yy of [topY, botY, backH * 0.5]) {
      rbox(back, mats.stitch, insertW - 0.025, 0.0035, 0.006, 0, yy, 0.102, 0.001, null, 1);
    }
    for (const xx of [-insertW / 2 + 0.016, insertW / 2 - 0.016]) {
      rbox(back, mats.stitch, 0.0035, backH * 0.66, 0.006, xx, backH * 0.5, 0.102, 0.001, null, 1);
    }
  }
  if (centerArmrest) {
    rbox(back, mats.leatherInsert, W * 0.56, backH * 0.68, 0.095, 0, backH * 0.46, 0.115, 0.035, null, 5);
    rbox(back, mats.stitch, W * 0.5, 0.004, 0.008, 0, backH * 0.78, 0.166, 0.001, null, 1);
  }

  // Headrest with soft rounded pillow shape.
  const hCenter = compact ? backH - 0.03 : backH + 0.09;
  const head = new THREE.Group();
  head.position.set(0, hCenter, 0.012);
  head.rotation.x = 0.07;
  back.add(head);
  rbox(head, mats.leather, 0.278, 0.215, 0.135, 0, 0, 0, 0.062, null, 4);
  if (twoTone) {
    rbox(head, mats.leatherInsert, 0.17, 0.13, 0.02, 0, -0.004, 0.061, 0.01, null, 3);
  }
  // Headrest posts.
  rbox(head, mats.gunmetal, 0.018, 0.11, 0.018, -0.07, -0.14, -0.01, 0.006, null, 2);
  rbox(head, mats.gunmetal, 0.018, 0.11, 0.018, 0.07, -0.14, -0.01, 0.006, null, 2);

  // Seat base shroud.
  rbox(g, mats.interiorPlastic, W * 0.82, 0.1, D * 0.82, 0, baseY - 0.11, -0.02, 0.025, null, 3);
  return g;
}

function buildSteeringWheel(mats) {
  const g = new THREE.Group();

  // Rim with a subtly flattened bottom.
  const rimGeo = new THREE.TorusGeometry(0.176, 0.0195, 18, 80);
  const pos = rimGeo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i);
    if (y < -0.125) pos.setY(i, -0.125 + (y + 0.125) * 0.25);
  }
  rimGeo.computeVertexNormals();
  const rim = new THREE.Mesh(rimGeo, mats.leather);
  rim.castShadow = true;
  g.add(rim);

  // Perforated grip sections left and right.
  for (const s of [-1, 1]) {
    const gripGeo = new THREE.TorusGeometry(0.176, 0.0208, 14, 24, 0.7);
    gripGeo.rotateZ(s > 0 ? -0.35 : Math.PI - 0.35);
    const grip = new THREE.Mesh(gripGeo, mats.leatherInsert);
    g.add(grip);
  }

  // Hub and spokes.
  const hubGeo = new THREE.CylinderGeometry(0.063, 0.069, 0.052, 32);
  hubGeo.rotateX(Math.PI / 2);
  const hub = new THREE.Mesh(hubGeo, mats.leather);
  hub.position.z = 0.004;
  g.add(hub);

  for (const s of [-1, 1]) {
    const spoke = roundedBox(0.136, 0.032, 0.022, mats.aluminumTrim, 0.009, 3);
    spoke.position.set(s * 0.105, 0.004, 0.002);
    spoke.rotation.z = s * -0.11;
    g.add(spoke);
    // Satin accent line on each spoke.
    const accent = roundedBox(0.09, 0.008, 0.01, mats.chrome, 0.003, 2);
    accent.position.set(s * 0.115, 0.012, -0.012);
    accent.rotation.z = s * -0.11;
    g.add(accent);
  }
  const lowerSpoke = roundedBox(0.03, 0.125, 0.022, mats.aluminumTrim, 0.009, 3);
  lowerSpoke.position.set(0, -0.112, 0.008);
  g.add(lowerSpoke);

  // Badge faces the driver (-Z).
  const badge = createCrest(mats, 0.46);
  badge.rotation.y = Math.PI;
  badge.position.set(0, 0.005, -0.031);
  g.add(badge);

  // Column and stalks toward the dash (+Z).
  const column = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.042, 0.3, 24), mats.interiorPlastic);
  column.rotation.x = Math.PI / 2;
  column.position.set(0, 0, 0.18);
  g.add(column);
  const shroud = roundedBox(0.095, 0.075, 0.17, mats.interiorPlastic, 0.022, 3);
  shroud.position.set(0, 0.0, 0.135);
  g.add(shroud);

  for (const s of [-1, 1]) {
    const stalk = roundedBox(0.15, 0.015, 0.02, mats.interiorPlastic, 0.006, 2);
    stalk.position.set(s * 0.095, -0.02, 0.105);
    stalk.rotation.z = s * 0.25;
    stalk.rotation.y = s * -0.3;
    g.add(stalk);
    const tip = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, 0.036, 16), mats.gunmetal);
    tip.rotation.z = Math.PI / 2;
    tip.position.set(s * 0.155, -0.036, 0.07);
    g.add(tip);

    // Paddle shifter.
    const paddle = roundedBox(0.09, 0.018, 0.012, mats.aluminumTrim, 0.005, 2);
    paddle.position.set(s * 0.11, 0.055, 0.034);
    paddle.rotation.z = s * 0.12;
    g.add(paddle);
  }

  return g;
}

function buildDashVent(mats, x, y, z, width = 0.19) {
  const g = new THREE.Group();
  g.position.set(x, y, z);
  rbox(g, mats.interiorPlastic, width, 0.062, 0.055, 0, 0, 0, 0.02, null, 3);
  rbox(g, mats.pianoBlack, width - 0.022, 0.038, 0.018, 0, 0, -0.028, 0.008, null, 2);
  for (let i = -1; i <= 1; i++) {
    const louver = rbox(g, mats.aluminumTrim, width - 0.036, 0.005, 0.01, 0, i * 0.011, -0.036, 0.002, [0.35, 0, 0], 2);
    louver.castShadow = false;
  }
  // Small chrome thumbwheel in the middle.
  const wheel = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.012, 14), mats.chrome);
  wheel.rotation.z = Math.PI / 2;
  wheel.position.set(width * 0.32, 0, -0.035);
  g.add(wheel);
  return g;
}

function buildCabinShell(mats) {
  const g = new THREE.Group();

  // Floor pan, firewall and tunnel carpet.
  rbox(g, mats.carpet, 1.56, 0.045, 3.15, 0, 0.425, -0.58, 0.015, null, 2);
  rbox(g, mats.carpet, 1.0, 0.12, 0.42, 0, 0.54, 0.35, 0.03, null, 2);
  rbox(g, mats.interiorPlastic, 1.58, 0.62, 0.06, 0, 0.72, 1.015, 0.02, null, 2);
  // Footwell side walls.
  for (const s of [-1, 1]) {
    rbox(g, mats.interiorSoft, 0.05, 0.58, 0.9, s * 0.755, 0.69, 0.42, 0.015, null, 2);
  }

  // Rear cargo floor and side walls.
  rbox(g, mats.carpet, 1.4, 0.045, 1.44, 0, 0.5, -1.53, 0.02, null, 2);
  rbox(g, mats.interiorSoft, 1.36, 0.06, 0.05, 0, 0.52, -2.23, 0.02, null, 2);
  const trunkLampMat = new THREE.MeshStandardMaterial({
    color: 0xfff1dd,
    emissive: 0xffd8a6,
    emissiveIntensity: 1.5,
    roughness: 0.3,
  });
  // Cargo wheel-arch humps.
  for (const s of [-1, 1]) {
    const hump = roundedBox(0.24, 0.23, 0.82, mats.carpet, 0.075, 3);
    hump.position.set(s * 0.69, 0.6, -1.42);
    g.add(hump);
    // Molded quarter cargo trim panel, continuous from tailgate to rear doors.
    const trimShape = roundedPolygonShape(
      [
        [-2.27, 0.5],
        [-0.81, 0.5],
        [-0.81, 1.075],
        [-2.27, 1.075],
      ],
      0.035
    );
    const trim = new THREE.Mesh(
      surfaceFromShape(trimShape, (a, b) => new THREE.Vector3(s * (sideX(clamp(a, -2.33, -0.79), Math.min(b, 1.038)) - 0.06), b, a), {
        curveSegments: 5,
        subdivisions: 2,
      }),
      mats.interiorSoft
    );
    g.add(trim);
    // Horizontal ribs on the cargo side panel.
    for (let k = 0; k < 4; k++) {
      const yy = 0.62 + k * 0.06;
      rbox(
        g,
        mats.interiorPlastic,
        0.036,
        0.013,
        0.86,
        s * (sideX(-1.62, yy) - 0.082),
        yy,
        -1.6,
        0.005,
        null,
        2
      );
    }
    // Trunk courtesy light tucked against the trim wall.
    const lamp = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.07, 0.025), trunkLampMat);
    lamp.position.set(s * (sideX(-2.04, 0.95) - 0.072), 0.94, -2.02);
    g.add(lamp);
  }
  // Cargo tie-down rings.
  for (const s of [-1, 1]) {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.026, 0.006, 8, 20), mats.gunmetal);
    ring.rotation.y = Math.PI / 2;
    ring.position.set(s * 0.64, 0.55, -2.06);
    g.add(ring);
  }
  // Rear sill trim.
  rbox(g, mats.aluminumTrim, 1.14, 0.024, 0.09, 0, 0.545, -2.17, 0.01, [0.12, 0, 0], 2);

  return g;
}

function buildHeadliner(mats) {
  const g = new THREE.Group();
  const under = (x, z) => roofYAt(x, z) - 0.072;

  // Roof lining strips around the panoramic roof opening.
  const strip = (x0, x1, z0, z1, nu = 8, nv = 20) => {
    const geo = new THREE.BufferGeometry();
    const cols = nu + 1;
    const rows = nv + 1;
    const pos = new Float32Array(cols * rows * 3);
    let p = 0;
    for (let j = 0; j < rows; j++) {
      const z = z0 + (z1 - z0) * (j / nv);
      for (let i = 0; i < cols; i++) {
        const x = x0 + (x1 - x0) * (i / nu);
        pos[p++] = x;
        pos[p++] = under(x, z);
        pos[p++] = z;
      }
    }
    const idx = [];
    for (let j = 0; j < nv; j++) {
      for (let i = 0; i < nu; i++) {
        const a = j * cols + i;
        const b = a + 1;
        const c = a + cols;
        const d = c + 1;
        idx.push(a, b, c, b, d, c);
      }
    }
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, mats.headliner);
    g.add(m);
    return m;
  };

  const zFront = 0.248;
  const zRear = -1.665;
  strip(-0.742, -0.548, zRear, zFront, 4, 24);
  strip(0.548, 0.742, zRear, zFront, 4, 24);
  strip(-0.548, 0.548, 0.07, zFront, 10, 5);
  strip(-0.548, 0.548, zRear, -1.0, 10, 14);

  // Panoramic roof opening trim frame.
  const frameMat = mats.rubberTrim;
  const frameY = under(0, -0.45) + 0.006;
  const barFront = rbox(g, frameMat, 1.1, 0.018, 0.035, 0, frameY, 0.075, 0.008, null, 2);
  const barRear = rbox(g, frameMat, 1.1, 0.018, 0.035, 0, frameY, -1.01, 0.008, null, 2);
  barFront.castShadow = barRear.castShadow = false;
  for (const s of [-1, 1]) {
    rbox(g, frameMat, 0.035, 0.018, 1.06, s * 0.535, frameY, -0.46, 0.008, null, 2);
  }

  // Rolled sunshade cassette at the front of the roof opening.
  const shade = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.036, 1.0, 20), mats.headliner);
  shade.rotation.z = Math.PI / 2;
  shade.position.set(0, under(0, 0.1) + 0.018, 0.105);
  g.add(shade);

  // Sun visors hinged at the windscreen header.
  for (const s of [-1, 1]) {
    const visor = roundedBox(0.36, 0.022, 0.17, mats.headliner, 0.03, 4);
    visor.position.set(s * 0.335, 1.552, 0.33);
    visor.rotation.x = 0.32;
    visor.rotation.z = s * -0.025;
    g.add(visor);
    rbox(g, mats.interiorPlastic, 0.04, 0.035, 0.03, s * 0.17, 1.56, 0.255, 0.008, null, 2);
  }

  // Overhead console and reading lights.
  const consoleY = under(0, 0.16) + 0.012;
  rbox(g, mats.interiorPlastic, 0.21, 0.04, 0.12, 0, consoleY, 0.155, 0.02, null, 3);
  for (const s of [-1, 1]) {
    const lamp = new THREE.Mesh(
      new THREE.CircleGeometry(0.018, 20),
      new THREE.MeshStandardMaterial({
        color: 0xfff5e6,
        emissive: 0xffe4bb,
        emissiveIntensity: 1.1,
        roughness: 0.3,
      })
    );
    lamp.rotation.x = Math.PI / 2;
    lamp.position.set(s * 0.055, consoleY - 0.021, 0.16);
    g.add(lamp);
  }
  return g;
}

export function buildInterior(materials) {
  const mats = materials;
  const interior = new THREE.Group();
  interior.name = 'interior';

  interior.add(buildCabinShell(mats));
  interior.add(buildHeadliner(mats));

  // -----------------------------------------------------------------------
  // Dashboard
  // -----------------------------------------------------------------------
  const dash = new THREE.Group();
  interior.add(dash);

  // Main upper dash roll.
  rbox(dash, mats.interiorSoft, 1.53, 0.16, 0.41, 0, 0.952, 0.845, 0.068, [0.025, 0, 0], 7);
  // Lower dash panel.
  rbox(dash, mats.interiorPlastic, 1.48, 0.16, 0.30, 0, 0.845, 0.91, 0.05, null, 5);
  // Leather brow along the rear edge of the dash.
  rbox(dash, mats.leather, 1.34, 0.036, 0.075, 0, 1.012, 0.648, 0.018, null, 4);
  // Satin trim band across the dash face.
  rbox(dash, mats.aluminumTrim, 1.12, 0.018, 0.028, 0, 0.885, 0.663, 0.007, null, 2);
  // Passenger-side soft pad knee bolster.
  rbox(dash, mats.leather, 0.68, 0.085, 0.12, -0.37, 0.78, 0.72, 0.035, null, 4);

  // Ambient strips beneath the brow.
  for (const s of [-1, 1]) {
    const strip = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.007, 0.008), mats.ambient);
    strip.position.set(s * 0.46, 0.966, 0.628);
    strip.rotation.x = -0.18;
    dash.add(strip);
  }
  const centreStrip = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.007, 0.008), mats.ambient);
  centreStrip.position.set(0, 1.008, 0.607);
  dash.add(centreStrip);

  // Vents.
  dash.add(buildDashVent(mats, -0.56, 0.985, 0.652));
  dash.add(buildDashVent(mats, 0.56, 0.985, 0.652));

  // Driver binnacle hood.
  rbox(dash, mats.interiorSoft, 0.47, 0.055, 0.27, 0.36, 1.038, 0.765, 0.027, [-0.08, 0, 0], 5);
  // Instrument cluster.
  const cluster = new THREE.Group();
  cluster.position.set(0.36, 0.975, 0.688);
  cluster.rotation.x = 0.16;
  dash.add(cluster);
  rbox(cluster, mats.pianoBlack, 0.43, 0.195, 0.026, 0, 0, 0, 0.014, null, 3);
  const clusterFace = new THREE.Mesh(new THREE.PlaneGeometry(0.39, 0.168), mats.cluster);
  clusterFace.rotation.y = Math.PI;
  clusterFace.position.z = -0.0145;
  cluster.add(clusterFace);

  // Floating centre touchscreen.
  const screenGroup = new THREE.Group();
  screenGroup.position.set(0, 0.942, 0.618);
  screenGroup.rotation.x = 0.1;
  dash.add(screenGroup);
  rbox(screenGroup, mats.pianoBlack, 0.36, 0.212, 0.024, 0, 0, 0, 0.02, null, 4);
  const screenFace = new THREE.Mesh(new THREE.PlaneGeometry(0.318, 0.179), mats.screen);
  screenFace.rotation.y = Math.PI;
  screenFace.position.z = -0.0135;
  screenGroup.add(screenFace);
  // Glossy chin and stand.
  rbox(screenGroup, mats.aluminumTrim, 0.33, 0.008, 0.012, 0, -0.108, -0.004, 0.003, null, 2);
  rbox(dash, mats.interiorPlastic, 0.11, 0.11, 0.05, 0, 0.865, 0.655, 0.02, [0.2, 0, 0], 3);

  // -----------------------------------------------------------------------
  // Centre console
  // -----------------------------------------------------------------------
  const consoleG = new THREE.Group();
  interior.add(consoleG);
  rbox(consoleG, mats.interiorPlastic, 0.255, 0.27, 0.84, 0, 0.57, 0.255, 0.055, null, 6);
  rbox(consoleG, mats.interiorSoft, 0.27, 0.12, 0.82, 0, 0.49, 0.25, 0.035, null, 4);
  // Piano-black top deck.
  rbox(consoleG, mats.pianoBlack, 0.205, 0.02, 0.6, 0, 0.716, 0.3, 0.009, null, 3);
  // Brushed rails.
  for (const s of [-1, 1]) {
    rbox(consoleG, mats.aluminumTrim, 0.014, 0.012, 0.58, s * 0.108, 0.724, 0.31, 0.004, null, 2);
    // Ambient strip along the lower side of the tunnel.
    const strip = new THREE.Mesh(new THREE.BoxGeometry(0.006, 0.007, 0.64), mats.ambient);
    strip.position.set(s * 0.13, 0.6, 0.25);
    consoleG.add(strip);
  }
  // Padded armrest.
  rbox(consoleG, mats.leather, 0.24, 0.058, 0.37, 0, 0.745, -0.035, 0.026, null, 5);
  rbox(consoleG, mats.stitch, 0.2, 0.004, 0.007, 0, 0.775, 0.09, 0.001, null, 1);
  // Rotary drive selector.
  const selBase = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.052, 0.018, 36), mats.leatherInsert);
  selBase.position.set(0, 0.734, 0.44);
  consoleG.add(selBase);
  const selKnob = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.039, 0.026, 36), mats.aluminumTrim);
  selKnob.position.set(0, 0.754, 0.44);
  consoleG.add(selKnob);
  const selTop = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.026, 0.005, 32), mats.pianoBlack);
  selTop.position.set(0, 0.769, 0.44);
  consoleG.add(selTop);
  const selRing = new THREE.Mesh(new THREE.TorusGeometry(0.045, 0.0035, 8, 40), mats.ambient);
  selRing.rotation.x = Math.PI / 2;
  selRing.position.set(0, 0.746, 0.44);
  consoleG.add(selRing);

  // Cupholders.
  for (const s of [-1, 1]) {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.038, 0.006, 10, 32), mats.aluminumTrim);
    ring.rotation.x = Math.PI / 2;
    ring.position.set(s * 0.05, 0.729, 0.24);
    consoleG.add(ring);
    const well = new THREE.Mesh(new THREE.CylinderGeometry(0.033, 0.03, 0.025, 28), mats.rubberTrim);
    well.position.set(s * 0.05, 0.714, 0.24);
    consoleG.add(well);
  }

  // Tactile buttons ahead of the selector.
  for (let i = -1; i <= 1; i++) {
    rbox(consoleG, mats.gunmetal, 0.035, 0.009, 0.028, i * 0.048, 0.731, 0.55, 0.004, null, 2);
  }
  // Rear passenger climate panel and vents.
  rbox(consoleG, mats.pianoBlack, 0.17, 0.075, 0.018, 0, 0.55, -0.165, 0.02, null, 2);
  for (const s of [-1, 1]) {
    rbox(consoleG, mats.rubberTrim, 0.052, 0.025, 0.012, s * 0.04, 0.555, -0.176, 0.006, null, 2);
  }

  // -----------------------------------------------------------------------
  // Steering wheel
  // -----------------------------------------------------------------------
  const wheel = buildSteeringWheel(mats);
  wheel.position.set(0.36, 0.94, 0.535);
  wheel.rotation.x = 0.22;
  interior.add(wheel);

  // -----------------------------------------------------------------------
  // Seats: 2 + 3 + 2
  // -----------------------------------------------------------------------
  interior.add(addSeat(mats, { x: 0.36, z: 0.3, width: 0.5, depth: 0.5 }));
  interior.add(addSeat(mats, { x: -0.36, z: 0.3, width: 0.5, depth: 0.5 }));
  interior.add(addSeat(mats, { x: -0.495, z: -0.47, width: 0.445, depth: 0.46, raise: 0.015 }));
  interior.add(addSeat(mats, { x: 0, z: -0.47, width: 0.39, depth: 0.45, raise: 0.015, centerArmrest: true }));
  interior.add(addSeat(mats, { x: 0.495, z: -0.47, width: 0.445, depth: 0.46, raise: 0.015 }));
  interior.add(addSeat(mats, { x: -0.36, z: -1.35, width: 0.43, depth: 0.4, raise: 0.055, compact: true }));
  interior.add(addSeat(mats, { x: 0.36, z: -1.35, width: 0.43, depth: 0.4, raise: 0.055, compact: true }));

  // Second-row centre armrest folded into the seat back.
  // (Built into the centre seat above.)

  // Rear-view mirror.
  const mirrorG = new THREE.Group();
  mirrorG.position.set(0, 1.495, 0.365);
  interior.add(mirrorG);
  rbox(mirrorG, mats.interiorPlastic, 0.25, 0.07, 0.042, 0, 0, 0, 0.022, null, 4);
  const mGlass = new THREE.Mesh(new THREE.PlaneGeometry(0.225, 0.052), mats.mirrorGlass);
  mGlass.rotation.y = Math.PI;
  mGlass.position.z = -0.022;
  mirrorG.add(mGlass);
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.02, 0.08, 12), mats.interiorPlastic);
  stem.position.set(0, 0.055, 0.012);
  stem.rotation.x = 0.3;
  mirrorG.add(stem);

  // Subtle footwell ambient glow cards.
  for (const s of [-1, 0.35]) {
    const strip = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.006, 0.008), mats.ambient);
    strip.position.set(s, 0.82, 0.68);
    interior.add(strip);
  }

  interior.traverse((o) => {
    if (o.isMesh) {
      o.receiveShadow = true;
    }
  });
  return interior;
}
