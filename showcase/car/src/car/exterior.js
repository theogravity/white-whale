import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import {
  DIM,
  sideTopY,
  topCrown,
  sideX,
  archBottomY,
  roofCenterY,
  roofHalf,
  roofEdgeY,
  roofYAt,
  greenhouseX,
  greenhousePoint,
  windshieldPoint,
  hoodY,
  HOOD,
  ARCH_START,
} from './dimensions.js';
import {
  clamp,
  lerp,
  roundedBox,
  roundedRectShape,
  roundedPolygonShape,
  surfaceFromShape,
  tubeFromPoints,
  gridSurface,
  polygonShape,
  mergeStaticMeshes,
} from '../utils.js';
import { createWheelCorner } from './wheel.js';
import { createHeadlight, createSideLightWing, createTaillight } from './lights.js';
import { buildInterior } from './interior.js';
import { createCrest } from './badge.js';

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

function rbox(parent, mat, w, h, d, x, y, z, radius = 0.02, rot = null, seg = 4) {
  const m = roundedBox(w, h, d, mat, radius, seg);
  m.position.set(x, y, z);
  if (rot) m.rotation.set(rot[0] || 0, rot[1] || 0, rot[2] || 0);
  parent.add(m);
  return m;
}

function addEdges(mesh, cast = true, receive = true) {
  mesh.castShadow = cast;
  mesh.receiveShadow = receive;
  return mesh;
}

// ---------------------------------------------------------------------------
// Lofted fixed body shells with heightfield wheel arches
// ---------------------------------------------------------------------------

function makeHullStations(z0, z1, axleZ) {
  const set = new Set();
  const baseCount = 26;
  for (let i = 0; i <= baseCount; i++) set.add(Number(lerp(z0, z1, i / baseCount).toFixed(5)));
  const a0 = axleZ - DIM.archR;
  const a1 = axleZ + DIM.archR;
  const start = Math.max(z0, a0);
  const end = Math.min(z1, a1);
  if (end > start) {
    const n = 18;
    for (let i = 0; i <= n; i++) set.add(Number(lerp(start, end, i / n).toFixed(5)));
    // Just inside/outside breakpoints give the arch its crisp vertical jamb.
    if (a0 - 0.003 > z0) set.add(Number((a0 - 0.003).toFixed(5)));
    if (a0 - 0.0008 > z0) set.add(Number((a0 - 0.0008).toFixed(5)));
    if (a1 - 0.0008 < z1) set.add(Number((a1 - 0.0008).toFixed(5)));
    if (a1 + 0.003 < z1) set.add(Number((a1 + 0.003).toFixed(5)));
  }
  return [...set].sort((a, b) => a - b);
}

function hullRing(z, axleZ, openTop = false, innerHalf = 0.62) {
  const edgeY = sideTopY(z);
  const yb = archBottomY(z, axleZ);
  const crown = topCrown(z);
  const Wt = sideX(z, edgeY);
  const pts = [];
  const Ntop = 12;
  const Nside = 8;
  const Nbot = 6;

  if (!openTop) {
    for (let i = 0; i <= Ntop; i++) {
      const s = -1 + (2 * i) / Ntop;
      pts.push([s * Wt, edgeY + crown * Math.pow(Math.max(0, 1 - s * s), 1.5)]);
    }
    for (let i = 1; i <= Nside; i++) {
      const t = i / Nside;
      const y = lerp(edgeY, yb, t);
      pts.push([sideX(z, y), y]);
    }
    const Wb = sideX(z, yb);
    for (let i = 1; i < Nbot; i++) {
      const x = lerp(Wb, -Wb, i / Nbot);
      pts.push([x, yb]);
    }
    for (let i = 0; i <= Nside - 1; i++) {
      const t = 1 - i / Nside;
      const y = lerp(edgeY, yb, t);
      pts.push([-sideX(z, y), y]);
    }
    return pts;
  }

  // Open-top ring for the rear shell: only the shoulder strips and outer sides
  // exist, leaving the centre open so the cargo bay and cabin are genuine volumes.
  const Nstrip = 5;
  const inner = Math.min(innerHalf, Wt * 0.92);
  const sTop = (x) => x / Wt;
  const topY = (x) => {
    const s = sTop(x);
    return edgeY + crown * Math.pow(Math.max(0, 1 - s * s), 1.5);
  };
  // Right shoulder strip, from the inner edge outwards.
  for (let i = 0; i <= Nstrip; i++) {
    const x = lerp(inner, Wt, i / Nstrip);
    pts.push([x, topY(x)]);
  }
  // Right outer side, bottom, left outer side.
  for (let i = 1; i <= Nside; i++) {
    const t = i / Nside;
    const y = lerp(edgeY, yb, t);
    pts.push([sideX(z, y), y]);
  }
  const Wb = sideX(z, yb);
  for (let i = 1; i < Nbot; i++) {
    const x = lerp(Wb, -Wb, i / Nbot);
    pts.push([x, yb]);
  }
  for (let i = 0; i <= Nside - 1; i++) {
    const t = 1 - i / Nside;
    const y = lerp(edgeY, yb, t);
    pts.push([-sideX(z, y), y]);
  }
  // Left shoulder strip, from the outer edge inwards.
  for (let i = 1; i <= Nstrip; i++) {
    const x = lerp(-Wt, -inner, i / Nstrip);
    pts.push([x, topY(x)]);
  }
  return pts;
}

function buildHullSection(z0, z1, axleZ, materials, capFront = false, openTop = false, innerHalf = 0.62) {
  const stations = makeHullStations(z0, z1, axleZ);
  const rings = stations.map((z) => hullRing(z, axleZ, openTop, innerHalf));
  const M = rings[0].length;
  const positions = [];
  for (let i = 0; i < stations.length; i++) {
    for (let j = 0; j < M; j++) {
      positions.push(rings[i][j][0], rings[i][j][1], stations[i]);
    }
  }
  const indices = [];
  for (let i = 0; i < stations.length - 1; i++) {
    const jLimit = openTop ? M - 1 : M;
    for (let j = 0; j < jLimit; j++) {
      const jn = openTop ? j + 1 : (j + 1) % M;
      const a = i * M + j;
      const b = i * M + jn;
      const c = (i + 1) * M + j;
      const d = (i + 1) * M + jn;
      indices.push(a, c, b, b, c, d);
    }
  }
  if (capFront) {
    const lastIdx = (stations.length - 1) * M;
    const zEnd = stations[stations.length - 1];
    const ring = rings[rings.length - 1];
    let yMin = Infinity;
    let yMax = -Infinity;
    let xMin = Infinity;
    let xMax = -Infinity;
    for (const [x, y] of ring) {
      yMin = Math.min(yMin, y);
      yMax = Math.max(yMax, y);
      xMin = Math.min(xMin, x);
      xMax = Math.max(xMax, x);
    }
    const ci = positions.length / 3;
    positions.push((xMin + xMax) / 2, (yMin + yMax) / 2 + 0.02, zEnd);
    for (let j = 0; j < M; j++) {
      const jn = (j + 1) % M;
      indices.push(ci, lastIdx + jn, lastIdx + j);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, materials.paintDouble);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.name = capFront ? 'frontFixedHull' : 'rearFixedHull';
  return mesh;
}

function addWheelHouse(parent, materials, side, axleZ) {
  const theta0 = ARCH_START;
  const theta1 = Math.PI - ARCH_START;
  const R = DIM.archR;
  const cy = DIM.wheelCenterY;

  // Dark wheel-well liner.
  {
    const rows = 44;
    const positions = [];
    const indices = [];
    for (let i = 0; i <= rows; i++) {
      const th = lerp(theta0, theta1, i / rows);
      const z = axleZ + (R + 0.003) * Math.cos(th);
      const y = cy + (R + 0.003) * Math.sin(th);
      const yy = clamp(y, DIM.floorY, 1.03);
      const xOut = side * (sideX(clamp(z, DIM.zRear, DIM.zFront), yy) - 0.009);
      const xIn = side * 0.62;
      positions.push(xOut, y, z, xIn, y, z);
      if (i < rows) {
        const a = i * 2;
        indices.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    const liner = new THREE.Mesh(geo, materials.matteBlack);
    liner.name = 'wheelHouseLiner';
    parent.add(liner);
  }

  // Slim matte arch lip hugging the body opening.
  {
    const rows = 48;
    const cols = 3;
    const positions = [];
    const indices = [];
    for (let i = 0; i <= rows; i++) {
      const th = lerp(theta0, theta1, i / rows);
      for (let j = 0; j <= cols; j++) {
        const rad = lerp(R - 0.009, R + 0.031, j / cols);
        const z = axleZ + rad * Math.cos(th);
        const y = cy + rad * Math.sin(th);
        const yy = clamp(y, DIM.floorY - 0.002, 1.035);
        const x = side * (sideX(clamp(z, DIM.zRear, DIM.zFront), yy) + 0.0085);
        positions.push(x, y, z);
      }
    }
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const a = i * (cols + 1) + j;
        const b = a + 1;
        const c = a + cols + 1;
        const d = c + 1;
        indices.push(a, c, b, b, c, d);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    const trim = new THREE.Mesh(geo, materials.matteBlack);
    trim.name = 'wheelArchTrim';
    parent.add(trim);
  }
}

// ---------------------------------------------------------------------------
// Bonnet
// ---------------------------------------------------------------------------

function buildHood(materials) {
  const g = new THREE.Group();
  g.name = 'hoodAssembly';

  const pts = [
    [HOOD.z0, -1],
    [HOOD.z1, -1],
    [HOOD.z1, 1],
    [HOOD.z0, 1],
  ];
  const shape = roundedPolygonShape(pts, 0.02);
  const mapFn = (z, s) => {
    const wFull = sideX(z, sideTopY(z));
    const x = s * (wFull - HOOD.inset);
    return new THREE.Vector3(x, hoodY(z, x, 0.005), z);
  };
  const skin = new THREE.Mesh(
    surfaceFromShape(shape, mapFn, { curveSegments: 5, subdivisions: 2 }),
    materials.paintDouble
  );
  addEdges(skin);
  g.add(skin);

  // Crisp dark shut lines around the bonnet.
  const edge = (z0, z1, n, fn) => {
    const arr = [];
    for (let i = 0; i <= n; i++) {
      const p = fn(lerp(z0, z1, i / n));
      arr.push([p.x, p.y, p.z]);
    }
    return tubeFromPoints(arr, 0.0042, materials.rubberTrim, { tubularSegments: 72, radialSegments: 6 });
  };
  for (const s of [-1, 1]) {
    const wFull = (z) => sideX(z, sideTopY(z));
    g.add(
      edge(HOOD.z0 - 0.006, HOOD.z1 + 0.004, 24, (z) => {
        const x = s * (wFull(z) - HOOD.inset + 0.003);
        return new THREE.Vector3(x, hoodY(z, x, 0.008), z);
      })
    );
  }
  g.add(
    edge(-1, 1, 22, (s) => {
      const z = HOOD.z1 + 0.003;
      const wFull = sideX(z, sideTopY(z));
      const x = s * (wFull - HOOD.inset);
      return new THREE.Vector3(x, hoodY(z, x, 0.008), z);
    })
  );
  g.add(
    edge(-1, 1, 22, (s) => {
      const z = HOOD.z0 - 0.005;
      const wFull = sideX(z, sideTopY(z));
      const x = s * (wFull - HOOD.inset);
      return new THREE.Vector3(x, hoodY(z, x, 0.008), z);
    })
  );

  return g;
}

// ---------------------------------------------------------------------------
// Greenhouse (fixed parts)
// ---------------------------------------------------------------------------

function addFixedWindow(materials, parent, outlinePts, glassPts, offsetFrame = 0.003, offsetGlass = 0.009, side = 1) {
  const mapFrame = (z, y) => {
    const p = greenhousePoint(z, y, side, offsetFrame);
    return new THREE.Vector3(p.x, p.y, p.z);
  };
  const mapGlass = (z, y) => {
    const p = greenhousePoint(z, y, side, offsetGlass);
    return new THREE.Vector3(p.x, p.y, p.z);
  };
  const frame = new THREE.Mesh(
    surfaceFromShape(roundedPolygonShape(outlinePts, 0.016), mapFrame, {
      curveSegments: 5,
      subdivisions: 1,
    }),
    materials.glossBlack
  );
  parent.add(frame);
  const glass = new THREE.Mesh(
    surfaceFromShape(roundedPolygonShape(glassPts, 0.018), mapGlass, {
      curveSegments: 5,
      subdivisions: 2,
    }),
    materials.glassSide
  );
  glass.renderOrder = 5;
  glass.name = 'quarterGlass';
  parent.add(glass);
}

function buildGreenhouse(materials) {
  const fixed = new THREE.Group();
  fixed.name = 'greenhouseFixed';
  const roofGroup = new THREE.Group();
  roofGroup.name = 'roofAssembly';

  const mapGH = (z, y, side, offset = 0) => {
    const p = greenhousePoint(z, y, side, offset);
    return new THREE.Vector3(p.x, p.y, p.z);
  };

  for (const side of [-1, 1]) {
    // Rear quarter window (fixed) with gloss-black frame.
    addFixedWindow(
      materials,
      fixed,
      [
        [-0.818, 1.045],
        [-1.552, 1.063],
        [-1.655, 1.598],
        [-0.838, 1.598],
      ],
      [
        [-0.84, 1.062],
        [-1.535, 1.079],
        [-1.638, 1.58],
        [-0.852, 1.58],
      ],
      0.003,
      0.009,
      side
    );

    // A-pillar (gloss black, sweeping from cowl to roof).
    {
      const pts = [
        [0.92, 1.035],
        [1.008, 1.035],
        [0.328, 1.602],
        [0.232, 1.602],
      ];
      const mesh = new THREE.Mesh(
        surfaceFromShape(roundedPolygonShape(pts, 0.012), (z, y) => mapGH(z, y, side, 0.006), {
          curveSegments: 5,
          subdivisions: 1,
        }),
        materials.glossBlack
      );
      fixed.add(mesh);
    }

    // B-pillar (gloss black).
    {
      const pts = [
        [0.148, 1.04],
        [0.058, 1.04],
        [-0.008, 1.6],
        [0.088, 1.6],
      ];
      const mesh = new THREE.Mesh(
        surfaceFromShape(roundedPolygonShape(pts, 0.012), (z, y) => mapGH(z, y, side, 0.006), {
          curveSegments: 5,
          subdivisions: 1,
        }),
        materials.glossBlack
      );
      fixed.add(mesh);
    }

    // C-pillar (gloss black).
    {
      const pts = [
        [-0.722, 1.04],
        [-0.834, 1.045],
        [-0.84, 1.6],
        [-0.735, 1.6],
      ];
      const mesh = new THREE.Mesh(
        surfaceFromShape(roundedPolygonShape(pts, 0.012), (z, y) => mapGH(z, y, side, 0.006), {
          curveSegments: 5,
          subdivisions: 1,
        }),
        materials.glossBlack
      );
      fixed.add(mesh);
    }

    // D-pillar / rear quarter trailing edge.
    {
      const pts = [
        [-1.53, 1.04],
        [-1.70, 1.04],
        [-1.70, 1.602],
        [-1.648, 1.602],
        [-1.535, 1.07],
      ];
      const mesh = new THREE.Mesh(
        surfaceFromShape(roundedPolygonShape(pts, 0.014), (z, y) => mapGH(z, y, side, 0.006), {
          curveSegments: 5,
          subdivisions: 1,
        }),
        materials.glossBlack
      );
      fixed.add(mesh);
    }

    // Continuous gloss-black roof rail above the side glass.
    {
      const shapePts = [];
      const n = 32;
      for (let i = 0; i <= n; i++) shapePts.push([lerp(0.33, -1.66, i / n), 1.59]);
      for (let i = n; i >= 0; i--) {
        const z = lerp(0.33, -1.66, i / n);
        shapePts.push([z, roofEdgeY(z) + 0.004]);
      }
      const mesh = new THREE.Mesh(
        surfaceFromShape(polygonShape(shapePts), (z, y) => {
          const p = greenhousePoint(z, Math.min(y, 1.6), side, 0.004);
          return new THREE.Vector3(p.x, y, p.z);
        }, { subdivisions: 1 }),
        materials.glossBlack
      );
      fixed.add(mesh);
    }

    // Chrome window surround: beltline, roof rail, and rear quarter slant.
    {
      const belt = [];
      for (let i = 0; i <= 30; i++) {
        const z = lerp(0.915, -1.54, i / 30);
        belt.push(greenhousePoint(z, 1.047, side, 0.013));
      }
      fixed.add(tubeFromPoints(belt, 0.0115, materials.chrome, { tubularSegments: 72, radialSegments: 8 }));

      const top = [];
      for (let i = 0; i <= 30; i++) {
        const z = lerp(0.325, -1.66, i / 30);
        top.push(greenhousePoint(z, 1.596, side, 0.013));
      }
      fixed.add(tubeFromPoints(top, 0.0115, materials.chrome, { tubularSegments: 72, radialSegments: 8 }));

      const slant = [];
      const p0 = greenhousePoint(-1.535, 1.079, side, 0.014);
      const p1 = greenhousePoint(-1.64, 1.58, side, 0.014);
      for (let i = 0; i <= 12; i++) {
        const t = i / 12;
        slant.push(new THREE.Vector3(lerp(p0.x, p1.x, t), lerp(p0.y, p1.y, t), lerp(p0.z, p1.z, t)));
      }
      fixed.add(tubeFromPoints(slant, 0.0115, materials.chrome, { tubularSegments: 36, radialSegments: 8 }));
    }
  }

  // -------------------------------------------------------------------------
  // Windscreen
  // -------------------------------------------------------------------------
  const wsGeo = gridSurface({
    nu: 24,
    nv: 22,
    pointFn: (u, v) => {
      const p = windshieldPoint(u * 2 - 1, v);
      return new THREE.Vector3(p.x, p.y, p.z);
    },
    flip: true,
  });
  const windshield = new THREE.Mesh(wsGeo, materials.glassWindshield);
  windshield.name = 'windshield';
  windshield.renderOrder = 5;
  fixed.add(windshield);

  // Black ceramic frit frame following windscreen perimeter.
  {
    const perimeter = [];
    const N = 24;
    for (let i = 0; i <= N; i++) perimeter.push(windshieldPoint(-1 + (2 * i) / N, 0.002, 0.007));
    for (let i = 1; i <= 18; i++) perimeter.push(windshieldPoint(1, i / 18, 0.007));
    for (let i = N - 1; i >= 0; i--) perimeter.push(windshieldPoint(-1 + (2 * i) / N, 1, 0.007));
    for (let i = 17; i >= 1; i--) perimeter.push(windshieldPoint(-1, i / 18, 0.007));
    const pts = perimeter.map((p) => new THREE.Vector3(p.x, p.y, p.z));
    fixed.add(tubeFromPoints(pts, 0.013, materials.glossBlack, { closed: true, tubularSegments: 160, radialSegments: 8 }));
  }

  // Cowl tray under the wipers.
  {
    const p = windshieldPoint(0, 0);
    rbox(fixed, materials.rubberTrim, 1.6, 0.022, 0.075, 0, p.y - 0.012, 1.022, 0.008, null, 3);
    rbox(fixed, materials.glossBlack, 1.56, 0.012, 0.02, 0, p.y + 0.004, 1.004, 0.004, null, 2);
  }

  // Wipers resting along the windscreen base.
  {
    const wiperPos = (s, v, extraZ = 0.018, extraY = 0.016) => {
      const p = windshieldPoint(s, v);
      // Glass normal near the base points up and forward; offset along it.
      return new THREE.Vector3(p.x, p.y + extraY, p.z + extraZ);
    };
    const makeWiper = (s0, s1, v, pivotS) => {
      const bladePts = [];
      for (let i = 0; i <= 10; i++) bladePts.push(wiperPos(lerp(s0, s1, i / 10), v, 0.024, 0.014));
      const blade = tubeFromPoints(bladePts, 0.0095, materials.rubberTrim, {
        tubularSegments: 32,
        radialSegments: 8,
      });
      fixed.add(blade);
      const clip = tubeFromPoints(
        bladePts.filter((_, i) => i === 3 || i === 5 || i === 7),
        0.014,
        materials.glossBlack,
        { tubularSegments: 12, radialSegments: 6 }
      );
      fixed.add(clip);

      const pivot = wiperPos(pivotS, 0.0, 0.04, 0.03);
      const armMid = wiperPos(lerp(pivotS, (s0 + s1) / 2, 0.62), v * 0.45, 0.042, 0.03);
      const armEnd = wiperPos((s0 + s1) / 2, v, 0.032, 0.02);
      const arm = tubeFromPoints([pivot, armMid, armEnd], 0.0085, materials.glossBlack, {
        tubularSegments: 18,
        radialSegments: 7,
      });
      fixed.add(arm);
      const base = new THREE.Mesh(new THREE.CylinderGeometry(0.027, 0.031, 0.026, 20), materials.glossBlack);
      base.rotation.x = 1.1;
      base.position.copy(pivot);
      fixed.add(base);
    };
    makeWiper(-0.64, -0.06, 0.075, -0.58);
    makeWiper(-0.18, 0.58, 0.145, -0.03);
  }

  // -------------------------------------------------------------------------
  // Roof, panoramic sunroof, rails and antenna
  // -------------------------------------------------------------------------
  {
    // Painted roof skin built as a trimmed panel with a real panoramic opening,
    // so the tinted glass roof looks into the cabin rather than onto paint.
    const roofPts = [];
    const nEdge = 26;
    for (let i = 0; i <= nEdge; i++) {
      const z = lerp(DIM.roofFrontZ, DIM.roofRearZ, i / nEdge);
      roofPts.push([roofHalf(z) - 0.002, z]);
    }
    for (let i = nEdge; i >= 0; i--) {
      const z = lerp(DIM.roofFrontZ, DIM.roofRearZ, i / nEdge);
      roofPts.push([-(roofHalf(z) - 0.002), z]);
    }
    const roofShape = polygonShape(roofPts);
    roofShape.holes.push(roundedRectShape(1.04, 1.05, 0.12, 0, -0.47));
    const roofGeo = surfaceFromShape(
      roofShape,
      (x, z) => new THREE.Vector3(x, roofYAt(x, z), z),
      { curveSegments: 10, subdivisions: 2 }
    );
    const roofMesh = new THREE.Mesh(roofGeo, materials.paintDouble);
    addEdges(roofMesh);
    roofMesh.name = 'roofPanel';
    roofGroup.add(roofMesh);
  }

  // Panoramic glass roof.
  {
    const zc = -0.47;
    const mapRoofShape = (lift) => (a, b) => {
      const x = a;
      const z = zc + b;
      return new THREE.Vector3(x, roofYAt(x, z) + lift, z);
    };
    // Frame ring (outer trim minus the opening).
    const frameOuter = roundedRectShape(1.16, 1.17, 0.15);
    frameOuter.holes.push(roundedRectShape(1.06, 1.07, 0.115));
    const frame = new THREE.Mesh(
      surfaceFromShape(frameOuter, mapRoofShape(0.004), { curveSegments: 14, subdivisions: 1 }),
      materials.glossBlack
    );
    roofGroup.add(frame);

    const glassShape = roundedRectShape(1.085, 1.095, 0.12);
    const glass = new THREE.Mesh(
      surfaceFromShape(glassShape, mapRoofShape(0.009), { curveSegments: 14, subdivisions: 2 }),
      materials.glassRoof
    );
    glass.renderOrder = 6;
    glass.name = 'panoramicRoofGlass';
    roofGroup.add(glass);

    // Black frame outline tube.
    const rimPts = roundedRectShape(1.16, 1.17, 0.15).getPoints(18).map((p) => {
      const x = p.x;
      const z = zc + p.y;
      return new THREE.Vector3(x, roofYAt(x, z) + 0.012, z);
    });
    roofGroup.add(tubeFromPoints(rimPts, 0.008, materials.glossBlack, { closed: true, tubularSegments: 120, radialSegments: 7 }));

    // Cross-car structural seam between front and rear glass panels.
    const seam = [];
    for (let i = 0; i <= 18; i++) {
      const x = lerp(-0.53, 0.53, i / 18);
      seam.push([x, roofYAt(x, -0.445) + 0.015, -0.445]);
    }
    roofGroup.add(tubeFromPoints(seam, 0.0065, materials.glossBlack, { tubularSegments: 40, radialSegments: 7 }));
  }

  // Flush satin roof rails.
  for (const side of [-1, 1]) {
    const pts = [];
    for (let i = 0; i <= 16; i++) {
      const z = lerp(0.02, -1.46, i / 16);
      const x = side * 0.64;
      pts.push(new THREE.Vector3(x, roofYAt(x, z) + 0.032, z));
    }
    roofGroup.add(tubeFromPoints(pts, 0.021, materials.gunmetal, { tubularSegments: 54, radialSegments: 10 }));
    for (const z of [0.0, -0.35, -0.72, -1.1, -1.43]) {
      const x = side * 0.64;
      rbox(roofGroup, materials.glossBlack, 0.05, 0.03, 0.095, x, roofYAt(x, z) + 0.014, z, 0.013, null, 3);
    }
  }

  // Shark-fin antenna.
  {
    const zShift = -1.48;
    const yBase = roofCenterY(zShift) - 0.002;
    const profile = [
      [0.082, 0],
      [-0.088, 0],
      [-0.062, 0.028],
      [-0.028, 0.072],
      [-0.004, 0.08],
      [0.036, 0.036],
    ];
    const halfX = 0.017;
    const positions = [];
    for (const s of [-1, 1]) for (const [z, y] of profile) positions.push(s * halfX, yBase + y, zShift + z);
    const n = profile.length;
    const indices = [];
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      indices.push(i, j, n + i, j, n + j, n + i);
    }
    // Caps
    for (const [off, flip] of [
      [0, false],
      [n, true],
    ]) {
      for (let i = 1; i < n - 1; i++) {
        if (flip) indices.push(off, off + i, off + i + 1);
        else indices.push(off, off + i + 1, off + i);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    const fin = new THREE.Mesh(geo, materials.glossBlack);
    fin.castShadow = true;
    roofGroup.add(fin);
  }

  return { fixed, roofGroup };
}

/**
 * Gloss-black wrap-around D-pillars that connect the roof rear corners to the
 * tail-lamp shoulders, closing the body between the hatch glass and the rear
 * quarter panels like a floating-roof European MPV.
 */
function buildHatchSurrounds(materials) {
  const g = new THREE.Group();
  g.name = 'hatchSurrounds';
  const outerCurveFor = (side) =>
    new THREE.CatmullRomCurve3(
      [
        [0.752, 1.602, -1.70],
        [0.775, 1.44, -1.84],
        [0.8, 1.28, -1.99],
        [0.818, 1.13, -2.16],
        [0.812, 1.055, -2.27],
        [0.79, 1.04, -2.33],
      ].map(([x, y, z]) => new THREE.Vector3(side * x, y, z)),
      false,
      'catmullrom',
      0.5
    );

  for (const side of [-1, 1]) {
    const outer = outerCurveFor(side);
    const geo = gridSurface({
      nu: 10,
      nv: 20,
      pointFn: (u, v) => {
        // v=0 at roof/glass top, v=1 at shoulder/tail-lamp base.
        const innerW = hatchGlassPoint(1, 1 - v, -0.006, 0.008);
        const inner = new THREE.Vector3(side * innerW.x, innerW.y, innerW.z);
        const o = outer.getPoint(v);
        const p = inner.clone().lerp(o, u);
        // Gentle outward crown so studio reflections wrap around the pillar.
        const bulge = Math.sin(Math.PI * u) * Math.sin(Math.PI * Math.min(1, v * 0.92));
        p.x += side * 0.014 * bulge;
        p.z -= 0.028 * bulge;
        p.y += 0.012 * bulge;
        return p;
      },
      flip: side > 0,
    });
    const mesh = new THREE.Mesh(geo, materials.glossBlack);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    g.add(mesh);
  }
  return g;
}

// ---------------------------------------------------------------------------
// Front fascia
// ---------------------------------------------------------------------------

function buildFrontClip(materials) {
  const clip = new THREE.Group();
  clip.name = 'frontClip';
  const headlights = [];
  const frontZ = DIM.zFront;

  // Wide shield grille with mesh backing, chrome surround, slats and crest.
  {
    const grilleOutline = roundedPolygonShape(
      [
        [-0.565, 0.635],
        [0.565, 0.635],
        [0.495, 0.868],
        [-0.495, 0.868],
      ],
      0.042
    );
    const backing = new THREE.Mesh(new THREE.ShapeGeometry(grilleOutline, 16), materials.grilleMesh);
    backing.position.set(0, 0, frontZ + 0.024);
    clip.add(backing);

    const rimPts = grilleOutline.getPoints(22).map((p) => new THREE.Vector3(p.x, p.y, frontZ + 0.047));
    clip.add(tubeFromPoints(rimPts, 0.0155, materials.chrome, { closed: true, tubularSegments: 110, radialSegments: 10 }));

    // Recessed inner black border.
    const innerOutline = roundedPolygonShape(
      [
        [-0.54, 0.652],
        [0.54, 0.652],
        [0.475, 0.854],
        [-0.475, 0.854],
      ],
      0.035
    );
    const innerRim = innerOutline.getPoints(18).map((p) => new THREE.Vector3(p.x, p.y, frontZ + 0.018));
    clip.add(tubeFromPoints(innerRim, 0.008, materials.glossBlack, { closed: true, tubularSegments: 100, radialSegments: 6 }));

    const hwAt = (yy) => lerp(0.565, 0.495, (yy - 0.635) / (0.868 - 0.635));

    // Slim satin blades frame the field.
    for (const yy of [0.665, 0.852]) {
      const w = (hwAt(yy) - 0.036) * 2;
      rbox(clip, materials.satinSilver, w, 0.008, 0.024, 0, yy, frontZ + 0.05, 0.004, null, 2);
    }

    // Parametric diamond-stud field — contemporary, precise, and merged at build time.
    const studRows = [0.694, 0.722, 0.75, 0.778, 0.806, 0.834];
    for (let r = 0; r < studRows.length; r++) {
      const yy = studRows[r];
      const usable = hwAt(yy) - 0.09;
      const step = 0.08;
      const offset = r % 2 ? step / 2 : 0;
      for (let xx = -usable + offset; xx <= usable; xx += step) {
        if (Math.abs(xx) < 0.068 && yy > 0.755) continue; // leave room for the crest
        rbox(clip, materials.satinSilver, 0.03, 0.03, 0.016, xx, yy, frontZ + 0.048, 0.005, [0, 0, Math.PI / 4], 2);
      }
    }

    const badge = createCrest(materials, 0.94);
    badge.position.set(0, 0.826, frontZ + 0.068);
    clip.add(badge);
  }

  // Lower wide intake.
  {
    const lowerOutline = roundedPolygonShape(
      [
        [-0.59, 0.422],
        [0.59, 0.422],
        [0.53, 0.526],
        [-0.53, 0.526],
      ],
      0.04
    );
    const backing = new THREE.Mesh(new THREE.ShapeGeometry(lowerOutline, 14), materials.grilleMesh);
    backing.position.set(0, 0, frontZ + 0.016);
    clip.add(backing);
    const rimPts = lowerOutline.getPoints(20).map((p) => new THREE.Vector3(p.x, p.y, frontZ + 0.028));
    clip.add(tubeFromPoints(rimPts, 0.011, materials.satinSilver, { closed: true, tubularSegments: 100, radialSegments: 8 }));

    // Two slim satin blades across the intake.
    for (const yy of [0.462, 0.493]) {
      const w = lerp(1.18, 1.06, (yy - 0.422) / 0.104) - 0.1;
      rbox(clip, materials.gunmetal, w, 0.009, 0.02, 0, yy, frontZ + 0.036, 0.004, null, 2);
    }
  }

  // EU showroom plate mounted cleanly between grille and intake.
  {
    rbox(clip, materials.chrome, 0.476, 0.114, 0.016, 0, 0.584, frontZ + 0.034, 0.012, null, 3);
    const plate = new THREE.Mesh(new THREE.PlaneGeometry(0.45, 0.098), materials.plate);
    plate.position.set(0, 0.584, frontZ + 0.0445);
    clip.add(plate);
  }

  // Sculpted side air curtains.
  for (const s of [-1, 1]) {
    const group = new THREE.Group();
    group.position.set(s * 0.65, 0.556, frontZ + 0.038);
    group.rotation.y = s * 0.34;
    clip.add(group);
    rbox(group, materials.glossBlack, 0.075, 0.145, 0.03, 0, 0, 0, 0.026, null, 4);
    rbox(group, materials.satinSilver, 0.012, 0.118, 0.014, s * 0.012, 0, 0.018, 0.006, null, 2);
    rbox(group, materials.gunmetal, 0.012, 0.118, 0.014, -s * 0.017, 0, 0.018, 0.006, null, 2);
  }

  // Parking sensors on the painted bumper band.
  const sensorGeo = new THREE.CylinderGeometry(0.011, 0.011, 0.008, 16);
  sensorGeo.rotateX(Math.PI / 2);
  for (const x of [-0.5, -0.3, 0.3, 0.5]) {
    const sensor = new THREE.Mesh(sensorGeo, materials.gunmetal);
    sensor.position.set(x, 0.613, frontZ + 0.006);
    clip.add(sensor);
  }

  // Front splitter and satin skid plate.
  rbox(clip, materials.matteBlack, 1.28, 0.045, 0.15, 0, 0.3, frontZ - 0.015, 0.03, null, 4);
  rbox(clip, materials.satinSilver, 0.43, 0.03, 0.11, 0, 0.326, frontZ + 0.032, 0.012, null, 3);
  for (const s of [-1, 1]) {
    rbox(clip, materials.glossBlack, 0.08, 0.025, 0.1, s * 0.42, 0.31, frontZ + 0.025, 0.01, null, 2);
  }

  // Headlights.
  for (const side of [-1, 1]) {
    const hl = createHeadlight(materials, side);
    clip.add(hl);
    headlights.push(hl);
    clip.add(createSideLightWing(materials, side));
  }

  return { clip, headlights };
}

// ---------------------------------------------------------------------------
// Rear bumper fascia + hatch
// ---------------------------------------------------------------------------

function rearBumperZ(x, y) {
  const t = Math.abs(x) / 0.84;
  const ty = (y - 0.44) / 0.22;
  return -2.33 + 0.15 * Math.pow(t, 2.4) - 0.03 * ty * ty * (1 - 0.5 * t);
}

function buildRearClip(materials) {
  const clip = new THREE.Group();
  clip.name = 'rearClip';
  const taillights = [];

  // Sculpted rear bumper shell.
  const bumperGeo = gridSurface({
    nu: 34,
    nv: 12,
    pointFn: (u, v) => {
      const x = lerp(-0.845, 0.845, u);
      const y = lerp(0.285, 0.655, v);
      return new THREE.Vector3(x, y, rearBumperZ(x, y));
    },
    flip: true,
  });
  const bumper = new THREE.Mesh(bumperGeo, materials.paintDouble);
  addEdges(bumper);
  clip.add(bumper);

  // Lower diffuser.
  const diffGeo = gridSurface({
    nu: 22,
    nv: 5,
    pointFn: (u, v) => {
      const x = lerp(-0.62, 0.62, u);
      const y = lerp(0.285, 0.42, v);
      return new THREE.Vector3(x, y, rearBumperZ(x, y) - 0.012);
    },
    flip: true,
  });
  const diffuser = new THREE.Mesh(diffGeo, materials.matteBlack);
  clip.add(diffuser);

  // Satin skid plate + diffuser fins.
  rbox(clip, materials.satinSilver, 0.48, 0.034, 0.085, 0, 0.335, rearBumperZ(0, 0.335) - 0.032, 0.014, null, 3);
  for (const x of [-0.34, -0.22, 0.22, 0.34]) {
    rbox(clip, materials.glossBlack, 0.018, 0.075, 0.06, x, 0.33, rearBumperZ(x, 0.33) - 0.022, 0.007, null, 2);
  }

  // Chrome strip across the bumper.
  {
    const pts = [];
    for (let i = 0; i <= 18; i++) {
      const x = lerp(-0.57, 0.57, i / 18);
      pts.push([x, 0.487, rearBumperZ(x, 0.487) - 0.012]);
    }
    clip.add(tubeFromPoints(pts, 0.0115, materials.chrome, { tubularSegments: 54, radialSegments: 8 }));
  }

  // Reflectors.
  for (const s of [-1, 1]) {
    const x = s * 0.66;
    const z = rearBumperZ(x, 0.505) - 0.016;
    const refl = rbox(clip, materials.tailLedDim, 0.028, 0.105, 0.014, x, 0.505, z, 0.008, [0, -s * 0.48, 0], 3);
    refl.material = materials.lensRed;
    // inner bright insert
    rbox(clip, materials.tailLedDim, 0.012, 0.078, 0.008, x - s * 0.004, 0.505, z - 0.006, 0.004, [0, -s * 0.48, 0], 2);
  }

  // Rear parking sensors.
  const sensorGeo = new THREE.CylinderGeometry(0.011, 0.011, 0.008, 16);
  sensorGeo.rotateX(Math.PI / 2);
  for (const x of [-0.5, -0.28, 0.28, 0.5]) {
    const sensor = new THREE.Mesh(sensorGeo, materials.gunmetal);
    sensor.position.set(x, 0.6, rearBumperZ(x, 0.6) - 0.004);
    clip.add(sensor);
  }

  // Tall LED taillights wrapping the rear corners.
  for (const side of [-1, 1]) {
    const tl = createTaillight(materials, side);
    clip.add(tl);
    taillights.push(tl);
  }

  return { clip, taillights };
}

function hatchBackZ(y) {
  const v = clamp((y - 0.655) / 0.45, 0, 1);
  return -2.3 + 0.08 * Math.pow(v, 1.6) - 0.06 * Math.sin(Math.PI * v);
}

function hatchGlassPoint(s, v, offZ = 0, offY = 0) {
  const width = lerp(0.565, 0.705, v);
  const x = s * width;
  const y = lerp(1.108, 1.618, v) - 0.018 * s * s * Math.sin(Math.PI * v) + offY;
  const zc = lerp(-2.205, -1.7, v);
  const bulge = 0.058 * (1 - s * s) * Math.sin(Math.PI * clamp(v, 0.03, 0.97));
  return new THREE.Vector3(x, y, zc - bulge + offZ);
}

function buildHatch(materials, carRoot, hinge) {
  const pivot = new THREE.Group();
  pivot.name = 'hatchPivot';
  pivot.position.set(0, DIM.hingeRoofY, DIM.hingeRoofZ);
  carRoot.add(pivot);
  const content = new THREE.Group();
  content.position.set(0, -DIM.hingeRoofY, -DIM.hingeRoofZ);
  pivot.add(content);

  // Rear hatch glass.
  const glassGeo = gridSurface({
    nu: 20,
    nv: 20,
    pointFn: (u, v) => {
      const s = u * 2 - 1;
      const p = hatchGlassPoint(s, v);
      return p;
    },
    flip: true,
  });
  const glass = new THREE.Mesh(glassGeo, materials.glassSide);
  glass.renderOrder = 5;
  glass.name = 'hatchGlass';
  content.add(glass);

  // Glass frame — side rails, top and bottom.
  for (const s of [-1, 1]) {
    const pts = [];
    for (let i = 0; i <= 18; i++) pts.push(hatchGlassPoint(s, i / 18, -0.008, 0.008));
    content.add(tubeFromPoints(pts, 0.026, materials.glossBlack, { tubularSegments: 48, radialSegments: 8 }));
  }
  {
    const bottom = [];
    const top = [];
    for (let i = 0; i <= 18; i++) {
      const s = lerp(-1, 1, i / 18);
      bottom.push(hatchGlassPoint(s, 0, -0.01, 0.012));
      top.push(hatchGlassPoint(s, 1, -0.006, 0.006));
    }
    content.add(tubeFromPoints(bottom, 0.032, materials.glossBlack, { tubularSegments: 48, radialSegments: 8 }));
    content.add(tubeFromPoints(top, 0.03, materials.glossBlack, { tubularSegments: 48, radialSegments: 8 }));

    // Satin chrome trim across the glass base.
    const chromePts = [];
    for (let i = 0; i <= 16; i++) {
      const p = hatchGlassPoint(lerp(-0.82, 0.82, i / 16), 0, -0.045, 0.015);
      chromePts.push(p);
    }
    content.add(tubeFromPoints(chromePts, 0.0125, materials.chrome, { tubularSegments: 46, radialSegments: 8 }));
  }

  // Rear spoiler with high-mounted stop lamp.
  {
    const spoiler = rbox(content, materials.paintDouble, 1.44, 0.048, 0.18, 0, 1.632, -1.722, 0.024, [0.11, 0, 0], 5);
    addEdges(spoiler);
    rbox(content, materials.matteBlack, 1.34, 0.014, 0.135, 0, 1.608, -1.742, 0.007, [0.11, 0, 0], 3);
    const lamp = rbox(content, materials.stopLamp, 0.4, 0.012, 0.018, 0, 1.621, -1.806, 0.005, null, 2);
    lamp.name = 'highMountStopLamp';
  }

  // Lower tailgate panel.
  {
    const panelShape = roundedRectShape(1.17, 0.452, 0.045, 0, 0.881);
    const mapOuter = (x, y) => {
      const t = x / 0.6;
      const crease = -0.0045 * Math.exp(-Math.pow((y - 0.99) / 0.024, 2));
      return new THREE.Vector3(x, y, hatchBackZ(y) + 0.038 * t * t + crease);
    };
    const panel = new THREE.Mesh(
      surfaceFromShape(panelShape, mapOuter, { curveSegments: 8, subdivisions: 2 }),
      materials.paintDouble
    );
    addEdges(panel);
    panel.name = 'tailgatePanel';
    content.add(panel);

    // Inner tailgate trim (visible with hatch open).
    const innerShape = roundedRectShape(1.06, 0.36, 0.05, 0, 0.882);
    const inner = new THREE.Mesh(
      surfaceFromShape(innerShape, (x, y) => {
        const t = x / 0.6;
        return new THREE.Vector3(x, y, hatchBackZ(y) + 0.038 * t * t + 0.034);
      }, { curveSegments: 5, subdivisions: 1 }),
      materials.interiorSoft
    );
    content.add(inner);
    // Inner pull handle.
    rbox(content, materials.glossBlack, 0.23, 0.055, 0.03, 0, 0.73, hatchBackZ(0.73) + 0.052, 0.02, null, 3);
    rbox(content, materials.satinSilver, 0.18, 0.018, 0.016, 0, 0.73, hatchBackZ(0.73) + 0.07, 0.008, null, 2);
  }

  // License plate, chrome handle strip and crest on the tailgate.
  {
    const yPlate = 0.79;
    const zPlate = hatchBackZ(yPlate) + 0.004;
    const frame = rbox(content, materials.chrome, 0.48, 0.115, 0.018, 0, yPlate, zPlate + 0.012, 0.012, null, 3);
    const plateMat = materials.plate.clone();
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(0.452, 0.098), plateMat);
    plane.position.set(0, yPlate, zPlate - 0.003);
    plane.rotation.y = Math.PI;
    content.add(plane);

    // Chrome garnish strip with dark recess above the plate.
    const yGarnish = 0.928;
    const zG = hatchBackZ(yGarnish);
    rbox(content, materials.glossBlack, 0.5, 0.042, 0.018, 0, yGarnish, zG - 0.008, 0.012, null, 3);
    rbox(content, materials.chrome, 0.44, 0.019, 0.025, 0, yGarnish + 0.002, zG - 0.024, 0.008, null, 3);

    const badge = createCrest(materials, 0.76);
    const yB = 0.988;
    badge.position.set(0, yB, hatchBackZ(yB) - 0.026);
    badge.rotation.y = Math.PI;
    content.add(badge);
  }

  // Rear wiper.
  {
    const pivotPos = hatchGlassPoint(-0.27, 0.035, -0.034, 0.014);
    const base = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.03, 0.03, 18), materials.glossBlack);
    base.rotation.x = 1.15;
    base.position.copy(pivotPos);
    content.add(base);

    const armEnd = hatchGlassPoint(-0.07, 0.165, -0.035, 0.012);
    content.add(tubeFromPoints([pivotPos, hatchGlassPoint(-0.17, 0.1, -0.045, 0.015), armEnd], 0.008, materials.glossBlack, { tubularSegments: 14, radialSegments: 7 }));
    const bladePts = [];
    for (let i = 0; i <= 10; i++) {
      bladePts.push(hatchGlassPoint(lerp(-0.38, 0.23, i / 10), 0.168, -0.042, 0.014));
    }
    content.add(tubeFromPoints(bladePts, 0.009, materials.rubberTrim, { tubularSegments: 28, radialSegments: 7 }));
  }

  return { pivot, content };
}

// ---------------------------------------------------------------------------
// Doors
// ---------------------------------------------------------------------------

function buildMirror(materials, side, hinge, hingeX, hingeZ) {
  // Returns a group positioned in the door's local space (closed world position).
  const g = new THREE.Group();
  const wx = side * 1.032;
  const wy = 1.112;
  const wz = 0.775;
  g.position.set(wx - side * hingeX, wy, wz - hingeZ);
  g.name = 'doorMirror';

  // Housing (body coloured).
  const housing = rbox(g, materials.paintDouble, 0.175, 0.1, 0.11, 0, 0, 0, 0.04, [0, -side * 0.08, side * -0.04], 6);
  addEdges(housing);
  // Lower gloss black cap.
  rbox(g, materials.glossBlack, 0.145, 0.036, 0.085, 0, -0.052, 0.004, 0.016, null, 4);
  // Black base/stalk sweeping into the door skin.
  rbox(g, materials.glossBlack, 0.105, 0.042, 0.115, -side * 0.048, -0.075, 0.006, 0.022, [0.12, 0, side * 0.1], 4);
  rbox(g, materials.glossBlack, 0.13, 0.026, 0.14, -side * 0.078, -0.094, 0.022, 0.02, null, 3);

  // Mirror glass assembly angled slightly inward toward the driver.
  const mg = new THREE.Group();
  mg.position.set(side * 0.005, 0.008, -0.052);
  mg.rotation.y = side * 0.22;
  g.add(mg);
  rbox(mg, materials.glossBlack, 0.155, 0.084, 0.012, 0, 0, 0.0, 0.022, null, 4);
  const glass = new THREE.Mesh(new THREE.PlaneGeometry(0.136, 0.066), materials.mirrorGlass);
  glass.rotation.y = Math.PI;
  glass.position.z = -0.0085;
  mg.add(glass);
  // Thin indicator strip on the leading face.
  rbox(g, materials.amberLed, 0.085, 0.007, 0.006, side * 0.01, -0.018, 0.056, 0.003, [0, -side * 0.08, 0], 2);

  return g;
}

function buildDoor(materials, side, isFront, carRoot) {
  const hingeZ = isFront ? DIM.zHingeFront : DIM.zHingeRear;
  const hingeX = 0.934;
  const zMin = isFront ? 0.095 : -0.765;
  const zMax = isFront ? 0.93 : 0.06;
  const zMid = (zMin + zMax) / 2;
  const width = zMax - zMin;

  const door = new THREE.Group();
  door.name = isFront ? `frontDoor_${side > 0 ? 'L' : 'R'}` : `rearDoor_${side > 0 ? 'L' : 'R'}`;
  door.position.set(side * hingeX, 0, hingeZ);
  carRoot.add(door);
  const basePos = door.position.clone();

  const toLocal = (worldX, y, worldZ) => new THREE.Vector3(worldX - side * hingeX, y, worldZ - hingeZ);
  const outerOffset = (off) => (z, y) => side * (sideX(clamp(z, -2.2, 2.2), y) + off - hingeX);

  // Outer painted door skin.
  {
    const pts = [
      [zMin, 0.372],
      [zMin + 0.02, 0.35],
      [zMax - 0.02, 0.35],
      [zMax, 0.372],
      [zMax, 1.014],
      [zMax - 0.018, 1.03],
      [zMin + 0.018, 1.03],
      [zMin, 1.014],
    ];
    const shape = roundedPolygonShape(pts, 0.014);
    const skin = new THREE.Mesh(
      surfaceFromShape(shape, (a, b) => {
        const x = side * (sideX(a, b) + 0.002) - side * hingeX;
        return new THREE.Vector3(x, b, a - hingeZ);
      }, { curveSegments: 5, subdivisions: 2 }),
      materials.paintDouble
    );
    addEdges(skin);
    skin.name = 'doorOuterSkin';
    door.add(skin);
  }

  // Inner door card.
  {
    const pts = [
      [zMin + 0.035, 0.4],
      [zMin + 0.05, 0.385],
      [zMax - 0.05, 0.385],
      [zMax - 0.035, 0.4],
      [zMax - 0.035, 1.006],
      [zMax - 0.05, 1.018],
      [zMin + 0.05, 1.018],
      [zMin + 0.035, 1.006],
    ];
    const shape = roundedPolygonShape(pts, 0.02);
    const card = new THREE.Mesh(
      surfaceFromShape(shape, (a, b) => {
        const x = side * (sideX(a, b) - 0.055 - hingeX);
        return new THREE.Vector3(x, b, a - hingeZ);
      }, { curveSegments: 4, subdivisions: 1 }),
      materials.leather
    );
    door.add(card);
    // Padded upper insert.
    const insPts = [
      [zMin + 0.09, 0.595],
      [zMax - 0.09, 0.595],
      [zMax - 0.11, 0.92],
      [zMin + 0.11, 0.92],
    ];
    const insert = new THREE.Mesh(
      surfaceFromShape(roundedPolygonShape(insPts, 0.03), (a, b) => {
        const x = side * (sideX(a, b) - 0.068 - hingeX);
        return new THREE.Vector3(x, b, a - hingeZ);
      }, { curveSegments: 4, subdivisions: 1 }),
      materials.leatherInsert
    );
    door.add(insert);
  }

  // Armrest, ambient strip, inner pull handle and speaker.
  {
    const armZ = isFront ? 0.34 : -0.37;
    const armX = side * (sideX(armZ, 0.745) - 0.095 - hingeX);
    const arm = rbox(door, materials.leather, 0.075, 0.058, 0.43, armX, 0.748, armZ - hingeZ, 0.026, [0, 0, 0], 5);
    addEdges(arm, false, true);
    // Ambient light under the armrest.
    const aStrip = new THREE.Mesh(new THREE.BoxGeometry(0.006, 0.007, 0.34), materials.ambient);
    aStrip.position.set(side * (sideX(armZ, 0.7) - 0.13 - hingeX), 0.708, armZ - hingeZ);
    door.add(aStrip);

    // Inner chrome door release.
    const handleZ = isFront ? 0.3 : -0.55;
    const hx = side * (sideX(handleZ, 0.9) - 0.074 - hingeX);
    rbox(door, materials.glossBlack, 0.02, 0.066, 0.21, hx + side * 0.006, 0.9, handleZ - hingeZ, 0.014, null, 3);
    rbox(door, materials.chrome, 0.024, 0.024, 0.16, hx, 0.9, handleZ - hingeZ, 0.01, null, 3);

    // Speaker with machined rings.
    const spZ = isFront ? 0.72 : -0.56;
    const spY = 0.53;
    const spX = side * (sideX(spZ, spY) - 0.068 - hingeX);
    const grilleGeo = new THREE.CylinderGeometry(0.078, 0.078, 0.018, 36);
    grilleGeo.rotateZ(Math.PI / 2);
    const grille = new THREE.Mesh(grilleGeo, materials.gunmetal);
    grille.position.set(spX, spY, spZ - hingeZ);
    door.add(grille);
    const ringGeo = new THREE.TorusGeometry(0.08, 0.007, 10, 40);
    ringGeo.rotateY(Math.PI / 2);
    const ring = new THREE.Mesh(ringGeo, materials.satinSilver);
    ring.position.set(spX - side * 0.011, spY, spZ - hingeZ);
    door.add(ring);
    const innerGeo = new THREE.TorusGeometry(0.045, 0.005, 8, 32);
    innerGeo.rotateY(Math.PI / 2);
    const innerRing = new THREE.Mesh(innerGeo, materials.glossBlack);
    innerRing.position.set(spX - side * 0.012, spY, spZ - hingeZ);
    door.add(innerRing);
  }

  // Lower door pocket.
  {
    const pocketZ = zMid - hingeZ;
    const px = side * (sideX(zMid, 0.47) - 0.1 - hingeX);
    rbox(door, materials.interiorPlastic, 0.065, 0.13, width * 0.58, px, 0.49, pocketZ, 0.025, null, 4);
    rbox(door, materials.aluminumTrim, 0.012, 0.011, width * 0.55, px - side * 0.035, 0.558, pocketZ, 0.005, null, 2);
  }

  // Chrome trim strip along the lower door.
  {
    const stripZ = zMid;
    const strip = rbox(
      door,
      materials.chrome,
      0.017,
      0.024,
      width - 0.16,
      side * (sideX(stripZ, 0.4) + 0.011 - hingeX),
      0.4,
      stripZ - hingeZ,
      0.007,
      null,
      3
    );
    strip.castShadow = true;
  }

  // Body-coloured exterior door handle.
  {
    const handleZ = isFront ? 0.175 : -0.035;
    const hy = 0.9;
    const outerX = side * (sideX(handleZ, hy) - hingeX);
    // Dark recess behind handle.
    rbox(door, materials.glossBlack, 0.012, 0.054, 0.238, outerX + side * 0.005, hy, handleZ - hingeZ, 0.012, null, 3);
    // Painted pull bar, standing proud of the door skin.
    const handle = rbox(door, materials.paintDouble, 0.034, 0.035, 0.214, outerX + side * 0.027, hy + 0.004, handleZ - hingeZ, 0.014, null, 5);
    addEdges(handle);
    // Fine dark shadow line beneath the grip.
    rbox(door, materials.glossBlack, 0.016, 0.011, 0.188, outerX + side * 0.026, hy - 0.018, handleZ - hingeZ, 0.005, null, 2);
    // Tiny chrome keyless touch strip.
    rbox(door, materials.chrome, 0.007, 0.011, 0.042, outerX + side * 0.046, hy + 0.007, (handleZ + 0.056) - hingeZ, 0.004, null, 2);
  }

  // Door seals along top and bottom edges.
  {
    const top = [];
    const bot = [];
    for (let i = 0; i <= 16; i++) {
      const z = lerp(zMin + 0.01, zMax - 0.01, i / 16);
      top.push(toLocal(side * (sideX(z, 1.036) + 0.001), 1.036, z));
      bot.push(toLocal(side * (sideX(z, 0.345) + 0.002), 0.345, z));
    }
    door.add(tubeFromPoints(top, 0.0055, materials.rubberTrim, { tubularSegments: 46, radialSegments: 6 }));
    door.add(tubeFromPoints(bot, 0.0055, materials.rubberTrim, { tubularSegments: 46, radialSegments: 6 }));
  }

  // Window frame and glass (moves with the door).
  {
    let framePts, glassPts;
    if (isFront) {
      framePts = [
        [0.915, 1.045],
        [0.145, 1.045],
        [0.075, 1.6],
        [0.3, 1.6],
      ];
      glassPts = [
        [0.888, 1.062],
        [0.16, 1.062],
        [0.092, 1.582],
        [0.315, 1.582],
      ];
    } else {
      framePts = [
        [0.07, 1.045],
        [-0.735, 1.045],
        [-0.73, 1.6],
        [-0.005, 1.6],
      ];
      glassPts = [
        [0.043, 1.062],
        [-0.71, 1.062],
        [-0.712, 1.582],
        [-0.025, 1.582],
      ];
    }
    const mapDoorGlass = (off) => (z, y) => {
      const x = side * (greenhouseX(z, y) + off - hingeX);
      return new THREE.Vector3(x, y, z - hingeZ);
    };
    const frame = new THREE.Mesh(
      surfaceFromShape(roundedPolygonShape(framePts, 0.018), mapDoorGlass(0.0035), {
        curveSegments: 5,
        subdivisions: 1,
      }),
      materials.glossBlack
    );
    door.add(frame);
    const glass = new THREE.Mesh(
      surfaceFromShape(roundedPolygonShape(glassPts, 0.02), mapDoorGlass(0.0105), {
        curveSegments: 5,
        subdivisions: 2,
      }),
      materials.glassSide
    );
    glass.renderOrder = 5;
    glass.name = isFront ? 'frontDoorGlass' : 'rearDoorGlass';
    door.add(glass);

    // Black inner frame weatherstrip around glass opening.
    const loop = roundedPolygonShape(framePts, 0.018).getPoints(16).map((p) => {
      const v = mapDoorGlass(0.006)(p.x, p.y);
      return new THREE.Vector3(v.x, v.y, v.z);
    });
    door.add(tubeFromPoints(loop, 0.009, materials.glossBlack, { closed: true, tubularSegments: 70, radialSegments: 6 }));
  }

  // Door-mounted mirror (front doors only).
  if (isFront) {
    door.add(buildMirror(materials, side, true, hingeX, hingeZ));
  }

  const openAngle = isFront ? 1.13 : 1.08;
  const openSign = isFront ? -side : side;

  return {
    group: door,
    side,
    isFront,
    hingeZ,
    basePos,
    explodeOffset: new THREE.Vector3(side * 0.24, 0, 0),
    openAngle,
    openSign,
    progress: 0,
    target: 0,
  };
}

// ---------------------------------------------------------------------------
// Fixed sill / underbody / shut lines
// ---------------------------------------------------------------------------

function buildFixedLower(materials, carRoot) {
  const g = new THREE.Group();
  g.name = 'lowerStructure';
  carRoot.add(g);

  // Central underbody tub between the axles.
  rbox(g, materials.matteBlack, 1.46, 0.1, 1.85, 0, 0.32, -0.005, 0.03, null, 3);

  for (const side of [-1, 1]) {
    // Matte rocker cladding.
    const rocker = rbox(g, materials.matteBlack, 0.066, 0.086, 1.77, side * 0.913, 0.314, 0.078, 0.022, null, 4);
    rocker.castShadow = true;
    rbox(g, materials.glossBlack, 0.016, 0.014, 1.68, side * 0.943, 0.362, 0.078, 0.006, null, 2);

    // Front lower corner cladding overlay on the fender/bumper.
    const claddingPts = [
      [1.94, 0.286],
      [2.2, 0.286],
      [2.27, 0.35],
      [2.1, 0.405],
      [1.98, 0.365],
    ];
    const cladding = new THREE.Mesh(
      surfaceFromShape(roundedPolygonShape(claddingPts, 0.02), (z, y) => {
        return new THREE.Vector3(side * (sideX(z, clamp(y, 0.29, 1.02)) + 0.009), y, z);
      }, { curveSegments: 5, subdivisions: 1 }),
      materials.matteBlack
    );
    g.add(cladding);

    // Vertical shut-line seals between fixed hull and doors.
    for (const zLine of [0.935, 0.0775, -0.7825]) {
      const pts = [];
      for (let i = 0; i <= 18; i++) {
        const y = lerp(0.345, 1.035, i / 18);
        pts.push([side * (sideX(zLine, y) - 0.004), y, zLine]);
      }
      g.add(tubeFromPoints(pts, 0.0056, materials.rubberTrim, { tubularSegments: 34, radialSegments: 6 }));
    }
  }
}

// ---------------------------------------------------------------------------
// Assemble the complete car
// ---------------------------------------------------------------------------

export function buildCar(materials) {
  const carRoot = new THREE.Group();
  carRoot.name = 'VALOIS_S7';

  // Fixed body shells.
  const frontHull = buildHullSection(DIM.zHullFrontStart, DIM.zFront, DIM.zAxleF, materials, true);
  const rearHull = buildHullSection(DIM.zRear, DIM.zHullRearStart, DIM.zAxleR, materials, false, true, 0.62);
  carRoot.add(frontHull, rearHull);
  for (const side of [-1, 1]) {
    addWheelHouse(carRoot, materials, side, DIM.zAxleF);
    addWheelHouse(carRoot, materials, side, DIM.zAxleR);
  }

  buildFixedLower(materials, carRoot);

  // Bonnet.
  const hoodGroup = buildHood(materials);
  carRoot.add(hoodGroup);

  // Greenhouse fixed parts + movable roof assembly.
  const { fixed: greenhouseFixed, roofGroup } = buildGreenhouse(materials);
  const hatchSurrounds = buildHatchSurrounds(materials);
  greenhouseFixed.add(hatchSurrounds);
  carRoot.add(greenhouseFixed);
  carRoot.add(roofGroup);

  // Interior.
  const interior = buildInterior(materials);
  carRoot.add(interior);

  // Doors — order: 0 FL (+X front), 1 FR (-X front), 2 RL (+X rear), 3 RR (-X rear)
  const doors = [];
  for (const isFront of [true, false]) {
    for (const side of [1, -1]) {
      doors.push(buildDoor(materials, side, isFront, carRoot));
    }
  }
  // Sort into FL, FR, RL, RR for predictable UI indexing.
  doors.sort((a, b) => {
    if (a.isFront !== b.isFront) return a.isFront ? -1 : 1;
    return b.side - a.side;
  });

  // Front fascia, rear fascia, hatch.
  const { clip: frontClip, headlights } = buildFrontClip(materials);
  carRoot.add(frontClip);
  const { clip: rearClip, taillights } = buildRearClip(materials);
  carRoot.add(rearClip);
  const hatch = buildHatch(materials, carRoot);
  const hatchBasePos = hatch.pivot.position.clone();

  // Wheels.
  const wheels = [];
  for (const [axleZ, steerable, isFront] of [
    [DIM.zAxleF, true, true],
    [DIM.zAxleR, false, false],
  ]) {
    for (const side of [1, -1]) {
      const corner = createWheelCorner(materials, side, steerable);
      const base = new THREE.Vector3(side * DIM.trackHalf, DIM.wheelCenterY, axleZ);
      corner.root.position.copy(base);
      corner.basePos = base;
      corner.axleZ = axleZ;
      corner.isFront = isFront;
      corner.explodeOffset = new THREE.Vector3(side * 0.14, 0, isFront ? 0.03 : -0.02);
      carRoot.add(corner.root);
      wheels.push(corner);
    }
  }

  // Interior fill light (cool, subtle) so the cabin reads through tinted glass.
  const cabinLight = new THREE.PointLight(0xd7e9ff, 5.4, 4.2, 1.35);
  cabinLight.position.set(0, 1.46, 0.05);
  carRoot.add(cabinLight);
  const cabinLightRear = new THREE.PointLight(0xffe0c2, 2.8, 3.0, 1.4);
  cabinLightRear.position.set(0, 1.4, -1.1);
  carRoot.add(cabinLightRear);

  // Batch static opaque meshes by material to keep draw calls low.
  mergeStaticMeshes(interior);
  mergeStaticMeshes(hoodGroup);
  mergeStaticMeshes(roofGroup);
  mergeStaticMeshes(greenhouseFixed);
  for (const d of doors) mergeStaticMeshes(d.group);
  mergeStaticMeshes(frontClip);
  mergeStaticMeshes(rearClip);
  mergeStaticMeshes(hatch.content);

  // Explode base positions for movable assemblies.
  const assemblies = {
    hood: { group: hoodGroup, base: new THREE.Vector3(), offset: new THREE.Vector3(0, 0.27, 0.05) },
    roof: { group: roofGroup, base: new THREE.Vector3(), offset: new THREE.Vector3(0, 0.26, 0) },
    frontClip: { group: frontClip, base: new THREE.Vector3(), offset: new THREE.Vector3(0, 0, 0.26) },
    rearClip: { group: rearClip, base: new THREE.Vector3(), offset: new THREE.Vector3(0, 0, -0.23) },
  };

  return {
    root: carRoot,
    doors,
    hatch: {
      pivot: hatch.pivot,
      basePos: hatchBasePos,
      explodeOffset: new THREE.Vector3(0, 0.15, -0.25),
      openAngle: 1.14,
      progress: 0,
      target: 0,
    },
    wheels,
    frontWheelStops: wheels.filter((w) => w.steerable),
    headlights,
    taillights,
    assemblies,
    materials,
  };
}
