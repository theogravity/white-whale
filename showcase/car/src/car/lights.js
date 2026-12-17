import * as THREE from 'three';
import {
  extrudeFacing,
  ribbonPolygon,
  roundedPolygonShape,
  surfaceFromShape,
} from '../utils.js';
import { sideX } from './dimensions.js';

function scalePoints(points, k, cx, cy) {
  return points.map(([x, y]) => [cx + (x - cx) * k, cy + (y - cy) * k]);
}

function mirrorPoints(points, side) {
  return points.map(([x, y]) => [x * side, y]);
}

/**
 * Slim angular LED headlight:
 * gloss housing, satin reflector bed, twin projectors, signature DRL brow, clear cover and bloom sprite.
 */
export function createHeadlight(materials, side) {
  const group = new THREE.Group();
  const whiteGlowMat = materials.whiteGlow.clone();
  const drlMat = materials.drl.clone();
  const projectorMat = materials.projector.clone();
  const lensMat = materials.lensClear.clone();

  group.position.set(side * 0.606, 0.86, 2.304);
  group.rotation.y = side * 0.085;
  group.scale.setScalar(1.07);

  const rawOutline = [
    [-0.158, -0.036],
    [0.13, -0.048],
    [0.176, -0.01],
    [0.108, 0.044],
    [-0.154, 0.026],
  ];
  const outline = mirrorPoints(rawOutline, side);
  const coverOutline = mirrorPoints(
    [
      [-0.17, -0.041],
      [0.146, -0.055],
      [0.194, -0.012],
      [0.118, 0.053],
      [-0.168, 0.032],
    ],
    side
  );
  const bedOutline = mirrorPoints(scalePoints(rawOutline, 0.87, -0.02, 0.0), side);

  const housing = extrudeFacing(outline, 0.05, materials.glossBlack, {
    radius: 0.018,
    bevelSize: 0.006,
    bevelThickness: 0.006,
    bevelSegments: 3,
  });
  housing.position.z = 0.0;
  housing.castShadow = true;
  group.add(housing);

  const bed = extrudeFacing(bedOutline, 0.006, materials.satinSilver, {
    radius: 0.016,
    bevelSize: 0.002,
    bevelThickness: 0.002,
    bevelSegments: 1,
  });
  bed.position.z = 0.053;
  group.add(bed);

  // Dark inner bezel insert for depth behind the projectors.
  const darkBed = extrudeFacing(
    mirrorPoints(scalePoints(rawOutline, 0.58, -0.02, -0.004), side),
    0.004,
    materials.gunmetal,
    { radius: 0.016, bevelSize: 0.002, bevelThickness: 0.002, bevelSegments: 1 }
  );
  darkBed.position.z = 0.06;
  group.add(darkBed);

  // Projector modules — chrome barrel + luminous lens.
  const projectorX = [-0.066, 0.034];
  projectorX.forEach((px, i) => {
    const x = px * side;
    const y = i === 0 ? -0.004 : -0.009;
    const barrel = new THREE.Mesh(
      new THREE.CylinderGeometry(0.031, 0.034, 0.026, 32),
      materials.chrome
    );
    barrel.rotation.x = Math.PI / 2;
    barrel.position.set(x, y, 0.067);
    group.add(barrel);

    const innerRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.029, 0.0045, 10, 32),
      materials.glossBlack
    );
    innerRing.position.set(x, y, 0.081);
    group.add(innerRing);

    const lens = new THREE.Mesh(
      new THREE.SphereGeometry(0.0215, 24, 16, 0, Math.PI * 2, 0, Math.PI * 0.55),
      projectorMat
    );
    lens.rotation.x = Math.PI / 2;
    lens.scale.set(1, 0.45, 1);
    lens.position.set(x, y, 0.071);
    group.add(lens);
  });

  // Signature DRL brow, hooking down at the outer corner.
  const drlPoints = mirrorPoints(
    ribbonPolygon(
      [
        [-0.136, 0.018],
        [0.04, 0.016],
        [0.134, 0.009],
        [0.166, -0.031],
      ],
      0.0115
    ),
    side
  );
  const drl = extrudeFacing(drlPoints, 0.006, drlMat, {
    radius: 0.004,
    bevelSize: 0.0018,
    bevelThickness: 0.002,
    bevelSegments: 2,
  });
  drl.position.z = 0.061;
  group.add(drl);

  // Thin secondary running light above the main brow for internal richness.
  const drl2Points = mirrorPoints(
    ribbonPolygon(
      [
        [-0.122, -0.03],
        [-0.022, -0.021],
        [0.062, -0.011],
      ],
      0.0065
    ),
    side
  );
  const drl2 = extrudeFacing(drl2Points, 0.004, drlMat, {
    radius: 0.003,
    bevelSize: 0.0012,
    bevelThickness: 0.0012,
    bevelSegments: 1,
  });
  drl2.position.z = 0.061;
  group.add(drl2);

  // Tiny amber corner marker inside the housing.
  const markerPoints = mirrorPoints(
    ribbonPolygon(
      [
        [0.092, -0.034],
        [0.135, -0.03],
      ],
      0.008
    ),
    side
  );
  const marker = extrudeFacing(markerPoints, 0.004, materials.amberLed, {
    radius: 0.002,
    bevelSize: 0.001,
    bevelThickness: 0.001,
    bevelSegments: 1,
  });
  marker.position.z = 0.059;
  group.add(marker);

  // Clear polycarbonate cover.
  const cover = extrudeFacing(coverOutline, 0.014, lensMat, {
    radius: 0.02,
    bevelSize: 0.005,
    bevelThickness: 0.005,
    bevelSegments: 3,
  });
  cover.position.z = 0.064;
  cover.renderOrder = 8;
  group.add(cover);

  // Bloom sprite.
  const glow = new THREE.Sprite(whiteGlowMat);
  glow.position.set(-0.01 * side, -0.005, 0.13);
  glow.scale.set(0.72, 0.38, 1);
  glow.renderOrder = 12;
  group.add(glow);

  // Real spotlight pool on the studio floor.
  const spot = new THREE.SpotLight(0xe4f1ff, 0, 16, 0.42, 0.88, 2);
  spot.position.set(0, 0, 0.11);
  const target = new THREE.Object3D();
  target.position.set(0, -0.7, 7.0);
  group.add(target);
  group.add(spot);
  spot.target = target;

  group.userData = {
    drlMat,
    projectorMat,
    glowMat: whiteGlowMat,
    spotlight: spot,
    side,
  };
  return group;
}

/** Amber LED strip and clear lens wrapping the front corner behind the headlight. */
export function createSideLightWing(materials, side) {
  const g = new THREE.Group();
  const map = (off, a, b) => {
    const z = a;
    const y = b;
    return new THREE.Vector3(side * (sideX(z, y) + off), y, z);
  };
  const outlinePts = [
    [2.045, 0.862],
    [2.2, 0.85],
    [2.275, 0.878],
    [2.238, 0.9],
    [2.075, 0.887],
  ];
  const housing = new THREE.Mesh(
    surfaceFromShape(roundedPolygonShape(outlinePts, 0.014), (a, b) => map(0.007, a, b), {
      curveSegments: 10,
      subdivisions: 1,
    }),
    materials.glossBlack
  );
  g.add(housing);

  const lens = new THREE.Mesh(
    surfaceFromShape(roundedPolygonShape(scalePoints(outlinePts, 0.86, 2.16, 0.875), 0.012), (a, b) => map(0.013, a, b), {
      curveSegments: 10,
      subdivisions: 1,
    }),
    materials.lensAmber.clone()
  );
  lens.renderOrder = 7;
  g.add(lens);

  const ledShape = roundedPolygonShape(
    ribbonPolygon(
      [
        [2.07, 0.879],
        [2.18, 0.873],
        [2.248, 0.886],
      ],
      0.008
    ),
    0.002
  );
  const led = new THREE.Mesh(
    surfaceFromShape(ledShape, (a, b) => map(0.017, a, b), { curveSegments: 6, subdivisions: 1 }),
    materials.amberLed.clone()
  );
  g.add(led);
  return g;
}

/**
 * Tall rear combination lamp: a rear-face blade plus a wrapping quarter-panel blade.
 */
export function createTaillight(materials, side) {
  const group = new THREE.Group();
  const ledMat = materials.tailLed.clone();
  const dimMat = materials.tailLedDim.clone();
  const redGlowMat = materials.redGlow.clone();
  const lensMat = materials.lensRed.clone();

  const rearOutlineRaw = [
    [0.575, 0.8],
    [0.766, 0.795],
    [0.786, 0.965],
    [0.748, 1.08],
    [0.65, 1.105],
    [0.565, 1.048],
    [0.552, 0.925],
  ];
  const rearOutline = mirrorPoints(rearOutlineRaw, side);
  const centerX = side * 0.665;
  const centerY = 0.955;
  const bedOutline = rearOutline.map(([x, y]) => [centerX + (x - centerX) * 0.84, centerY + (y - centerY) * 0.86]);

  const housing = extrudeFacing(rearOutline, 0.036, materials.glossBlack, {
    radius: 0.022,
    bevelSize: 0.007,
    bevelThickness: 0.006,
    bevelSegments: 3,
    facing: -1,
  });
  housing.position.z = -2.32;
  housing.castShadow = true;
  group.add(housing);

  const bed = extrudeFacing(bedOutline, 0.005, materials.gunmetal, {
    radius: 0.02,
    bevelSize: 0.002,
    bevelThickness: 0.002,
    bevelSegments: 1,
    facing: -1,
  });
  bed.position.z = -2.352;
  group.add(bed);

  const ledDefs = [
    {
      pts: [
        [side * 0.672, 0.842],
        [side * 0.68, 0.925],
        [side * 0.664, 1.0],
        [side * 0.652, 1.056],
      ],
      width: 0.018,
      mat: ledMat,
    },
    {
      pts: [
        [side * 0.638, 1.062],
        [side * 0.695, 1.052],
        [side * 0.738, 1.026],
      ],
      width: 0.012,
      mat: ledMat,
    },
    {
      pts: [
        [side * 0.735, 0.838],
        [side * 0.748, 0.93],
      ],
      width: 0.014,
      mat: dimMat,
    },
    {
      pts: [
        [side * 0.598, 0.846],
        [side * 0.61, 0.92],
      ],
      width: 0.009,
      mat: dimMat,
    },
  ];
  for (const def of ledDefs) {
    const strip = extrudeFacing(ribbonPolygon(def.pts, def.width), 0.005, def.mat, {
      radius: 0.003,
      bevelSize: 0.0015,
      bevelThickness: 0.0015,
      bevelSegments: 2,
      facing: -1,
    });
    strip.position.z = -2.354;
    group.add(strip);
  }

  const cover = extrudeFacing(
    rearOutline.map(([x, y]) => [centerX + (x - centerX) * 1.03, centerY + (y - centerY) * 1.03]),
    0.013,
    lensMat,
    {
      radius: 0.024,
      bevelSize: 0.004,
      bevelThickness: 0.004,
      bevelSegments: 3,
      facing: -1,
    }
  );
  cover.position.z = -2.351;
  cover.renderOrder = 9;
  group.add(cover);

  // ---------- Quarter-panel wrap-around blade -----------------------------
  // Shape coordinates are (z, y); mapped onto the curved rear quarter surface.
  const clampY = (y) => Math.min(1.038, y);
  const sideMap = (off, a, b) => {
    const z = Math.max(-2.335, Math.min(-2.02, a));
    const yy = clampY(b);
    return new THREE.Vector3(side * (sideX(z, yy) + off), b, a);
  };
  const wrapPts = [
    [-2.335, 0.802],
    [-2.17, 0.832],
    [-2.065, 0.895],
    [-2.075, 0.955],
    [-2.185, 1.02],
    [-2.335, 1.078],
  ];
  const wrapHousingPts = scalePoints(wrapPts, 1.055, -2.2, 0.93);
  const wrapHousing = new THREE.Mesh(
    surfaceFromShape(roundedPolygonShape(wrapHousingPts, 0.024), (a, b) => sideMap(0.006, a, b), {
      curveSegments: 14,
      subdivisions: 2,
    }),
    materials.glossBlack
  );
  group.add(wrapHousing);

  const wrapBed = new THREE.Mesh(
    surfaceFromShape(roundedPolygonShape(scalePoints(wrapPts, 0.87, -2.2, 0.93), 0.02), (a, b) => sideMap(0.011, a, b), {
      curveSegments: 14,
      subdivisions: 2,
    }),
    materials.gunmetal
  );
  group.add(wrapBed);

  const wrapLed1 = new THREE.Mesh(
    surfaceFromShape(
      roundedPolygonShape(
        ribbonPolygon(
          [
            [-2.3, 0.845],
            [-2.2, 0.87],
            [-2.115, 0.925],
          ],
          0.017
        ),
        0.004
      ),
      (a, b) => sideMap(0.019, a, b),
      { curveSegments: 10, subdivisions: 2 }
    ),
    ledMat
  );
  group.add(wrapLed1);

  const wrapLed2 = new THREE.Mesh(
    surfaceFromShape(
      roundedPolygonShape(
        ribbonPolygon(
          [
            [-2.3, 0.935],
            [-2.235, 0.962],
            [-2.17, 0.992],
          ],
          0.012
        ),
        0.004
      ),
      (a, b) => sideMap(0.019, a, b),
      { curveSegments: 10, subdivisions: 2 }
    ),
    dimMat
  );
  group.add(wrapLed2);

  const wrapLens = new THREE.Mesh(
    surfaceFromShape(roundedPolygonShape(wrapPts, 0.024), (a, b) => sideMap(0.015, a, b), {
      curveSegments: 14,
      subdivisions: 2,
    }),
    lensMat
  );
  wrapLens.renderOrder = 9;
  group.add(wrapLens);

  // Glow sprites and local red spill light.
  const glowRear = new THREE.Sprite(redGlowMat);
  glowRear.position.set(side * 0.665, 0.95, -2.405);
  glowRear.scale.set(0.46, 0.4, 1);
  glowRear.renderOrder = 12;
  group.add(glowRear);

  const glowSide = new THREE.Sprite(redGlowMat);
  glowSide.position.set(side * 0.89, 0.94, -2.22);
  glowSide.scale.set(0.34, 0.42, 1);
  glowSide.renderOrder = 12;
  group.add(glowSide);

  const spill = new THREE.PointLight(0xff3218, 0, 3.8, 1.8);
  spill.position.set(side * 0.66, 0.94, -2.5);
  group.add(spill);

  group.userData = {
    ledMat,
    dimMat,
    glowMat: redGlowMat,
    spill,
    side,
  };
  return group;
}
