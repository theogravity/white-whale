import * as THREE from 'three';
import { ribbonPolygon, roundedPolygonShape } from '../utils.js';

/**
 * Abstract Valois crest: a beveled shield ring with a double chevron.
 * Local XY plane, facing +Z. Size ≈ 0.1m × 0.12m at scale 1.
 */
export function createCrest(materials, scale = 1) {
  const g = new THREE.Group();
  const outerPts = [
    [-0.044, 0.048],
    [0, 0.066],
    [0.044, 0.048],
    [0.046, -0.012],
    [0.028, -0.05],
    [0, -0.068],
    [-0.028, -0.05],
    [-0.046, -0.012],
  ];
  const outerShape = roundedPolygonShape(outerPts, 0.012);
  const holePts = outerPts.map(([x, y]) => [x * 0.72, y * 0.72]);
  const hole = new THREE.Path();
  const hp = roundedPolygonShape(holePts, 0.01).getPoints(12);
  hole.moveTo(hp[0].x, hp[0].y);
  for (let i = 1; i < hp.length; i++) hole.lineTo(hp[i].x, hp[i].y);
  hole.closePath();
  outerShape.holes.push(hole);

  const frameGeo = new THREE.ExtrudeGeometry(outerShape, {
    depth: 0.012,
    bevelEnabled: true,
    bevelSize: 0.004,
    bevelThickness: 0.004,
    bevelSegments: 3,
    curveSegments: 10,
  });
  const frame = new THREE.Mesh(frameGeo, materials.chrome);
  frame.castShadow = true;
  g.add(frame);

  const backing = new THREE.Mesh(new THREE.ShapeGeometry(outerShape, 10), materials.glossBlack);
  backing.position.z = 0.007;
  g.add(backing);

  const vShape = ribbonPolygon(
    [
      [-0.026, 0.026],
      [-0.002, -0.024],
      [0.026, 0.026],
    ],
    0.012
  );
  const vGeo = new THREE.ExtrudeGeometry(roundedPolygonShape(vShape, 0.002), {
    depth: 0.01,
    bevelEnabled: true,
    bevelSize: 0.002,
    bevelThickness: 0.002,
    bevelSegments: 2,
  });
  const vMesh = new THREE.Mesh(vGeo, materials.chrome);
  vMesh.position.z = 0.012;
  g.add(vMesh);

  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.009, 16, 12), materials.chrome);
  dot.position.set(0, 0.04, 0.022);
  dot.scale.z = 0.6;
  g.add(dot);

  g.scale.setScalar(scale);
  return g;
}
