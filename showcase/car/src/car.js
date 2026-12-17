import * as THREE from 'three';
import { buildInterior } from './interior.js';
import { buildCarBody } from './body.js';
import { SIDES } from './dims.js';

const Y_AXIS = new THREE.Vector3(0, 1, 0);

function buildStruts(root, body, materials) {
  const cylGeo = new THREE.CylinderGeometry(0.012, 0.012, 1, 12);
  cylGeo.translate(0, 0.5, 0);
  const capGeo = new THREE.SphereGeometry(0.021, 12, 8);
  return body.struts.map(({ bodyAnchor, hatchAnchorClosed }) => {
    const mesh = new THREE.Mesh(cylGeo, materials.chromeDark);
    mesh.frustumCulled = false;
    mesh.castShadow = false;
    root.add(mesh);
    const capA = new THREE.Mesh(capGeo, materials.plasticDark);
    const capB = new THREE.Mesh(capGeo, materials.plasticDark);
    capA.castShadow = false;
    capB.castShadow = false;
    root.add(capA, capB);
    const localAnchor = hatchAnchorClosed.clone().sub(body.hatchPivot);
    return { mesh, capA, capB, bodyAnchor, localAnchor };
  });
}

function makeGlowPools(root, textures) {
  const pools = [];
  for (const s of SIDES) {
    const mat = new THREE.MeshBasicMaterial({
      map: textures.glowWhite,
      color: 0xddeaff,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    });
    const pool = new THREE.Mesh(new THREE.PlaneGeometry(1.15, 2.1), mat);
    pool.rotation.x = -Math.PI / 2;
    pool.position.set(s * 0.6, 0.008, 2.72);
    pool.renderOrder = 3;
    root.add(pool);
    pools.push(pool);
  }
  return pools;
}

export function buildVehicle(materials, textures) {
  const root = new THREE.Group();
  root.name = 'aurelia-7';

  const interiorData = buildInterior(materials);
  root.add(interiorData.interior);

  const body = buildCarBody(materials, textures, interiorData);
  root.add(body.fixed, body.frontGroup, body.rearGroup, body.roofGroup, body.hoodGroup, body.hatch.pivot);
  for (const d of Object.values(body.doors)) root.add(d.pivot);

  const wheels = body.wheels;
  for (const w of wheels) root.add(w.root);

  // Hatch gas struts.
  const struts = buildStruts(root, body, materials);

  // Soft interior illumination so the cabin reads clearly through tinted glass. Downward spots
  // keep the warm light inside the cabin instead of grazing across the exterior hood.
  const cabinFront = new THREE.SpotLight(0xffead9, 2.4, 3.4, 0.85, 0.85, 1.8);
  cabinFront.position.set(0, 1.56, 0.35);
  cabinFront.target.position.set(0, 0.45, 0.35);
  const cabinRear = new THREE.SpotLight(0xffeadb, 1.7, 3.2, 0.85, 0.85, 1.8);
  cabinRear.position.set(0, 1.55, -1.1);
  cabinRear.target.position.set(0, 0.45, -1.1);
  root.add(cabinFront, cabinFront.target, cabinRear, cabinRear.target);

  // Headlight spotlights (children of the front fascia assembly).
  const spots = [];
  for (const s of SIDES) {
    const spot = new THREE.SpotLight(0xe7f2ff, 0, 18, 0.36, 0.92, 2.0);
    spot.position.set(s * 0.6, 0.88, 2.58);
    spot.target.position.set(s * 0.9, 0.02, 9.8);
    body.frontGroup.add(spot, spot.target);
    spots.push(spot);
  }

  // Headlight spill pools on the turntable.
  const floorPools = makeGlowPools(root, textures);

  // Red trailing glow.
  const tailLight = new THREE.PointLight(0xff1a1a, 0, 4.0, 2);
  tailLight.position.set(0, 1.2, -2.95);
  body.hatch.content.add(tailLight);

  const tmpDir = new THREE.Vector3();
  function updateStruts(hatchAngle, exploded = 0) {
    const visible = exploded < 0.02;
    for (const st of struts) {
      st.mesh.visible = visible;
      st.capA.visible = visible;
      st.capB.visible = visible;
      if (!visible) continue;
      // Rotate the hatch-side anchor around the current pivot.
      const ca = Math.cos(hatchAngle);
      const sa = Math.sin(hatchAngle);
      const la = st.localAnchor;
      const ry = la.y * ca - la.z * sa;
      const rz = la.y * sa + la.z * ca;
      const b = new THREE.Vector3(
        body.hatch.pivot.position.x + la.x,
        body.hatch.pivot.position.y + ry,
        body.hatch.pivot.position.z + rz,
      );
      const a = st.bodyAnchor;
      tmpDir.copy(b).sub(a);
      const len = tmpDir.length();
      st.mesh.position.copy(a);
      st.mesh.quaternion.setFromUnitVectors(Y_AXIS, tmpDir.normalize());
      st.mesh.scale.set(1, len, 1);
      st.capA.position.copy(a);
      st.capB.position.copy(b);
    }
  }

  updateStruts(0, 0);

  return {
    root,
    interior: interiorData.interior,
    roofLiner: interiorData.roofLiner,
    body,
    wheels,
    struts,
    spots,
    floorPools,
    cabinLights: [cabinFront, cabinRear],
    tailLight,
    updateStruts,
  };
}
