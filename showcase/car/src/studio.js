import * as THREE from 'three';
import { makePlinthTexture, makeContactShadowTexture } from './textures.js';
import { DIM } from './car/dimensions.js';

/** Builds an HDR-like studio lighting environment for paint, glass and chrome reflections. */
function buildEnvironmentMap(renderer) {
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x8f9499);

  // Neutral cyclorama room — mid-grey so long softbox highlights read clearly.
  const room = new THREE.Mesh(
    new THREE.BoxGeometry(30, 18, 30),
    new THREE.MeshBasicMaterial({ color: 0x999ea3, side: THREE.BackSide })
  );
  room.position.y = 4;
  envScene.add(room);

  const envFloor = new THREE.Mesh(
    new THREE.PlaneGeometry(30, 30),
    new THREE.MeshBasicMaterial({ color: 0x868b90, side: THREE.DoubleSide })
  );
  envFloor.rotation.x = -Math.PI / 2;
  envFloor.position.y = -2.2;
  envScene.add(envFloor);

  const panel = (w, h, colorRGB, pos, rot) => {
    const mat = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide });
    mat.color.setRGB(colorRGB[0], colorRGB[1], colorRGB[2]);
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
    m.position.set(...pos);
    if (rot) m.rotation.set(...rot);
    envScene.add(m);
    return m;
  };

  // Ceiling wash and long studio strips.
  panel(14, 14, [0.82, 0.84, 0.87], [0, 9.2, 0], [Math.PI / 2, 0, 0]);
  panel(8.5, 2.3, [9.0, 9.05, 9.4], [0, 8.8, 0.2], [Math.PI / 2, 0, 0]);
  panel(0.75, 8.8, [14, 14, 14.8], [-3.5, 8.5, 0.4], [Math.PI / 2, 0, 0]);
  panel(0.75, 8.8, [8.5, 8.8, 9.2], [3.5, 8.5, 0.2], [Math.PI / 2, 0, 0]);

  // Front and rear softboxes.
  panel(8.4, 2.2, [7.6, 7.2, 6.5], [0, 3.6, 13.5], [0.15, 0, 0]);
  panel(7.2, 1.8, [4.6, 4.8, 5.1], [0, 4.0, -13.5], [-0.12, 0, 0]);

  // Side walls — broad windows of soft light, with thin vertical highlights.
  panel(7.8, 3.4, [5.8, 6.4, 7.0], [-13.5, 4.0, 0.2], [0, Math.PI / 2, 0]);
  panel(7.8, 3.4, [4.7, 5.0, 5.4], [13.5, 4.0, 0.0], [0, Math.PI / 2, 0]);
  panel(0.45, 7.2, [12, 13, 14], [-13.2, 4.4, 2.8], [0, Math.PI / 2, 0]);
  panel(0.35, 6.2, [8.0, 8.5, 9.0], [13.2, 4.4, -2.6], [0, Math.PI / 2, 0]);

  // Low horizon bounce cards.
  panel(11, 1.1, [2.0, 2.05, 2.15], [0, 0.6, 13.7], [0, 0, 0]);
  panel(11, 1.1, [1.6, 1.65, 1.7], [0, 0.6, -13.7], [0, 0, 0]);

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const rt = pmrem.fromScene(envScene, 0.035, 0.1, 80);
  pmrem.dispose();
  envScene.traverse((o) => {
    if (o.isMesh) {
      o.geometry.dispose();
      o.material.dispose();
    }
  });
  return rt.texture;
}

/**
 * Sets up the minimal studio: polished floor, curved cyclorama, circular plinth,
 * physical environment reflections and direct lighting.
 */
export function createStudio(renderer, scene) {
  scene.background = new THREE.Color(0xdfe2e4);
  scene.fog = new THREE.Fog(0xe3e5e6, 21, 42);

  const envTexture = buildEnvironmentMap(renderer);
  scene.environment = envTexture;
  scene.environmentIntensity = 1.0;

  // Polished neutral studio floor.
  const floorMat = new THREE.MeshPhysicalMaterial({
    color: 0xd6d9db,
    metalness: 0.06,
    roughness: 0.34,
    clearcoat: 0.42,
    clearcoatRoughness: 0.26,
    envMapIntensity: 0.62,
  });
  const floor = new THREE.Mesh(new THREE.CircleGeometry(11.9, 128), floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = 0;
  floor.receiveShadow = true;
  floor.name = 'studioFloor';
  scene.add(floor);

  // Seamless curved cyclorama cove.
  {
    const profile = [];
    const r0 = 11.8;
    const coveR = 4.2;
    profile.push(new THREE.Vector2(r0, -0.003));
    for (let i = 0; i <= 24; i++) {
      const t = (i / 24) * (Math.PI / 2);
      profile.push(new THREE.Vector2(r0 + coveR * (1 - Math.cos(t)), coveR * Math.sin(t) - 0.003));
    }
    profile.push(new THREE.Vector2(r0 + coveR, 16));
    const coveGeo = new THREE.LatheGeometry(profile, 128);
    // Vertical gradient: floor edge slightly darker than top.
    const pos = coveGeo.attributes.position;
    const colors = new Float32Array(pos.count * 3);
    const cLow = new THREE.Color(0xd4d7d9);
    const cMid = new THREE.Color(0xe0e2e4);
    const cTop = new THREE.Color(0xeceeef);
    const tmp = new THREE.Color();
    for (let i = 0; i < pos.count; i++) {
      const y = pos.getY(i);
      const t = THREE.MathUtils.clamp(y / 14, 0, 1);
      if (t < 0.35) tmp.copy(cLow).lerp(cMid, t / 0.35);
      else tmp.copy(cMid).lerp(cTop, (t - 0.35) / 0.65);
      colors[i * 3] = tmp.r;
      colors[i * 3 + 1] = tmp.g;
      colors[i * 3 + 2] = tmp.b;
    }
    coveGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    const coveMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.78,
      metalness: 0.0,
      side: THREE.DoubleSide,
      envMapIntensity: 0.35,
    });
    const cove = new THREE.Mesh(coveGeo, coveMat);
    cove.name = 'studioCyclorama';
    cove.receiveShadow = true;
    scene.add(cove);
  }

  // Showroom plinth, flush with the floor and only 18 mm tall.
  const plinth = new THREE.Group();
  plinth.name = 'showroomPlinth';
  scene.add(plinth);
  {
    const h = DIM.plinthHeight;
    const topMat = new THREE.MeshPhysicalMaterial({
      map: makePlinthTexture(),
      color: 0xffffff,
      metalness: 0.12,
      roughness: 0.38,
      clearcoat: 0.36,
      clearcoatRoughness: 0.22,
      envMapIntensity: 0.65,
    });
    const edgeMat = new THREE.MeshStandardMaterial({
      color: 0x858b90,
      metalness: 0.88,
      roughness: 0.3,
      envMapIntensity: 1.0,
    });
    const discGeo = new THREE.CylinderGeometry(3.32, 3.35, h, 128, 1, false);
    const disc = new THREE.Mesh(discGeo, [edgeMat, topMat, edgeMat]);
    disc.position.y = h / 2;
    disc.receiveShadow = true;
    plinth.add(disc);

    // Fine machined rim.
    const rim = new THREE.Mesh(new THREE.TorusGeometry(3.322, 0.012, 12, 160), edgeMat);
    rim.rotation.x = Math.PI / 2;
    rim.position.y = h + 0.001;
    rim.castShadow = false;
    plinth.add(rim);

    // Inner hairline accent circle.
    const innerRing = new THREE.Mesh(
      new THREE.TorusGeometry(2.98, 0.005, 8, 144),
      new THREE.MeshStandardMaterial({
        color: 0x8f959a,
        metalness: 0.8,
        roughness: 0.34,
        envMapIntensity: 0.9,
      })
    );
    innerRing.rotation.x = Math.PI / 2;
    innerRing.position.y = h + 0.0022;
    plinth.add(innerRing);
  }

  // Soft contact shadow plane parented to the rotating car.
  const contactShadowTexture = makeContactShadowTexture();
  const contactShadow = new THREE.Mesh(
    new THREE.PlaneGeometry(3.55, 5.75),
    new THREE.MeshBasicMaterial({
      map: contactShadowTexture,
      transparent: true,
      opacity: 0.56,
      depthWrite: false,
      color: 0x000000,
    })
  );
  contactShadow.rotation.x = -Math.PI / 2;
  contactShadow.position.y = 0.004;
  contactShadow.renderOrder = 1;
  contactShadow.name = 'contactShadow';

  // -------------------------------------------------------------------------
  // Direct lighting
  // -------------------------------------------------------------------------
  const hemi = new THREE.HemisphereLight(0xffffff, 0x8f959b, 0.42);
  scene.add(hemi);

  const key = new THREE.DirectionalLight(0xfff8f0, 2.15);
  key.position.set(4.6, 7.4, 4.2);
  key.target.position.set(0, 0.8, 0.1);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.camera.left = -4.2;
  key.shadow.camera.right = 4.2;
  key.shadow.camera.top = 4.6;
  key.shadow.camera.bottom = -4.6;
  key.shadow.camera.near = 0.5;
  key.shadow.camera.far = 22;
  key.shadow.bias = -0.00035;
  key.shadow.normalBias = 0.03;
  key.shadow.radius = 3;
  scene.add(key, key.target);

  const rim = new THREE.DirectionalLight(0xffffff, 1.25);
  rim.position.set(-2.6, 5.0, -6.2);
  scene.add(rim);

  const topSpot = new THREE.SpotLight(0xffffff, 65, 20, 0.56, 0.9, 2);
  topSpot.position.set(0.6, 7.2, -0.8);
  topSpot.target.position.set(0, 0.7, 0);
  scene.add(topSpot, topSpot.target);

  return {
    envTexture,
    floor,
    plinth,
    contactShadow,
    lights: { hemi, key, rim, topSpot },
  };
}
