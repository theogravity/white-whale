import * as THREE from 'three';
import { RectAreaLightUniformsLib } from 'three/addons/lights/RectAreaLightUniformsLib.js';
import { CAR } from './dims.js';
import { contactShadowTexture, mesh } from './utils.js';

function addEnvPanel(scene, w, h, rgb, pos, rot) {
  const mat = new THREE.MeshBasicMaterial({
    color: new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2]),
    side: THREE.DoubleSide,
    toneMapped: false,
  });
  const p = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
  p.position.set(pos[0], pos[1], pos[2]);
  if (rot) p.rotation.set(rot[0], rot[1], rot[2]);
  scene.add(p);
  return p;
}

/** Hand-built HDR softbox studio used to compute reflections. */
function buildEnvironment(renderer) {
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color().setRGB(0.12, 0.13, 0.15);

  // Dark studio floor so the lower half of the car reflects a grounded tone.
  addEnvPanel(envScene, 80, 80, [0.035, 0.035, 0.038], [0, -0.6, 0], [-Math.PI / 2, 0, 0]);

  // Overhead bank: wide soft source plus sculpted strips. All peaks stay in a controlled HDR range
  // so grazing Fresnel reflections read as bright silver rather than clipped white.
  addEnvPanel(envScene, 17, 9, [1.1, 1.12, 1.18], [0, 7.4, 0], [Math.PI / 2, 0, 0]);
  addEnvPanel(envScene, 1.5, 12, [1.58, 1.62, 1.72], [-3.1, 7.0, 0], [Math.PI / 2, 0, 0]);
  addEnvPanel(envScene, 1.5, 12, [1.58, 1.62, 1.72], [3.1, 7.0, 0], [Math.PI / 2, 0, 0]);
  addEnvPanel(envScene, 10, 1.0, [1.34, 1.38, 1.46], [0, 6.9, 5.2], [Math.PI / 2, 0, 0]);
  addEnvPanel(envScene, 10, 1.0, [1.34, 1.38, 1.46], [0, 6.9, -5.2], [Math.PI / 2, 0, 0]);

  // Side softboxes — broad fill and crisp vertical strips (classic automotive light signature).
  addEnvPanel(envScene, 9, 5.2, [1.3, 1.34, 1.43], [8.2, 3.5, 0], [0, -Math.PI / 2, 0]);
  addEnvPanel(envScene, 9, 5.2, [1.3, 1.34, 1.43], [-8.2, 3.5, 0], [0, Math.PI / 2, 0]);
  addEnvPanel(envScene, 0.9, 6.2, [1.85, 1.9, 2.0], [7.9, 3.7, 1.6], [0, -Math.PI / 2, 0]);
  addEnvPanel(envScene, 0.9, 6.2, [1.85, 1.9, 2.0], [-7.9, 3.7, -0.8], [0, Math.PI / 2, 0]);
  addEnvPanel(envScene, 4.2, 0.7, [1.72, 1.76, 1.84], [7.8, 5.85, -0.4], [0, -Math.PI / 2, 0]);
  addEnvPanel(envScene, 4.2, 0.7, [1.72, 1.76, 1.84], [-7.8, 5.85, 0.6], [0, Math.PI / 2, 0]);

  // Front / rear cyclorama lights (slightly warm at the rear for richer paint transition).
  addEnvPanel(envScene, 8.5, 5.5, [1.45, 1.5, 1.58], [0, 3.6, 9.8], [0, Math.PI, 0]);
  addEnvPanel(envScene, 8.5, 5.5, [1.42, 1.33, 1.23], [0, 3.5, -9.8], [0, 0, 0]);
  addEnvPanel(envScene, 1.2, 5.0, [1.75, 1.8, 1.9], [6.1, 3.3, 8.6], [0, -Math.PI * 0.72, 0]);
  addEnvPanel(envScene, 1.2, 5.0, [1.7, 1.56, 1.38], [-6.1, 3.3, -8.6], [0, Math.PI * 0.72, 0]);

  // Warm and cool kicker panels.
  addEnvPanel(envScene, 2.4, 4.6, [1.58, 1.38, 1.08], [8.0, 2.4, 5.6], [0, -Math.PI * 0.8, 0]);
  addEnvPanel(envScene, 2.4, 4.6, [1.08, 1.3, 1.72], [-8.0, 2.4, -5.6], [0, Math.PI * 0.8, 0]);

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const envRT = pmrem.fromScene(envScene, 0.035, 0.1, 100);
  envScene.traverse((o) => {
    if (o.isMesh) {
      o.geometry.dispose();
      o.material.dispose();
    }
  });
  pmrem.dispose();
  return envRT.texture;
}

export function createStudio(renderer, scene, materials, textures) {
  RectAreaLightUniformsLib.init();

  // Image-based lighting.
  scene.environment = buildEnvironment(renderer);
  scene.environmentIntensity = 1.0;

  // Seamless neutral cyclorama dome.
  const domeMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    uniforms: {
      cTop: { value: new THREE.Color(0xd4d2cd) },
      cHorizon: { value: new THREE.Color(0xb2b1ad) },
      cBottom: { value: new THREE.Color(0x9c9b98) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec3 vDir;
      uniform vec3 cTop;
      uniform vec3 cHorizon;
      uniform vec3 cBottom;
      void main() {
        float h = normalize(vDir).y;
        vec3 col = mix(cHorizon, cTop, smoothstep(0.0, 0.62, h));
        col = mix(col, cBottom, smoothstep(0.0, -0.42, h));
        gl_FragColor = vec4(col, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  });
  const dome = new THREE.Mesh(new THREE.SphereGeometry(70, 40, 24), domeMat);
  dome.frustumCulled = false;
  dome.renderOrder = -10;
  scene.add(dome);

  scene.fog = new THREE.Fog(0xb2b1ad, 18, 46);

  // Main studio floor.
  const floorGeo = new THREE.CircleGeometry(34, 96);
  floorGeo.rotateX(-Math.PI / 2);
  const floor = new THREE.Mesh(floorGeo, materials.studioFloor);
  floor.receiveShadow = true;
  floor.name = 'studio-floor';
  scene.add(floor);

  // Soft ambient and directional studio lighting.
  const hemi = new THREE.HemisphereLight(0xfffbf3, 0x898783, 0.45);
  scene.add(hemi);

  const key = new THREE.DirectionalLight(0xfff7ec, 1.0);
  key.position.set(5.6, 9.6, 6.4);
  key.target.position.set(0, 0.7, 0);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.camera.left = -5.2;
  key.shadow.camera.right = 5.2;
  key.shadow.camera.top = 5.2;
  key.shadow.camera.bottom = -5.2;
  key.shadow.camera.near = 1;
  key.shadow.camera.far = 26;
  key.shadow.bias = -0.00035;
  key.shadow.normalBias = 0.028;
  key.shadow.radius = 3.5;
  scene.add(key, key.target);

  const fill = new THREE.DirectionalLight(0xe3edff, 0.35);
  fill.position.set(-6.5, 5.6, 3.8);
  fill.target.position.set(0, 0.7, 0);
  scene.add(fill, fill.target);

  // Zero intensity: this rear-above direction reflects into the hood at the eye-level front view
  // and washes out its creases. Rear surfaces are carried by the warm rear cyc panel instead.
  const rim = new THREE.DirectionalLight(0xffffff, 0);
  rim.position.set(-1.8, 5.2, -8.6);
  rim.target.position.set(0, 0.9, 0);
  scene.add(rim, rim.target);

  // Low horizontal kickers align with the hood at eye-level front views and mirror into the
  // clearcoat at grazing Fresnel; keep the studio purely softbox-driven instead.
  const warmKick = new THREE.DirectionalLight(0xffe2c4, 0);
  warmKick.position.set(6.2, 1.8, 4.2);
  warmKick.target.position.set(0, 0.8, 0);
  scene.add(warmKick, warmKick.target);

  // Kept at zero intensity: the HDR environment already supplies the overhead softboxes,
  // and a direct rectangular source produces an oversized clipped highlight on the hood.
  const overhead = new THREE.RectAreaLight(0xffffff, 0, 7.5, 5.0);
  overhead.position.set(0, 6.6, 0.2);
  overhead.rotation.x = -Math.PI / 2;
  scene.add(overhead);

  // Turntable (platform + vehicle root rotate together).
  const turntable = new THREE.Group();
  turntable.name = 'turntable';
  scene.add(turntable);

  const edgeGeo = new THREE.CylinderGeometry(3.55, 3.585, CAR.platformTop, 128, 1, true);
  const edge = mesh(edgeGeo, materials.platformEdge, { pos: [0, CAR.platformTop / 2, 0], cast: false, receive: true });
  turntable.add(edge);

  const skirt = mesh(new THREE.TorusGeometry(3.6, 0.028, 10, 160), materials.chromeDark, {
    pos: [0, 0.024, 0],
    rot: [Math.PI / 2, 0, 0],
    cast: false,
    receive: false,
  });
  turntable.add(skirt);

  const shadowGap = mesh(new THREE.CircleGeometry(3.68, 96), new THREE.MeshBasicMaterial({ color: 0x3a3937, transparent: true, opacity: 0.42 }), {
    pos: [0, 0.003, 0],
    rot: [-Math.PI / 2, 0, 0],
    cast: false,
    receive: false,
  });
  turntable.add(shadowGap);

  const topGeo = new THREE.CircleGeometry(3.552, 128);
  topGeo.rotateX(-Math.PI / 2);
  const platformTop = mesh(topGeo, materials.platformTop, { pos: [0, CAR.platformTop, 0], cast: false, receive: true });
  platformTop.name = 'platform-top';
  turntable.add(platformTop);

  // Machined inlay ring on the platform.
  const inlay = mesh(new THREE.TorusGeometry(3.47, 0.008, 8, 160), materials.satin, {
    pos: [0, CAR.platformTop + 0.006, 0],
    rot: [Math.PI / 2, 0, 0],
    cast: false,
    receive: false,
  });
  turntable.add(inlay);

  // Vehicle root sits on the platform.
  const carRoot = new THREE.Group();
  carRoot.name = 'car-root';
  carRoot.position.y = CAR.platformTop;
  turntable.add(carRoot);

  // Soft contact shadow beneath the vehicle.
  const blobTex = contactShadowTexture(256, 512);
  blobTex.anisotropy = 8;
  const blob = new THREE.Mesh(
    new THREE.PlaneGeometry(3.25, 5.95),
    new THREE.MeshBasicMaterial({
      map: blobTex,
      color: 0x000000,
      transparent: true,
      opacity: 0.68,
      depthWrite: false,
    }),
  );
  blob.rotation.x = -Math.PI / 2;
  blob.position.set(0, 0.004, 0.02);
  blob.renderOrder = 1;
  carRoot.add(blob);

  const coreBlob = new THREE.Mesh(
    new THREE.PlaneGeometry(2.25, 5.25),
    new THREE.MeshBasicMaterial({
      map: blobTex,
      color: 0x000000,
      transparent: true,
      opacity: 0.5,
      depthWrite: false,
    }),
  );
  coreBlob.rotation.x = -Math.PI / 2;
  coreBlob.position.set(0, 0.005, 0.02);
  coreBlob.renderOrder = 2;
  carRoot.add(coreBlob);

  return { turntable, platformTop, carRoot, key, fill, rim, warmKick, hemi, overhead, dome, floor };
}
