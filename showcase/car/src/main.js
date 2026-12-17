import '@fontsource-variable/manrope';
import './styles.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

import { createTextures } from './textures.js';
import { createMaterials } from './materials.js';
import { createStudio } from './studio.js';
import { buildVehicle } from './car.js';
import { createUI } from './ui.js';
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const approach = (cur, target, lambda, dt) => cur + (target - cur) * (1 - Math.exp(-lambda * dt));

const CAMERA_PRESETS = {
  hero: { pos: [5.45, 2.3, 6.6], target: [0, 0.87, 0.02], fov: 31 },
  profile: { pos: [8.6, 1.34, 0.02], target: [0, 0.86, 0.0], fov: 30 },
  rear: { pos: [5.4, 2.28, -6.75], target: [0, 0.87, -0.06], fov: 31 },
  front: { pos: [0, 1.18, 6.25], target: [0, 0.82, 0.12], fov: 30 },
  back: { pos: [0, 1.32, -6.65], target: [0, 0.88, -0.08], fov: 30 },
  cabin: { pos: [0.0, 1.295, 0.04], target: [0.12, 0.985, 1.05], fov: 66 },
};

function setLoaderText(text) {
  const el = document.getElementById('loaderStatus');
  if (el) el.textContent = text;
}
const nextFrame = () => new Promise((resolve) => requestAnimationFrame(() => resolve()));

async function boot() {
  await (document.fonts?.ready ?? Promise.resolve()).catch(() => {});

  const canvas = document.getElementById('scene');
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: false,
    alpha: false,
    powerPreference: 'high-performance',
    stencil: false,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.95;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(31, window.innerWidth / window.innerHeight, 0.06, 220);
  camera.position.set(...CAMERA_PRESETS.hero.pos);

  const controls = new OrbitControls(camera, canvas);
  controls.target.set(...CAMERA_PRESETS.hero.target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.065;
  controls.rotateSpeed = 0.64;
  controls.zoomSpeed = 0.82;
  controls.panSpeed = 0.7;
  controls.screenSpacePanning = true;
  controls.minDistance = 1.05;
  controls.maxDistance = 13.5;
  controls.minPolarAngle = 0.06;
  controls.maxPolarAngle = Math.PI * 0.492;
  controls.mouseButtons = {
    LEFT: THREE.MOUSE.ROTATE,
    MIDDLE: THREE.MOUSE.DOLLY,
    RIGHT: THREE.MOUSE.PAN,
  };
  controls.update();

  setLoaderText('Preparing the studio');
  await nextFrame();

  const textures = createTextures(renderer);
  const materials = createMaterials(textures);
  const studio = createStudio(renderer, scene, materials, textures);

  setLoaderText('Sculpting the bodywork');
  await nextFrame();

  const vehicle = buildVehicle(materials, textures);
  studio.carRoot.add(vehicle.root);

  setLoaderText('Tuning the lighting');
  await nextFrame();

  // Post-processing: HDR MSAA target, subtle bloom for LED signatures, ACES output.
  const pixelRatio = renderer.getPixelRatio();
  const renderTarget = new THREE.WebGLRenderTarget(
    Math.floor(window.innerWidth * pixelRatio),
    Math.floor(window.innerHeight * pixelRatio),
    { type: THREE.HalfFloatType, samples: 4 },
  );
  renderTarget.texture.colorSpace = THREE.LinearSRGBColorSpace;
  const composer = new EffectComposer(renderer, renderTarget);
  composer.setPixelRatio(pixelRatio);
  composer.setSize(window.innerWidth, window.innerHeight);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(window.innerWidth, window.innerHeight), 0.055, 0.36, 6.5);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  // ------------------------------------------------------------------ State
  const state = {
    doors: { fl: false, fr: false, rl: false, rr: false },
    hatch: false,
    steer: 0,
    headlights: false,
    taillights: false,
    turntable: false,
    explode: false,
    walk: false,
  };

  let activeView = 'hero';
  let tween = null;
  let doorCur = { fl: 0, fr: 0, rl: 0, rr: 0 };
  let hatchCur = 0;
  let steerCur = 0;
  let explodeCur = 0;
  let headCur = 0;
  let tailCur = 0;
  let turntableReturn = false;

  const EYE_Y = 1.64;
  const walkState = {
    pos: new THREE.Vector3(5.2, EYE_Y, 5.8),
    yaw: 0.72,
    pitch: -0.12,
    keys: new Set(),
    drag: null,
  };

  // ------------------------------------------------------------------ Camera
  // Portrait viewports narrow the horizontal field of view dramatically; pull the camera back
  // and open the lens a little so the whole car stays framed on phones and tablets.
  function framedPreset(key) {
    const base = CAMERA_PRESETS[key] || CAMERA_PRESETS.hero;
    if (key === 'cabin') return base;
    const aspect = window.innerWidth / Math.max(window.innerHeight, 1);
    const narrow = clamp((1.1 - aspect) / 0.64, 0, 1);
    if (narrow === 0) return base;
    const target = new THREE.Vector3(...base.target);
    const offset = new THREE.Vector3(...base.pos).sub(target).multiplyScalar(1 + 0.52 * narrow);
    return {
      pos: target.clone().add(offset).toArray(),
      target: base.target,
      fov: base.fov + 20 * narrow,
    };
  }

  function applyPresetImmediate(key) {
    const p = framedPreset(key);
    camera.position.set(...p.pos);
    controls.target.set(...p.target);
    camera.fov = p.fov;
    camera.updateProjectionMatrix();
    camera.lookAt(controls.target);
    controls.update();
  }

  function finishTween() {
    if (!tween) return;
    camera.position.copy(tween.toPos);
    controls.target.copy(tween.toTarget);
    camera.fov = tween.toFov;
    camera.updateProjectionMatrix();
    camera.lookAt(controls.target);
    tween = null;
    controls.enabled = !state.walk;
    controls.update();
  }

  function tweenCamera(preset, duration = 1.0) {
    if (state.walk) exitWalkInstant();
    if (tween) finishTween();
    tween = {
      t: 0,
      duration,
      fromPos: camera.position.clone(),
      fromTarget: controls.target.clone(),
      fromFov: camera.fov,
      toPos: new THREE.Vector3(...preset.pos),
      toTarget: new THREE.Vector3(...preset.target),
      toFov: preset.fov,
    };
    controls.enabled = false;
  }

  function setView(key) {
    if (!CAMERA_PRESETS[key]) return;
    activeView = key;
    tweenCamera(framedPreset(key), 1.0);
    ui.sync(state, activeView);
  }

  function zoom(direction) {
    if (state.walk) return;
    if (tween) finishTween();
    const offset = camera.position.clone().sub(controls.target);
    const dist = offset.length();
    const factor = direction > 0 ? 0.82 : 1.2;
    const nextDist = clamp(dist * factor, controls.minDistance, controls.maxDistance);
    offset.setLength(nextDist);
    camera.position.copy(controls.target).add(offset);
    if (camera.position.y < 0.16) camera.position.y = 0.16;
    controls.update();
  }

  controls.addEventListener('start', () => {
    if (state.walk || tween) return;
    if (activeView !== null) {
      activeView = null;
      ui.sync(state, activeView);
    }
  });

  // -------------------------------------------------------------- Walk mode
  function collidesWithCar(x, z) {
    const th = studio.turntable.rotation.y;
    const c = Math.cos(th);
    const s = Math.sin(th);
    const lx = x * c - z * s;
    const lz = x * s + z * c;
    return Math.abs(lx) < 1.28 && Math.abs(lz) < 2.82;
  }

  function enterWalk() {
    if (tween) finishTween();
    state.walk = true;
    controls.enabled = false;
    const p = camera.position.clone();
    const inside = Math.abs(p.x) < 2.3 && Math.abs(p.z) < 3.9;
    if (inside) p.set(5.1, EYE_Y, 5.7);
    // Start at a comfortable eye-level distance instead of zooming out to the orbit radius.
    const r = Math.max(Math.hypot(p.x, p.z), 0.01);
    const k = 5.1 / r;
    p.x *= k;
    p.z *= k;
    p.y = EYE_Y;
    walkState.pos.copy(p);
    const dir = new THREE.Vector3(0, 0.93, 0).sub(p).normalize();
    walkState.yaw = Math.atan2(-dir.x, -dir.z);
    walkState.pitch = Math.asin(clamp(dir.y, -1, 1));
    walkState.keys.clear();
    walkState.drag = null;
    camera.fov = 58;
    camera.updateProjectionMatrix();
    camera.rotation.order = 'YXZ';
    camera.rotation.set(walkState.pitch, walkState.yaw, 0);
    camera.position.set(walkState.pos.x, EYE_Y, walkState.pos.z);
  }

  function exitWalkInstant() {
    state.walk = false;
    walkState.keys.clear();
    walkState.drag = null;
    camera.rotation.order = 'XYZ';
    controls.enabled = true;
  }

  function leaveWalk() {
    if (!state.walk) return;
    exitWalkInstant();
    const key = activeView && CAMERA_PRESETS[activeView] ? activeView : 'hero';
    activeView = key;
    ui.sync(state, activeView);
    tweenCamera(framedPreset(key), 1.05);
  }

  function toggleWalk() {
    if (state.walk) {
      leaveWalk();
      ui.toast('Returned to orbit view');
      return;
    }
    enterWalk();
    ui.sync(state, activeView);
    ui.toast('Walk mode — W A S D to move, drag to look');
  }

  const WALK_CODES = new Set([
    'KeyW', 'KeyA', 'KeyS', 'KeyD',
    'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight',
    'ShiftLeft', 'ShiftRight',
  ]);

  window.addEventListener('keydown', (event) => {
    if (event.code === 'Escape' && state.walk) {
      event.preventDefault();
      leaveWalk();
      ui.toast('Returned to orbit view');
      return;
    }
    if (!state.walk) return;
    if (WALK_CODES.has(event.code)) {
      // Don't steal keys if a form control somehow still has focus.
      const tag = event.target?.tagName;
      if (tag === 'INPUT' && event.target.type !== 'range') return;
      if (tag === 'TEXTAREA' || tag === 'SELECT') return;
      walkState.keys.add(event.code);
      event.preventDefault();
    }
  });

  window.addEventListener('keyup', (event) => {
    walkState.keys.delete(event.code);
  });

  window.addEventListener('blur', () => {
    walkState.keys.clear();
    walkState.drag = null;
  });

  canvas.addEventListener('pointerdown', (event) => {
    if (!state.walk) return;
    if (event.pointerType === 'mouse' && event.button !== 0) return;
    event.preventDefault();
    walkState.drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
    try {
      canvas.setPointerCapture(event.pointerId);
    } catch {
      /* pointer capture is best-effort */
    }
  });

  canvas.addEventListener('pointermove', (event) => {
    if (!state.walk || !walkState.drag || walkState.drag.id !== event.pointerId) return;
    const dx = event.clientX - walkState.drag.x;
    const dy = event.clientY - walkState.drag.y;
    walkState.drag.x = event.clientX;
    walkState.drag.y = event.clientY;
    walkState.yaw -= dx * 0.0033;
    walkState.pitch = clamp(walkState.pitch - dy * 0.0028, -1.1, 1.08);
  });

  const endWalkDrag = (event) => {
    if (walkState.drag && walkState.drag.id === event.pointerId) {
      walkState.drag = null;
      try {
        canvas.releasePointerCapture(event.pointerId);
      } catch {
        /* already released */
      }
    }
  };
  canvas.addEventListener('pointerup', endWalkDrag);
  canvas.addEventListener('pointercancel', endWalkDrag);

  function updateWalk(dt) {
    const k = walkState.keys;
    let forward = 0;
    let right = 0;
    if (k.has('KeyW') || k.has('ArrowUp')) forward += 1;
    if (k.has('KeyS') || k.has('ArrowDown')) forward -= 1;
    if (k.has('KeyD') || k.has('ArrowRight')) right += 1;
    if (k.has('KeyA') || k.has('ArrowLeft')) right -= 1;
    if (forward !== 0 || right !== 0) {
      const len = Math.hypot(forward, right);
      forward /= len;
      right /= len;
      const sprint = k.has('ShiftLeft') || k.has('ShiftRight');
      const speed = (sprint ? 5.0 : 2.65) * dt;
      const sinY = Math.sin(walkState.yaw);
      const cosY = Math.cos(walkState.yaw);
      // forward = (-sin, -cos), right = (cos, -sin)
      const dx = (-sinY * forward + cosY * right) * speed;
      const dz = (-cosY * forward - sinY * right) * speed;
      const p = walkState.pos;
      const tryMove = (nx, nz) => {
        if (Math.hypot(nx, nz) > 11.2) return false;
        if (collidesWithCar(nx, nz)) return false;
        return true;
      };
      if (tryMove(p.x + dx, p.z)) p.x += dx;
      if (tryMove(p.x, p.z + dz)) p.z += dz;
    }
    camera.position.set(walkState.pos.x, EYE_Y, walkState.pos.z);
    camera.rotation.set(walkState.pitch, walkState.yaw, 0);
  }

  // ----------------------------------------------------------------- Actions
  function toggleDoor(key) {
    if (!(key in state.doors)) return;
    state.doors[key] = !state.doors[key];
    ui.sync(state, activeView);
  }

  function toggleHatch() {
    state.hatch = !state.hatch;
    ui.sync(state, activeView);
  }

  function nudgeSteer(direction) {
    state.steer = clamp(Math.round(state.steer) + direction * 10, -30, 30);
    ui.sync(state, activeView);
  }

  function setSteer(value) {
    state.steer = clamp(Math.round(value), -30, 30);
    ui.sync(state, activeView);
  }

  function toggleHeadlights() {
    state.headlights = !state.headlights;
    ui.sync(state, activeView);
    ui.toast(state.headlights ? 'LED headlights on' : 'Headlights off');
  }

  function toggleTaillights() {
    state.taillights = !state.taillights;
    ui.sync(state, activeView);
    ui.toast(state.taillights ? 'LED taillights on' : 'Taillights off');
  }

  function toggleTurntable() {
    state.turntable = !state.turntable;
    turntableReturn = false;
    ui.sync(state, activeView);
    ui.toast(state.turntable ? 'Turntable rotating' : 'Turntable paused');
  }

  function toggleExplode() {
    state.explode = !state.explode;
    ui.sync(state, activeView);
    ui.toast(state.explode ? 'Exploded view' : 'Assemblies reassembled');
  }

  function resetAll() {
    if (tween) finishTween();
    if (state.walk) exitWalkInstant();
    state.doors = { fl: false, fr: false, rl: false, rr: false };
    state.hatch = false;
    state.steer = 0;
    state.headlights = false;
    state.taillights = false;
    state.turntable = false;
    state.explode = false;
    state.walk = false;
    turntableReturn = true;
    activeView = 'hero';
    tweenCamera(framedPreset('hero'), 1.15);
    ui.sync(state, activeView);
    ui.toast('Reset to showroom default');
  }

  const ui = createUI({
    toggleDoor,
    toggleHatch,
    nudgeSteer,
    setSteer,
    toggleHeadlights,
    toggleTaillights,
    toggleTurntable,
    toggleExplode,
    toggleWalk,
    reset: resetAll,
    setView,
    zoom,
  });

  // ---------------------------------------------------- Panel-aware framing
  // Shift the projection centre left so the vehicle sits in the open stage
  // area beside the controls panel instead of hiding underneath it.
  function updateViewOffset() {
    const w = window.innerWidth;
    const h = window.innerHeight;
    const app = document.getElementById('app');
    const collapsed = app.classList.contains('panel-collapsed');
    const walking = state.walk;
    if (w > 900 && !collapsed && !walking) {
      const off = w > 1180 ? 170 : 163;
      camera.setViewOffset(w, h, off, 0, w, h);
    } else {
      camera.clearViewOffset();
    }
    camera.updateProjectionMatrix();
  }

  const appNode = document.getElementById('app');
  new MutationObserver(updateViewOffset).observe(appNode, {
    attributes: true,
    attributeFilter: ['class'],
  });

  // ------------------------------------------------------------------ Resize
  function onResize() {
    const w = window.innerWidth;
    const h = window.innerHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    updateViewOffset();
    renderer.setPixelRatio(dpr);
    renderer.setSize(w, h, false);
    composer.setPixelRatio(dpr);
    composer.setSize(w, h);
    if (!state.walk && !tween && activeView) applyPresetImmediate(activeView);
  }
  window.addEventListener('resize', onResize);

  // ------------------------------------------------------------- Animations
  const hatchBase = vehicle.body.hatchPivot.clone();
  const doorBaselines = Object.fromEntries(
    Object.entries(vehicle.body.doors).map(([key, d]) => [key, d.hinge.clone()]),
  );
  const wheelBaselines = vehicle.wheels.map((w) => w.root.position.clone());

  const eased = (t) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));

  function updateMechanics(dt) {
    // Doors.
    for (const [key, d] of Object.entries(vehicle.body.doors)) {
      doorCur[key] = approach(doorCur[key], state.doors[key] ? 1 : 0, 3.6, dt);
      if (Math.abs(doorCur[key] - (state.doors[key] ? 1 : 0)) < 0.0005) doorCur[key] = state.doors[key] ? 1 : 0;
      const k = eased(doorCur[key]);
      d.pivot.rotation.y = -d.s * k * 1.1;
      d.pivot.position.x = doorBaselines[key].x + d.s * 0.15 * eased(explodeCur);
      d.pivot.position.z = doorBaselines[key].z;
      d.pivot.position.y = 0;
    }

    // Tailgate.
    hatchCur = approach(hatchCur, state.hatch ? 1 : 0, 2.9, dt);
    if (Math.abs(hatchCur - (state.hatch ? 1 : 0)) < 0.0005) hatchCur = state.hatch ? 1 : 0;
    const hAngle = eased(hatchCur) * 1.14;
    const ex = eased(explodeCur);
    vehicle.body.hatch.pivot.rotation.x = hAngle;
    vehicle.body.hatch.pivot.position.set(
      hatchBase.x,
      hatchBase.y + 0.05 * ex,
      hatchBase.z - 0.3 * ex,
    );
    vehicle.updateStruts(hAngle, explodeCur);

    // Steering (positive = left).
    steerCur = approach(steerCur, state.steer, 7.5, dt);
    if (Math.abs(steerCur - state.steer) < 0.01) steerCur = state.steer;
    const steerRad = THREE.MathUtils.degToRad(steerCur);
    for (const w of vehicle.wheels) {
      w.root.rotation.y = w.front ? steerRad : 0;
    }

    // Exploded view.
    explodeCur = approach(explodeCur, state.explode ? 1 : 0, 3.3, dt);
    if (Math.abs(explodeCur - (state.explode ? 1 : 0)) < 0.0005) explodeCur = state.explode ? 1 : 0;
    const e = eased(explodeCur);
    vehicle.body.roofGroup.position.y = 0.27 * e;
    vehicle.body.hoodGroup.position.y = 0.17 * e;
    vehicle.body.hoodGroup.position.z = 0.045 * e;
    vehicle.body.frontGroup.position.z = 0.3 * e;
    vehicle.body.rearGroup.position.z = -0.28 * e;
    vehicle.wheels.forEach((w, i) => {
      w.root.position.x = wheelBaselines[i].x + w.s * 0.185 * e;
    });

    // Lights.
    headCur = approach(headCur, state.headlights ? 1 : 0, 6.5, dt);
    tailCur = approach(tailCur, state.taillights ? 1 : 0, 6.5, dt);
    if (Math.abs(headCur - (state.headlights ? 1 : 0)) < 0.001) headCur = state.headlights ? 1 : 0;
    if (Math.abs(tailCur - (state.taillights ? 1 : 0)) < 0.001) tailCur = state.taillights ? 1 : 0;

    materials.headLED.emissiveIntensity = lerp(0.07, 26.0, headCur);
    materials.drlLED.emissiveIntensity = lerp(0.045, 22.0, headCur);
    // ACES desaturates extreme reds toward pink-white, so the emitters sit near 2.9 and the
    // additive halo sprites carry the "lit" glow around the ruby-red lens matrix.
    materials.tailLED.emissiveIntensity = lerp(0.07, 2.9, tailCur);
    materials.headLED.emissive.setRGB(lerp(0.45, 0.95, headCur), lerp(0.5, 0.96, headCur), lerp(0.58, 1.0, headCur));
    materials.tailLED.emissive.setRGB(lerp(0.3, 1.0, tailCur), lerp(0.02, 0.003, tailCur), lerp(0.028, 0.005, tailCur));

    for (const glow of vehicle.body.glowSpritesHead) {
      glow.material.opacity = 0.2 * headCur;
      const [sx, sy] = glow.userData.baseScale;
      const k = 0.85 + 0.1 * headCur;
      glow.scale.set(sx * k, sy * k, 1);
    }
    for (const glow of vehicle.body.glowSpritesTail) {
      glow.material.opacity = 0.34 * tailCur;
      const [sx, sy] = glow.userData.baseScale;
      const k = 0.85 + 0.1 * tailCur;
      glow.scale.set(sx * k, sy * k, 1);
    }
    for (const spot of vehicle.spots) spot.intensity = 9 * headCur;
    for (const pool of vehicle.floorPools) pool.material.opacity = 0.08 * headCur;
    vehicle.tailLight.intensity = 0.5 * tailCur;
  }

  // --------------------------------------------------------------- Main loop
  let lastFrame = performance.now();
  let renderedOnce = false;

  function tick() {
    const now = performance.now();
    const dt = Math.min((now - lastFrame) / 1000, 0.5);
    lastFrame = now;

    updateMechanics(dt);

    // Turntable.
    if (state.turntable) {
      turntableReturn = false;
      studio.turntable.rotation.y += dt * 0.23;
    } else if (turntableReturn) {
      const cur = studio.turntable.rotation.y;
      const twoPi = Math.PI * 2;
      let target = ((cur % twoPi) + twoPi) % twoPi;
      if (target > Math.PI) target -= twoPi;
      const next = cur - target * (1 - Math.exp(-5.5 * dt));
      studio.turntable.rotation.y = Math.abs(cur - target) < 0.003 ? cur - target : next;
      if (Math.abs(cur - target) < 0.003) turntableReturn = false;
    }

    // Camera / controls.
    if (state.walk) {
      updateWalk(Math.min(dt, 0.12));
    } else if (tween) {
      tween.t = Math.min(1, tween.t + dt / tween.duration);
      const k = easeInOut(tween.t);
      camera.position.lerpVectors(tween.fromPos, tween.toPos, k);
      controls.target.lerpVectors(tween.fromTarget, tween.toTarget, k);
      camera.fov = lerp(tween.fromFov, tween.toFov, k);
      camera.updateProjectionMatrix();
      camera.lookAt(controls.target);
      if (tween.t >= 1) finishTween();
    } else {
      controls.update();
    }

    composer.render();

    if (!renderedOnce) {
      renderedOnce = true;
      ui.ready();
    }
  }

  // Initial sync and first frame.
  ui.sync(state, activeView);
  updateViewOffset();
  applyPresetImmediate('hero');
  renderer.setAnimationLoop(tick);

  // Small debug/telemetry surface used by the smoke test.
  window.__showroom = {
    ready: false,
    state,
    debug: { scene, camera, renderer, composer, bloom, controls, materials, vehicle, studio },
    actions: {
      toggleDoor, toggleHatch, nudgeSteer, setSteer, toggleHeadlights, toggleTaillights,
      toggleTurntable, toggleExplode, toggleWalk, reset: resetAll, setView, zoom,
    },
    telemetry() {
      return {
        ready: Boolean(renderedOnce),
        activeView,
        tweening: Boolean(tween),
        doors: { ...state.doors },
        doorProgress: { ...doorCur },
        doorAngles: Object.fromEntries(
          Object.entries(vehicle.body.doors).map(([k, d]) => [k, d.pivot.rotation.y]),
        ),
        hatch: state.hatch,
        hatchProgress: hatchCur,
        hatchAngle: vehicle.body.hatch.pivot.rotation.x,
        steer: state.steer,
        steerDeg: steerCur,
        frontWheelAngle: vehicle.wheels.find((w) => w.front)?.root.rotation.y ?? 0,
        explode: state.explode,
        explodeProgress: explodeCur,
        roofOffsetY: vehicle.body.roofGroup.position.y,
        frontBumperOffsetZ: vehicle.body.frontGroup.position.z,
        wheelOffsetX: vehicle.wheels[0].root.position.x - wheelBaselines[0].x,
        headlights: state.headlights,
        headIntensity: materials.headLED.emissiveIntensity,
        taillights: state.taillights,
        tailIntensity: materials.tailLED.emissiveIntensity,
        turntable: state.turntable,
        turntableAngle: studio.turntable.rotation.y,
        walk: state.walk,
        camera: {
          position: camera.position.toArray(),
          target: controls.target.toArray(),
          fov: camera.fov,
        },
        walkPosition: walkState.pos.toArray(),
        walkYaw: walkState.yaw,
        walkPitch: walkState.pitch,
      };
    },
  };
  window.__showroom.ready = true;
}

boot().catch((error) => {
  console.error('Showroom failed to initialise:', error);
  window.__showroomError = String(error?.stack || error);
  setLoaderText('WebGL initialisation failed — see the browser console');
});
