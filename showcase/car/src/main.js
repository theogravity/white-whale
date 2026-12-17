import '@fontsource/manrope/400.css';
import '@fontsource/manrope/500.css';
import '@fontsource/manrope/600.css';
import '@fontsource/manrope/700.css';
import '@fontsource/manrope/800.css';
import '@fontsource/space-grotesk/500.css';
import '@fontsource/space-grotesk/600.css';
import '@fontsource/space-grotesk/700.css';
import './style.css';

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { createMaterials } from './materials.js';
import { createStudio } from './studio.js';
import { buildCar } from './car/exterior.js';
import { DIM } from './car/dimensions.js';
import { clamp, easeInOutCubic, lerp } from './utils.js';

const $ = (sel) => document.querySelector(sel);
const canvas = $('#scene');
const veil = $('#veil');
const body = document.body;

const ui = {
  veil,
  doorBtns: [...document.querySelectorAll('[data-door]')],
  hatchBtn: $('#hatchBtn'),
  steerRange: $('#steerRange'),
  steerOut: $('#steerOut'),
  steerLeft: $('#steerLeft'),
  steerRight: $('#steerRight'),
  headBtn: $('#headBtn'),
  tailBtn: $('#tailBtn'),
  turntableBtn: $('#turntableBtn'),
  explodeBtn: $('#explodeBtn'),
  resetBtn: $('#resetBtn'),
  walkBtn: $('#walkBtn'),
  walkBar: $('#walkBar'),
  walkExit: $('#walkExit'),
  reticle: $('#reticle'),
  views: [...document.querySelectorAll('.view-btn')],
  stateLine: $('#stateLine'),
  toast: $('#toast'),
  helpBtn: $('#helpBtn'),
  helpPanel: $('#helpPanel'),
  helpClose: $('#helpClose'),
  orbitHint: $('#orbitHint'),
  fallback: $('#fallback'),
};

// Camera rig definitions. +Z is the front of the car, +X is the driver's side.
const PRESET_DEFS = {
  hero: { pos: [5.0, 2.12, 6.15], target: [0, 0.74, 0.0], fov: 30 },
  front: { pos: [0.0, 1.12, 8.55], target: [0, 0.74, 0.0], fov: 28 },
  profile: { pos: [9.1, 1.22, 0.18], target: [0, 0.78, 0.0], fov: 28 },
  rear: { pos: [-4.95, 2.1, -6.2], target: [0, 0.8, -0.12], fov: 30 },
  top: { pos: [0.02, 10.4, 2.55], target: [0, 0.62, 0.0], fov: 33 },
  wheel: { pos: [2.8, 0.82, 2.75], target: [0.72, 0.46, 1.46], fov: 27 },
  cabin: { pos: [-0.02, 1.33, -0.16], target: [0.06, 0.93, 0.64], fov: 68 },
};

let renderer;
let scene;
let camera;
let controls;
let studio;
let car;
let turntable;
let materials;
let clock;

const state = {
  doors: [false, false, false, false],
  hatch: false,
  steerTarget: 0,
  steerCurrent: 0,
  headlights: true,
  taillights: true,
  headLevel: 1,
  tailLevel: 1,
  turntable: false,
  exploded: false,
  explodeLevel: 0,
  inspect: false,
  activeView: 'hero',
};

let turntableVel = 0;
let spinReset = null;
let cameraTween = null;
let orbitFovTarget = 30;
let toastTimer = null;

// Inspection (first-person) mode state.
const walk = {
  pos: new THREE.Vector3(),
  yaw: 0,
  pitch: 0,
  fov: 56,
  keys: new Set(),
  dragging: false,
  pointerId: null,
  lastX: 0,
  lastY: 0,
  savedPos: new THREE.Vector3(),
  savedTarget: new THREE.Vector3(),
  savedView: 'hero',
};

// ---------------------------------------------------------------------------
// Responsive camera framing
// ---------------------------------------------------------------------------

function getView(name) {
  const base = PRESET_DEFS[name] || PRESET_DEFS.hero;
  const aspect = window.innerWidth / Math.max(1, window.innerHeight);
  const portrait = aspect < 0.8;

  // The cabin preset places the camera between the front seats, looking forward.
  if (name === 'cabin') {
    if (portrait) return { pos: [-0.01, 1.32, -0.13], target: [0.03, 0.95, 0.64], fov: 80 };
    if (aspect < 1.12) return { pos: [-0.01, 1.32, -0.14], target: [0.05, 0.94, 0.65], fov: 75 };
    return { pos: [...base.pos], target: [...base.target], fov: base.fov };
  }

  if (portrait) {
    if (name === 'hero') {
      return { pos: [2.54, 2.24, 9.92], target: [-0.27, 0.76, 0.06], fov: 43 };
    }
    // Portrait framing keeps a wider lens so the whole vehicle fits within
    // the studio cove (orbit radius stays under ~10.5 m).
    const portraitSpec = {
      front: { scale: 1.02, fov: 42 },
      profile: { scale: 1.19, fov: 66 },
      rear: { scale: 1.34, fov: 62 },
      top: { scale: 1.04, fov: 46 },
      wheel: { scale: 1.28, fov: 36 },
    }[name] || { scale: 1.1, fov: 46 };
    const target = new THREE.Vector3(...base.target);
    const offset = new THREE.Vector3(...base.pos).sub(target).multiplyScalar(portraitSpec.scale);
    if (offset.length() > 10.5) offset.setLength(10.5);
    const pos = target.clone().add(offset);
    return { pos: pos.toArray(), target: base.target, fov: portraitSpec.fov };
  }

  if (aspect < 1.12) {
    // Tablet / near-square framing: pull back and widen just enough for the
    // chosen view's horizontal span to fit before falling back to base values.
    const spec = {
      hero: { scale: 1.15, need: 5.35 },
      front: { scale: 1.0, need: 3.4 },
      profile: { scale: 1.15, need: 6.0 },
      rear: { scale: 1.3, need: 5.2 },
      top: { scale: 1.08 },
      wheel: { scale: 1.15, need: 1.3 },
    }[name] || { scale: 1.1 };
    const target = new THREE.Vector3(...base.target);
    const offset = new THREE.Vector3(...base.pos).sub(target).multiplyScalar(spec.scale);
    if (offset.length() > 10.5) offset.setLength(10.5);
    let fov = base.fov;
    if (spec.need) {
      const tanH = spec.need / (2 * offset.length());
      const fitFov = (2 * Math.atan(tanH / aspect) * 180) / Math.PI;
      fov = Math.max(base.fov, Math.min(fitFov, 62));
    }
    return { pos: target.clone().add(offset).toArray(), target: base.target, fov };
  }

  return { pos: [...base.pos], target: [...base.target], fov: base.fov };
}

function applyViewInstant(name) {
  const v = getView(name);
  camera.position.set(...v.pos);
  controls.target.set(...v.target);
  camera.fov = v.fov;
  camera.updateProjectionMatrix();
  orbitFovTarget = v.fov;
  camera.lookAt(controls.target);
  controls.update();
}

function startCameraTween(name, duration = 1.2) {
  if (state.inspect) exitInspect(false);
  cancelCameraTween();
  const v = getView(name);
  cameraTween = {
    fromPos: camera.position.clone(),
    fromTarget: controls.target.clone(),
    fromFov: camera.fov,
    toPos: new THREE.Vector3(...v.pos),
    toTarget: new THREE.Vector3(...v.target),
    toFov: v.fov,
    t: 0,
    duration,
  };
  controls.enabled = false;
  state.activeView = name;
  orbitFovTarget = v.fov;
  updateViewButtons();
}

function cancelCameraTween() {
  if (!cameraTween) return;
  cameraTween = null;
  if (!state.inspect) controls.enabled = true;
}

function updateViewButtons() {
  ui.views.forEach((b) => {
    const on = b.dataset.view === state.activeView;
    b.classList.toggle('is-active', on);
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  });
}

function updateCameraTween(dt) {
  if (!cameraTween) return;
  cameraTween.t += dt / cameraTween.duration;
  const k = easeInOutCubic(clamp(cameraTween.t, 0, 1));
  camera.position.lerpVectors(cameraTween.fromPos, cameraTween.toPos, k);
  controls.target.lerpVectors(cameraTween.fromTarget, cameraTween.toTarget, k);
  camera.fov = lerp(cameraTween.fromFov, cameraTween.toFov, k);
  camera.updateProjectionMatrix();
  camera.lookAt(controls.target);
  if (cameraTween.t >= 1) {
    const done = cameraTween;
    cameraTween = null;
    controls.enabled = !state.inspect;
    controls.update();
    orbitFovTarget = done.toFov;
  }
}

// ---------------------------------------------------------------------------
// UI state
// ---------------------------------------------------------------------------

function formatSteer(deg) {
  if (deg === 0) return '0°';
  return `${deg < 0 ? 'L' : 'R'} ${Math.abs(deg)}°`;
}

function syncUI() {
  ui.doorBtns.forEach((btn, i) => {
    const on = state.doors[i];
    btn.classList.toggle('is-on', on);
    btn.setAttribute('aria-pressed', String(on));
  });
  ui.hatchBtn.classList.toggle('is-on', state.hatch);
  ui.hatchBtn.setAttribute('aria-pressed', String(state.hatch));
  ui.headBtn.classList.toggle('is-on', state.headlights);
  ui.headBtn.setAttribute('aria-pressed', String(state.headlights));
  ui.tailBtn.classList.toggle('is-on', state.taillights);
  ui.tailBtn.setAttribute('aria-pressed', String(state.taillights));
  ui.turntableBtn.classList.toggle('is-on', state.turntable);
  ui.turntableBtn.setAttribute('aria-pressed', String(state.turntable));
  ui.explodeBtn.classList.toggle('is-on', state.exploded);
  ui.explodeBtn.setAttribute('aria-pressed', String(state.exploded));
  ui.walkBtn.classList.toggle('is-on', state.inspect);
  ui.walkBtn.setAttribute('aria-pressed', String(state.inspect));

  // Steering readout and slider.
  ui.steerRange.value = String(state.steerTarget);
  const pct = ((state.steerTarget + 35) / 70) * 100;
  ui.steerRange.style.setProperty('--steer-pct', `${pct}%`);
  ui.steerOut.textContent = formatSteer(state.steerTarget);

  // State summary line.
  const openCount = state.doors.filter(Boolean).length;
  const bits = [];
  bits.push(openCount === 0 ? 'All doors closed' : `${openCount} door${openCount > 1 ? 's' : ''} open`);
  bits.push(`Hatch ${state.hatch ? 'open' : 'closed'}`);
  if (state.headlights && state.taillights) bits.push('Lights on');
  else if (!state.headlights && !state.taillights) bits.push('Lights off');
  else if (!state.headlights) bits.push('Headlights off');
  else bits.push('Taillights off');
  if (state.steerTarget !== 0) bits.push(`Steering ${formatSteer(state.steerTarget)}`);
  if (state.turntable) bits.push('Turntable');
  if (state.exploded) bits.push('Exploded view');
  ui.stateLine.textContent = bits.join(' · ');

  updateViewButtons();
}

function showToast(text, ms = 2200) {
  ui.toast.textContent = text;
  ui.toast.classList.add('is-visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ui.toast.classList.remove('is-visible'), ms);
}

function setHelp(open) {
  ui.helpPanel.hidden = !open;
  ui.helpBtn.setAttribute('aria-expanded', String(open));
  if (open) {
    ui.helpPanel.style.animation = 'none';
    // Restart entry animation.
    void ui.helpPanel.offsetWidth;
    ui.helpPanel.style.animation = '';
  }
}

function toggleHelp() {
  setHelp(ui.helpPanel.hidden);
}

// ---------------------------------------------------------------------------
// Vehicle controls
// ---------------------------------------------------------------------------

function toggleDoor(index) {
  state.doors[index] = !state.doors[index];
  car.doors[index].target = state.doors[index] ? 1 : 0;
  syncUI();
}

function toggleHatch() {
  state.hatch = !state.hatch;
  car.hatch.target = state.hatch ? 1 : 0;
  syncUI();
}

function setSteer(deg, fromSlider = false) {
  const next = clamp(Math.round(deg), -35, 35);
  state.steerTarget = next;
  if (!fromSlider) ui.steerRange.value = String(next);
  syncUI();
}

function nudgeSteer(delta) {
  setSteer(clamp(state.steerTarget + delta, -35, 35));
}

function toggleHeadlights() {
  state.headlights = !state.headlights;
  syncUI();
}

function toggleTaillights() {
  state.taillights = !state.taillights;
  syncUI();
}

function toggleTurntable() {
  if (state.inspect) exitInspect(true);
  if (cameraTween) cancelCameraTween();
  state.turntable = !state.turntable;
  if (state.turntable) spinReset = null;
  syncUI();
  showToast(state.turntable ? 'Turntable rotation on' : 'Turntable rotation off', 1600);
}

function toggleExplode() {
  state.exploded = !state.exploded;
  syncUI();
}

function resetAll() {
  if (state.inspect) exitInspect(false);
  state.doors = [false, false, false, false];
  car.doors.forEach((d) => {
    d.target = 0;
  });
  state.hatch = false;
  car.hatch.target = 0;
  state.steerTarget = 0;
  state.headlights = true;
  state.taillights = true;
  state.turntable = false;
  state.exploded = false;

  // Return the turntable to the studio's front-facing mark.
  if (turntable) {
    const tau = Math.PI * 2;
    let a = ((turntable.rotation.y + Math.PI) % tau + tau) % tau - Math.PI;
    if (Math.abs(a) < 0.002) {
      turntable.rotation.y = 0;
      spinReset = null;
    } else {
      spinReset = { from: a, t: 0 };
    }
  }

  syncUI();
  startCameraTween('hero', 1.25);
  showToast('Studio default restored');
}

// ---------------------------------------------------------------------------
// Inspection / walk mode
// ---------------------------------------------------------------------------

function resolveWalkCollision(pos) {
  if (!turntable) return;
  const a = turntable.rotation.y;
  const ca = Math.cos(a);
  const sa = Math.sin(a);
  let lx = pos.x * ca - pos.z * sa;
  let lz = pos.x * sa + pos.z * ca;
  const A = 1.38;
  const B = 2.82;
  const e = (lx * lx) / (A * A) + (lz * lz) / (B * B);
  if (e < 1) {
    if (e < 1e-4) {
      lx = A;
      lz = 0.01;
    } else {
      const k = 1.03 / Math.sqrt(e);
      lx *= k;
      lz *= k;
    }
    pos.x = lx * ca + lz * sa;
    pos.z = -lx * sa + lz * ca;
  }
}

function enterInspect() {
  if (state.inspect) return;
  cancelCameraTween();
  if (state.turntable) {
    state.turntable = false;
    syncUI();
  }
  spinReset = null;
  state.inspect = true;
  walk.savedPos.copy(camera.position);
  walk.savedTarget.copy(controls.target);
  walk.savedView = state.activeView;
  controls.enabled = false;

  // Spawn at a comfortable eye height near the current viewing angle.
  const lookAt = controls.target.clone();
  const dx = camera.position.x - lookAt.x;
  const dz = camera.position.z - lookAt.z;
  const horiz = Math.hypot(dx, dz) || 1;
  const radius = clamp(horiz, 3.3, 8.2);
  walk.pos.set(lookAt.x + (dx / horiz) * radius, 1.56, lookAt.z + (dz / horiz) * radius);
  resolveWalkCollision(walk.pos);
  const toTarget = lookAt.clone().sub(walk.pos);
  const len = Math.max(0.001, toTarget.length());
  walk.yaw = Math.atan2(-toTarget.x, -toTarget.z);
  walk.pitch = clamp(Math.asin(toTarget.y / len), -1.0, 0.7);
  walk.fov = 56;
  walk.keys.clear();
  walk.dragging = false;
  body.classList.add('is-inspecting');
  ui.walkBar.hidden = false;
  ui.reticle.hidden = false;
  setHelp(false);
  syncUI();
  showToast('Walk mode — move around the car freely', 2000);
}

function exitInspect(restore = true) {
  if (!state.inspect) return;
  state.inspect = false;
  walk.keys.clear();
  walk.dragging = false;
  walk.pointerId = null;
  body.classList.remove('is-inspecting', 'is-dragging');
  ui.walkBar.hidden = true;
  ui.reticle.hidden = true;
  if (restore) {
    camera.position.copy(walk.savedPos);
    controls.target.copy(walk.savedTarget);
    state.activeView = walk.savedView;
    const v = state.activeView ? getView(state.activeView) : null;
    orbitFovTarget = v ? v.fov : 30;
    camera.fov = orbitFovTarget;
    camera.updateProjectionMatrix();
    controls.enabled = true;
    camera.lookAt(controls.target);
    controls.update();
  }
  syncUI();
}

function toggleInspect() {
  if (state.inspect) exitInspect(true);
  else enterInspect();
}

// ---------------------------------------------------------------------------
// Per-frame animation
// ---------------------------------------------------------------------------

function applyLightLevels() {
  const h = clamp(state.headLevel, 0, 1);
  const t = clamp(state.tailLevel, 0, 1);

  for (const hl of car.headlights) {
    const u = hl.userData;
    u.drlMat.emissiveIntensity = 0.02 + 4.2 * h;
    u.projectorMat.emissiveIntensity = 0.03 + 4.0 * h;
    u.glowMat.opacity = 0.72 * h;
    u.spotlight.intensity = 85 * h;
    u.spotlight.visible = h > 0.002;
  }
  for (const tl of car.taillights) {
    const u = tl.userData;
    u.ledMat.emissiveIntensity = 0.05 + 3.6 * t;
    u.dimMat.emissiveIntensity = 0.06 + 1.15 * t;
    u.glowMat.opacity = 0.5 * t;
    u.spill.intensity = 1.4 * t;
    u.spill.visible = t > 0.002;
  }
  materials.stopLamp.emissiveIntensity = 3.2 * t;
}

function updateAnimations(dt) {
  // Exploded-view factor.
  const exTarget = state.exploded ? 1 : 0;
  if (state.explodeLevel !== exTarget) {
    const dir = Math.sign(exTarget - state.explodeLevel);
    state.explodeLevel += dir * Math.min(Math.abs(exTarget - state.explodeLevel), dt * 1.35);
  }
  const ex = easeInOutCubic(clamp(state.explodeLevel, 0, 1));

  // Doors.
  for (const d of car.doors) {
    if (d.progress !== d.target) {
      const dir = Math.sign(d.target - d.progress);
      d.progress += dir * Math.min(Math.abs(d.target - d.progress), dt * 2.2);
    }
    const e = easeInOutCubic(clamp(d.progress, 0, 1));
    d.group.rotation.y = e * d.openAngle * d.openSign;
    d.group.position.copy(d.basePos).addScaledVector(d.explodeOffset, ex);
  }

  // Rear hatch.
  const h = car.hatch;
  if (h.progress !== h.target) {
    const dir = Math.sign(h.target - h.progress);
    h.progress += dir * Math.min(Math.abs(h.target - h.progress), dt * 1.55);
  }
  const he = easeInOutCubic(clamp(h.progress, 0, 1));
  h.pivot.rotation.x = he * h.openAngle;
  h.pivot.position.copy(h.basePos).addScaledVector(h.explodeOffset, ex);

  // Hood, roof, front and rear fascias.
  for (const key of Object.keys(car.assemblies)) {
    const a = car.assemblies[key];
    a.group.position.copy(a.base).addScaledVector(a.offset, ex);
  }

  // Wheels separate from the body in exploded view.
  for (const w of car.wheels) {
    w.root.position.copy(w.basePos).addScaledVector(w.explodeOffset, ex);
  }

  // Steering.
  const steerDelta = state.steerTarget - state.steerCurrent;
  if (Math.abs(steerDelta) > 0.015) {
    state.steerCurrent += steerDelta * (1 - Math.exp(-dt * 9.5));
  } else {
    state.steerCurrent = state.steerTarget;
  }
  const steerAngle = THREE.MathUtils.degToRad(-state.steerCurrent);
  for (const w of car.frontWheelStops) w.steerPivot.rotation.y = steerAngle;

  // Lighting fade.
  const lk = 1 - Math.exp(-dt * 11);
  state.headLevel += ((state.headlights ? 1 : 0) - state.headLevel) * lk;
  state.tailLevel += ((state.taillights ? 1 : 0) - state.tailLevel) * lk;
  if (Math.abs(state.headLevel - (state.headlights ? 1 : 0)) < 0.002) state.headLevel = state.headlights ? 1 : 0;
  if (Math.abs(state.tailLevel - (state.taillights ? 1 : 0)) < 0.002) state.tailLevel = state.taillights ? 1 : 0;
  applyLightLevels();

  // Turntable + reset spin-down.
  const targetVel = state.turntable ? 0.21 : 0;
  turntableVel += (targetVel - turntableVel) * (1 - Math.exp(-dt * 2.8));
  if (Math.abs(turntableVel) < 0.0005 && targetVel === 0) turntableVel = 0;

  if (spinReset) {
    spinReset.t += dt / 1.15;
    if (spinReset.t >= 1 || state.turntable) {
      if (spinReset.t >= 1) turntable.rotation.y = 0;
      spinReset = null;
    } else {
      turntable.rotation.y = spinReset.from * (1 - easeInOutCubic(spinReset.t));
    }
  } else if (turntableVel !== 0) {
    turntable.rotation.y += turntableVel * dt;
    if (turntable.rotation.y > Math.PI * 200) turntable.rotation.y -= Math.PI * 200;
  }
}

function updateWalk(dt) {
  if (!state.inspect) return;
  const k = walk.keys;
  const fb = (k.has('KeyW') ? 1 : 0) - (k.has('KeyS') ? 1 : 0);
  const lr = (k.has('KeyD') ? 1 : 0) - (k.has('KeyA') ? 1 : 0);
  if (fb !== 0 || lr !== 0) {
    const inv = 1 / Math.hypot(fb, lr);
    const speed = k.has('ShiftLeft') || k.has('ShiftRight') ? 3.1 : 1.85;
    const sy = Math.sin(walk.yaw);
    const cy = Math.cos(walk.yaw);
    // Forward = (-sin yaw, -cos yaw), right = (cos yaw, -sin yaw).
    const dx = (-sy * fb + cy * lr) * inv * speed * dt;
    const dz = (-cy * fb - sy * lr) * inv * speed * dt;
    walk.pos.x += dx;
    walk.pos.z += dz;
  }
  const up = (k.has('KeyE') ? 1 : 0) - (k.has('KeyQ') ? 1 : 0);
  if (up !== 0) walk.pos.y = clamp(walk.pos.y + up * 1.15 * dt, 0.8, 2.6);

  // Keep the visitor inside the studio and outside the car body.
  const r = Math.hypot(walk.pos.x, walk.pos.z);
  if (r > 9.6) {
    const s = 9.6 / r;
    walk.pos.x *= s;
    walk.pos.z *= s;
  }
  resolveWalkCollision(walk.pos);
  walk.pos.y = clamp(walk.pos.y, 0.8, 2.6);

  camera.position.copy(walk.pos);
  camera.rotation.order = 'YXZ';
  camera.rotation.set(walk.pitch, walk.yaw, 0);
}

function updateFov(dt) {
  const target = state.inspect ? walk.fov : orbitFovTarget;
  if (Math.abs(camera.fov - target) > 0.01) {
    camera.fov += (target - camera.fov) * (1 - Math.exp(-dt * 8));
    if (Math.abs(camera.fov - target) < 0.02) camera.fov = target;
    camera.updateProjectionMatrix();
  }
}

// ---------------------------------------------------------------------------
// Input handlers
// ---------------------------------------------------------------------------

function bindUI() {
  ui.doorBtns.forEach((btn) => {
    btn.addEventListener('click', () => toggleDoor(Number(btn.dataset.door)));
  });
  ui.hatchBtn.addEventListener('click', toggleHatch);
  ui.headBtn.addEventListener('click', toggleHeadlights);
  ui.tailBtn.addEventListener('click', toggleTaillights);
  ui.turntableBtn.addEventListener('click', toggleTurntable);
  ui.explodeBtn.addEventListener('click', toggleExplode);
  ui.resetBtn.addEventListener('click', resetAll);
  ui.walkBtn.addEventListener('click', toggleInspect);
  ui.walkExit.addEventListener('click', () => exitInspect(true));

  ui.steerRange.addEventListener('input', (e) => {
    setSteer(Number(e.target.value), true);
  });
  ui.steerLeft.addEventListener('click', () => nudgeSteer(-5));
  ui.steerRight.addEventListener('click', () => nudgeSteer(5));

  ui.views.forEach((btn) => {
    btn.addEventListener('click', () => {
      startCameraTween(btn.dataset.view, 1.15);
    });
  });

  ui.helpBtn.addEventListener('click', toggleHelp);
  ui.helpClose.addEventListener('click', () => setHelp(false));

  // After a mouse click, release button focus so global shortcuts (Space, arrows)
  // keep working; keyboard activation (detail === 0) keeps focus for accessibility.
  document.addEventListener('click', (e) => {
    const btn = e.target && e.target.closest ? e.target.closest('button') : null;
    if (btn && e.detail > 0) btn.blur();
  });

  // Close help when clicking outside the panel.
  document.addEventListener(
    'pointerdown',
    (e) => {
      if (ui.helpPanel.hidden) return;
      if (ui.helpPanel.contains(e.target) || ui.helpBtn.contains(e.target)) return;
      setHelp(false);
    },
    true
  );

  // Orbit controls events.
  controls.addEventListener('start', () => {
    cancelCameraTween();
    if (state.activeView !== null) {
      state.activeView = null;
      updateViewButtons();
    }
    body.classList.add('is-dragging');
  });
  controls.addEventListener('end', () => {
    body.classList.remove('is-dragging');
  });

  // Capture-phase so the controls are re-enabled before OrbitControls sees the gesture.
  canvas.addEventListener(
    'pointerdown',
    (e) => {
      if (state.inspect) return;
      if (!ui.helpPanel.hidden) setHelp(false);
      if (cameraTween) {
        cancelCameraTween();
        if (!controls.enabled) controls.enabled = true;
      }
    },
    true
  );
  canvas.addEventListener(
    'wheel',
    (e) => {
      if (state.inspect) {
        e.preventDefault();
        walk.fov = clamp(walk.fov + e.deltaY * 0.018, 36, 72);
        return;
      }
      if (cameraTween) {
        cancelCameraTween();
        if (!controls.enabled) controls.enabled = true;
      }
    },
    { capture: true, passive: false }
  );

  // Drag-to-look in inspection mode.
  canvas.addEventListener(
    'pointerdown',
    (e) => {
      if (!state.inspect || e.button !== 0) return;
      walk.dragging = true;
      walk.pointerId = e.pointerId;
      walk.lastX = e.clientX;
      walk.lastY = e.clientY;
      body.classList.add('is-dragging');
      try {
        canvas.setPointerCapture(e.pointerId);
      } catch {
        /* ignore */
      }
    },
    true
  );
  canvas.addEventListener('pointermove', (e) => {
    if (!state.inspect || !walk.dragging || e.pointerId !== walk.pointerId) return;
    const dx = e.clientX - walk.lastX;
    const dy = e.clientY - walk.lastY;
    walk.lastX = e.clientX;
    walk.lastY = e.clientY;
    walk.yaw -= dx * 0.003;
    walk.pitch = clamp(walk.pitch - dy * 0.0028, -1.08, 0.9);
  });
  const endWalkDrag = (e) => {
    if (!walk.dragging || (e && e.pointerId !== undefined && e.pointerId !== walk.pointerId)) return;
    walk.dragging = false;
    walk.pointerId = null;
    body.classList.remove('is-dragging');
    try {
      canvas.releasePointerCapture(e.pointerId);
    } catch {
      /* ignore */
    }
  };
  canvas.addEventListener('pointerup', endWalkDrag);
  canvas.addEventListener('pointercancel', endWalkDrag);

  // Keyboard shortcuts.
  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('keyup', (e) => {
    walk.keys.delete(e.code);
  });
  window.addEventListener('blur', () => {
    walk.keys.clear();
    walk.dragging = false;
  });
}

function onKeyDown(e) {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const tag = e.target && e.target.tagName ? e.target.tagName : '';
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (e.target && e.target.isContentEditable)) return;
  if (e.key === ' ' && e.target && e.target.closest && e.target.closest('button')) return;

  // Movement keys take priority inside inspection mode.
  if (state.inspect) {
    const moveCodes = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'ShiftLeft', 'ShiftRight'];
    if (moveCodes.includes(e.code)) {
      walk.keys.add(e.code);
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ'].includes(e.code)) e.preventDefault();
      return;
    }
    if (e.code === 'Space') {
      e.preventDefault();
      return;
    }
  }

  switch (e.code) {
    case 'Digit1':
      toggleDoor(0);
      break;
    case 'Digit2':
      toggleDoor(1);
      break;
    case 'Digit3':
      toggleDoor(2);
      break;
    case 'Digit4':
      toggleDoor(3);
      break;
    case 'KeyH':
      toggleHatch();
      break;
    case 'KeyL':
      toggleHeadlights();
      break;
    case 'KeyT':
      toggleTaillights();
      break;
    case 'Space':
      if (!e.repeat) {
        e.preventDefault();
        toggleTurntable();
      }
      break;
    case 'KeyE':
      if (!e.repeat) toggleExplode();
      break;
    case 'KeyR':
      if (!e.repeat) resetAll();
      break;
    case 'KeyI':
      if (!e.repeat) toggleInspect();
      break;
    case 'ArrowLeft':
      e.preventDefault();
      nudgeSteer(-5);
      break;
    case 'ArrowRight':
      e.preventDefault();
      nudgeSteer(5);
      break;
    case 'Escape':
      if (!ui.helpPanel.hidden) {
        setHelp(false);
      } else if (state.inspect) {
        exitInspect(true);
      }
      break;
    default:
      break;
  }
}

// ---------------------------------------------------------------------------
// Initialisation
// ---------------------------------------------------------------------------

function showFallback(err) {
  console.error('Showroom failed to start:', err);
  ui.fallback.hidden = false;
  veil.classList.add('is-hidden');
  document.querySelectorAll('.topbar, .dock, .views, .orbit-hint, .state-line').forEach((el) => {
    if (el) el.style.display = 'none';
  });
}

async function init() {
  // Canvas textures use the bundled Manrope / Space Grotesk faces.
  try {
    await document.fonts.ready;
  } catch {
    /* fall back to system fonts */
  }

  renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false,
    powerPreference: 'high-performance',
    stencil: false,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.03;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(30, window.innerWidth / Math.max(1, window.innerHeight), 0.08, 80);

  materials = createMaterials();
  studio = createStudio(renderer, scene);

  car = buildCar(materials);
  turntable = new THREE.Group();
  turntable.name = 'turntable';
  turntable.position.y = DIM.plinthHeight;
  scene.add(turntable);
  turntable.add(car.root);

  // Contact shadow moves with the car.
  car.root.add(studio.contactShadow);

  // Lightly enrich cast/receive flags for the principal visible assemblies.
  car.root.traverse((o) => {
    if (!o.isMesh) return;
    const m = o.material;
    if (!m || Array.isArray(m)) return;
    if (m.transparent) {
      o.castShadow = false;
      if (m !== materials.glassSide && m !== materials.glassWindshield && m !== materials.glassRoof) {
        o.receiveShadow = false;
      }
    }
  });

  controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.rotateSpeed = 0.62;
  controls.zoomSpeed = 0.82;
  controls.panSpeed = 0.62;
  controls.screenSpacePanning = true;
  controls.minDistance = 0.85;
  controls.maxDistance = 11.2;
  controls.minPolarAngle = 0.08;
  controls.maxPolarAngle = 1.52;
  controls.target.set(0, 0.86, 0);

  applyViewInstant('hero');
  state.activeView = 'hero';
  applyLightLevels();
  syncUI();
  bindUI();

  clock = new THREE.Clock();

  // First render before revealing.
  updateWalk(0);
  updateFov(1);
  renderer.render(scene, camera);

  window.addEventListener('resize', onResize);
  window.addEventListener('orientationchange', () => setTimeout(onResize, 120));

  // Small inspection handle used by automated smoke checks and power users.
  window.__VALOIS__ = {
    state,
    car,
    camera,
    controls,
    renderer,
    scene,
    studio,
    turntable,
    toggleDoor,
    toggleHatch,
    toggleHeadlights,
    toggleTaillights,
    toggleTurntable,
    toggleExplode,
    toggleInspect,
    enterInspect,
    exitInspect,
    resetAll,
    setSteer,
    startCameraTween,
    applyViewInstant,
    getView,
  };

  requestAnimationFrame(() => {
    body.classList.add('is-ready');
    veil.classList.add('is-hidden');
    setTimeout(() => {
      if (veil && veil.parentNode) veil.setAttribute('data-dismissed', 'true');
    }, 900);
    animate();
  });
}

function onResize() {
  const w = window.innerWidth;
  const h = Math.max(1, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();

  if (!state.inspect && state.activeView) {
    const v = getView(state.activeView);
    orbitFovTarget = v.fov;
    if (cameraTween) {
      cameraTween.toPos.set(...v.pos);
      cameraTween.toTarget.set(...v.target);
      cameraTween.toFov = v.fov;
    } else {
      // Only reframe automatically if the user has not taken manual control.
      startCameraTween(state.activeView, 0.65);
    }
  }
}

function animate() {
  requestAnimationFrame(animate);
  const rawDt = clock.getDelta();
  const dt = Math.min(rawDt, 0.5);

  updateCameraTween(dt);
  updateAnimations(dt);

  if (state.inspect) {
    updateWalk(dt);
  } else if (!cameraTween) {
    controls.update();
    // Keep panning within the car's vicinity and never let the orbit leave the studio cove.
    const t = controls.target;
    const tr = Math.hypot(t.x, t.z);
    if (tr > 2.0) {
      t.x *= 2.0 / tr;
      t.z *= 2.0 / tr;
    }
    t.y = clamp(t.y, 0.18, 1.85);
    const cr = Math.hypot(camera.position.x, camera.position.z);
    if (cr > 11.25) {
      const k = 11.25 / cr;
      camera.position.x *= k;
      camera.position.z *= k;
      camera.lookAt(t);
    }
  }
  updateFov(dt);

  renderer.render(scene, camera);
}

init().catch(showFallback);
