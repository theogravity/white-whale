import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { chromium } from 'playwright-core';

const PORT = 4173;
const externalURL = process.env.SHOWROOM_URL || '';
const baseURL = externalURL || `http://127.0.0.1:${PORT}/`;

const CHROME_CANDIDATES = [
  process.env.CHROME_PATH,
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
].filter(Boolean);
const executablePath = CHROME_CANDIDATES.find((p) => existsSync(p));

function assert(condition, message) {
  if (!condition) throw new Error(`Assertion failed: ${message}`);
}

async function waitForURL(url, timeoutMs = 20000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch {
      /* server still starting */
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error(`Server did not become ready at ${url}`);
}

let server = null;
if (!externalURL) {
  const viteBin = process.platform === 'win32' ? 'vite.cmd' : 'vite';
  server = spawn(viteBin, ['--host', '127.0.0.1', '--port', String(PORT), '--strictPort', '--bypass-lock'], {
    stdio: ['ignore', 'ignore', 'pipe'],
    env: process.env,
  });
  let serverError = '';
  server.stderr.on('data', (chunk) => { serverError += chunk; });
  server.on('error', (error) => { serverError += error.message; });
  process.on('exit', () => {
    if (serverError && server.exitCode && server.exitCode !== 0) console.error(serverError);
  });
  await waitForURL(baseURL);
}

let browser;
let failure = null;
const consoleErrors = [];
const pageErrors = [];
const results = {};

try {
  browser = await chromium.launch({
    executablePath,
    headless: true,
    args: [
      '--no-sandbox',
      '--use-gl=angle',
      '--use-angle=swiftshader',
      '--enable-unsafe-swiftshader',
      '--ignore-gpu-blocklist',
    ],
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  page.on('console', (m) => {
    if (m.type() === 'error') consoleErrors.push(m.text());
  });
  page.on('pageerror', (e) => pageErrors.push(e.message));

  await page.goto(baseURL, { waitUntil: 'load' });
  await page.waitForFunction(() => window.__showroom?.telemetry().ready, null, { timeout: 45000 });
  await page.addStyleTag({ content: '*,*::before,*::after{transition:none!important;animation:none!important}' });

  const T = () => page.evaluate(() => window.__showroom.telemetry());
  const waitTelemetry = (predicate, arg, timeout = 30000) =>
    page.waitForFunction(predicate, arg, { timeout });
  const waitView = async (view) => {
    await waitTelemetry((v) => {
      const t = window.__showroom.telemetry();
      return t.activeView === v && !t.tweening;
    }, view);
    await page.waitForTimeout(250);
  };
  const distanceFromTarget = (t) =>
    Math.hypot(...t.camera.position.map((v, i) => v - t.camera.target[i]));

  // ---------------------------------------------------------------- Camera
  for (const view of ['front', 'profile', 'rear', 'back', 'cabin', 'hero']) {
    await page.click(`[data-action="view"][data-view="${view}"]`);
    await waitView(view);
    const t = await T();
    assert(t.camera.position.every(Number.isFinite), `finite camera for view ${view}`);
    assert(distanceFromTarget(t) > 0.4, `camera framed for view ${view}`);
  }
  const d0 = distanceFromTarget(await T());
  await page.click('[data-action="zoom-in"]');
  await page.waitForTimeout(180);
  const d1 = distanceFromTarget(await T());
  assert(d1 < d0 - 0.02, 'zoom in moves camera closer');
  await page.click('[data-action="zoom-out"]');
  await page.waitForTimeout(180);
  const d2 = distanceFromTarget(await T());
  assert(d2 > d1 + 0.02, 'zoom out moves camera farther');
  results.camera = { views: 6, zoom: [+d0.toFixed(2), +d1.toFixed(2), +d2.toFixed(2)] };

  // ----------------------------------------------------------------- Doors
  for (const key of ['fl', 'fr', 'rl', 'rr']) {
    await page.click(`[data-action="door"][data-door="${key}"]`);
    await waitTelemetry((k) => {
      const t = window.__showroom.telemetry();
      return t.doors[k] && t.doorProgress[k] > 0.95 && Math.abs(t.doorAngles[k]) > 0.8;
    }, key);
  }
  assert((await page.textContent('#openCount')).trim() === '4 / 5 open', 'open-count reflects four doors');
  const doorBtnPressed = await page.getAttribute('[data-action="door"][data-door="fl"]', 'aria-pressed');
  assert(doorBtnPressed === 'true', 'open door button exposes aria-pressed');

  await page.click('[data-action="hatch"]');
  await waitTelemetry(() => {
    const t = window.__showroom.telemetry();
    return t.hatch && t.hatchProgress > 0.95 && t.hatchAngle > 0.9;
  });
  assert((await page.textContent('#openCount')).trim() === '5 / 5 open', 'open-count includes hatch');
  await page.click('[data-action="hatch"]');
  await waitTelemetry(() => {
    const t = window.__showroom.telemetry();
    return !t.hatch && t.hatchProgress < 0.01 && Math.abs(t.hatchAngle) < 0.01;
  });
  for (const key of ['fl', 'fr', 'rl', 'rr']) {
    await page.click(`[data-action="door"][data-door="${key}"]`);
  }
  await waitTelemetry(() => {
    const t = window.__showroom.telemetry();
    return ['fl', 'fr', 'rl', 'rr'].every((k) => !t.doors[k] && t.doorProgress[k] < 0.01 && Math.abs(t.doorAngles[k]) < 0.01);
  });
  assert((await page.textContent('#openCount')).trim() === 'All closed', 'open-count resets to closed');
  results.doors = { sideDoors: 4, hatch: 'open/close' };

  // ------------------------------------------------------------- Steering
  const setSlider = async (value) => {
    await page.locator('#steerSlider').evaluate((el, v) => {
      el.value = String(v);
      el.dispatchEvent(new Event('input', { bubbles: true }));
    }, value);
  };
  await page.click('[data-action="steer-left"]');
  await page.click('[data-action="steer-left"]');
  assert((await T()).steer === 20, 'steer-left nudges state to +20 deg (left)');
  assert((await page.inputValue('#steerSlider')) === '-20', 'slider thumb moves left for a left turn');
  assert((await page.textContent('#steerValue')).trim() === 'L 20°', 'steer readout says L 20°');
  await waitTelemetry(() => window.__showroom.telemetry().frontWheelAngle > 0.3);
  await page.click('[data-action="steer-right"]');
  await page.click('[data-action="steer-right"]');
  await page.click('[data-action="steer-right"]');
  assert((await T()).steer === -10, 'steer-right nudges state to -10 deg (right)');
  assert((await page.textContent('#steerValue')).trim() === 'R 10°', 'steer readout says R 10°');
  await waitTelemetry(() => window.__showroom.telemetry().frontWheelAngle < -0.15);

  await setSlider(-30);
  assert((await T()).steer === 30, 'left end of slider maps to +30 deg (left)');
  await waitTelemetry(() => window.__showroom.telemetry().frontWheelAngle > 0.5);
  await setSlider(30);
  assert((await T()).steer === -30, 'right end of slider maps to -30 deg (right)');
  await waitTelemetry(() => window.__showroom.telemetry().frontWheelAngle < -0.5);
  await setSlider(0);
  await waitTelemetry(() => Math.abs(window.__showroom.telemetry().steerDeg) < 0.05);
  results.steering = { buttons: '±10° steps', slider: 'left/right aligned' };

  // --------------------------------------------------------------- Lights
  await page.click('[data-action="headlights"]');
  assert((await T()).headlights === true, 'headlights state on');
  assert((await page.getAttribute('[data-action="headlights"]', 'aria-pressed')) === 'true', 'headlights aria-pressed on');
  await waitTelemetry(() => window.__showroom.telemetry().headIntensity > 25.5);
  await page.click('[data-action="headlights"]');
  assert((await T()).headlights === false, 'headlights state off');
  await waitTelemetry(() => window.__showroom.telemetry().headIntensity < 0.2);

  await page.click('[data-action="taillights"]');
  assert((await T()).taillights === true, 'taillights state on');
  await waitTelemetry(() => window.__showroom.telemetry().tailIntensity > 2.8);
  await page.click('[data-action="taillights"]');
  assert((await T()).taillights === false, 'taillights state off');
  await waitTelemetry(() => window.__showroom.telemetry().tailIntensity < 0.2);
  results.lights = { headLED: 'on/off', tailLED: 'on/off' };

  // ------------------------------------------------------------- Exploded
  await page.click('[data-action="explode"]');
  await waitTelemetry(() => {
    const t = window.__showroom.telemetry();
    return t.explode && t.explodeProgress > 0.99 && t.roofOffsetY > 0.2 && t.frontBumperOffsetZ > 0.25 && t.wheelOffsetX > 0.15;
  });
  const exp = await T();
  await page.click('[data-action="explode"]');
  await waitTelemetry(() => {
    const t = window.__showroom.telemetry();
    return !t.explode && t.explodeProgress < 0.01 && t.roofOffsetY < 0.01 && Math.abs(t.frontBumperOffsetZ) < 0.01 && Math.abs(t.wheelOffsetX) < 0.01;
  });
  results.exploded = {
    roof: +exp.roofOffsetY.toFixed(2),
    frontBumper: +exp.frontBumperOffsetZ.toFixed(2),
    wheel: +exp.wheelOffsetX.toFixed(2),
  };

  // ------------------------------------------------------------ Turntable
  await page.click('[data-action="turntable"]');
  const a0 = (await T()).turntableAngle;
  await page.waitForFunction((a) => Math.abs(window.__showroom.telemetry().turntableAngle - a) > 0.06, a0, { timeout: 15000 });
  await page.click('[data-action="turntable"]');
  assert((await T()).turntable === false, 'turntable paused');
  const aPaused = (await T()).turntableAngle;
  await page.waitForTimeout(450);
  const aStill = (await T()).turntableAngle;
  assert(Math.abs(aStill - aPaused) < 0.005, 'paused turntable stops rotating');
  results.turntable = { rotated: +(aStill - a0).toFixed(2), pausedDelta: +(aStill - aPaused).toFixed(4) };

  // ----------------------------------------------------------- Walk mode
  await page.click('[data-action="walk"]');
  await waitTelemetry(() => {
    const t = window.__showroom.telemetry();
    return t.walk && t.camera.fov === 58 && Math.abs(t.camera.position[1] - 1.64) < 0.01;
  });
  assert((await page.getAttribute('#walkHud', 'aria-hidden')) === 'false', 'walk HUD shown');
  const walkStart = (await T()).walkPosition;
  await page.keyboard.down('KeyW');
  await page.waitForTimeout(700);
  await page.keyboard.up('KeyW');
  let wt = await T();
  const walked = Math.hypot(wt.walkPosition[0] - walkStart[0], wt.walkPosition[2] - walkStart[2]);
  assert(walked > 0.15, 'W moves the walk-mode camera');

  const box = await page.locator('#scene').boundingBox();
  const yaw0 = wt.walkYaw;
  const pitch0 = wt.walkPitch;
  await page.mouse.move(box.x + 500, box.y + 430);
  await page.mouse.down();
  await page.mouse.move(box.x + 620, box.y + 380, { steps: 6 });
  await page.mouse.up();
  wt = await T();
  assert(Math.abs(wt.walkYaw - yaw0) > 0.1, 'drag changes walk yaw');
  assert(Math.abs(wt.walkPitch - pitch0) > 0.03, 'drag changes walk pitch');

  await page.keyboard.press('Escape');
  await waitTelemetry(() => {
    const t = window.__showroom.telemetry();
    return !t.walk && !t.tweening && t.activeView === 'hero';
  });
  results.walk = { entered: true, moved: +walked.toFixed(2), yawDelta: +(wt.walkYaw - yaw0).toFixed(2) };

  // ---------------------------------------------------------------- Reset
  await page.click('[data-action="door"][data-door="fr"]');
  await page.click('[data-action="door"][data-door="rr"]');
  await page.click('[data-action="hatch"]');
  await page.click('[data-action="headlights"]');
  await page.click('[data-action="taillights"]');
  await page.click('[data-action="explode"]');
  await page.click('[data-action="turntable"]');
  await setSlider(-20);
  await page.click('[data-action="view"][data-view="rear"]');
  await waitView('rear');
  const dirty = await T();
  assert(dirty.doors.fr && dirty.doors.rr && dirty.hatch && dirty.headlights && dirty.taillights && dirty.explode && dirty.turntable && dirty.steer === 20, 'state dirtied before reset');
  await page.click('[data-action="reset"]');
  await waitTelemetry(() => {
    const t = window.__showroom.telemetry();
    return !t.tweening
      && t.activeView === 'hero'
      && !t.walk
      && ['fl', 'fr', 'rl', 'rr'].every((k) => !t.doors[k] && t.doorProgress[k] < 0.01 && Math.abs(t.doorAngles[k]) < 0.01)
      && !t.hatch && t.hatchProgress < 0.01 && Math.abs(t.hatchAngle) < 0.01
      && Math.abs(t.steer) < 0.1 && Math.abs(t.steerDeg) < 0.1 && Math.abs(t.frontWheelAngle) < 0.01
      && !t.headlights && t.headIntensity < 0.2
      && !t.taillights && t.tailIntensity < 0.2
      && !t.explode && t.explodeProgress < 0.01 && t.roofOffsetY < 0.01
      && !t.turntable && Math.abs(t.turntableAngle) < 0.02;
  });
  const clean = await T();
  assert(Math.hypot(clean.camera.position[0] - 5.45, clean.camera.position[1] - 2.3, clean.camera.position[2] - 6.6) < 0.05, 'reset restores hero camera');
  assert((await page.textContent('#openCount')).trim() === 'All closed', 'reset restores closed-door summary');
  assert((await page.getAttribute('[data-action="turntable"]', 'aria-pressed')) === 'false', 'reset restores aria-pressed off');
  assert((await page.inputValue('#steerSlider')) === '0', 'reset restores steer slider');
  results.reset = { view: clean.activeView, angle: +clean.turntableAngle.toFixed(4), doorsClosed: true };

  // ----------------------------------------------------------- UI chrome
  await page.click('#panelToggle');
  assert(await page.evaluate(() => document.getElementById('app').classList.contains('panel-collapsed')), 'panel collapses');
  assert((await page.getAttribute('#panelToggle', 'aria-expanded')) === 'false', 'panel toggle aria-expanded false');
  await page.click('#panelToggle');
  assert(await page.evaluate(() => !document.getElementById('app').classList.contains('panel-collapsed')), 'panel expands again');

  assert(pageErrors.length === 0, `no page errors (got ${pageErrors.join(' | ')})`);
  assert(consoleErrors.length === 0, `no console errors (got ${consoleErrors.join(' | ')})`);
  results.errors = { page: pageErrors.length, console: consoleErrors.length };
} catch (error) {
  failure = error;
  results.errors = { page: pageErrors, console: consoleErrors };
} finally {
  if (browser) await browser.close().catch(() => {});
  if (server) {
    server.kill();
    await new Promise((r) => setTimeout(r, 150));
  }
}

console.log(JSON.stringify(results, null, 2));
if (failure) {
  console.error(failure.message);
  process.exitCode = 1;
} else {
  console.log('SMOKE PASS — all showroom interactions verified.');
}
