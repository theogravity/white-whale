import * as THREE from 'three';
import { seededRandom } from './utils.js';

function canvasTexture(canvas, { srgb = true, repeat = null, anisotropy = 8 } = {}) {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.anisotropy = anisotropy;
  if (repeat) {
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(repeat[0], repeat[1]);
  }
  tex.needsUpdate = true;
  return tex;
}

function rr(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

/** Tire sidewall + tread pattern, drawn as matching color and height maps. */
export function makeTireTextures() {
  const W = 1024;
  const H = 512;
  const color = document.createElement('canvas');
  color.width = W;
  color.height = H;
  const bump = document.createElement('canvas');
  bump.width = W;
  bump.height = H;
  const c = color.getContext('2d');
  const b = bump.getContext('2d');
  const rand = seededRandom(77);

  c.fillStyle = '#151718';
  c.fillRect(0, 0, W, H);
  b.fillStyle = '#7c7c7c';
  b.fillRect(0, 0, W, H);

  // Fine rubber grain.
  for (let i = 0; i < 9000; i++) {
    const x = rand() * W;
    const y = rand() * H;
    const v = 18 + Math.floor(rand() * 20);
    c.fillStyle = `rgba(${v},${v + 1},${v + 2},${0.25 + rand() * 0.35})`;
    c.fillRect(x, y, 1 + rand(), 1 + rand());
    const g = 105 + Math.floor(rand() * 45);
    b.fillStyle = `rgba(${g},${g},${g},0.3)`;
    b.fillRect(x, y, 1.5, 1.5);
  }

  // Sidewall ribs.
  const ribs = [
    [24, 1.5], [34, 1], [48, 2], [62, 1], [76, 1.5], [90, 1],
    [420, 1], [434, 1.5], [447, 1], [466, 1], [480, 2], [492, 1],
  ];
  for (const [y, w] of ribs) {
    c.strokeStyle = 'rgba(58,61,64,0.75)';
    c.lineWidth = w;
    c.beginPath();
    c.moveTo(0, y);
    c.lineTo(W, y);
    c.stroke();
    b.strokeStyle = 'rgba(190,190,190,0.65)';
    b.lineWidth = w;
    b.beginPath();
    b.moveTo(0, y);
    b.lineTo(W, y);
    b.stroke();
  }

  // Tread block lugs with sipes. Lathe v maps across the profile; middle band is tread.
  const treadTop = 122;
  const treadBottom = 390;
  const lugs = 64;
  const lugW = W / lugs;
  for (let row = 0; row < 4; row++) {
    const y0 = treadTop + (row * (treadBottom - treadTop)) / 4;
    const rowH = (treadBottom - treadTop) / 4;
    for (let i = 0; i < lugs; i++) {
      const offset = row % 2 ? lugW / 2 : 0;
      const x = i * lugW + offset;
      // Raised lug block.
      c.fillStyle = row % 2 ? '#202325' : '#1d2022';
      c.beginPath();
      c.moveTo(x + 2, y0 + 3);
      c.lineTo(x + lugW - 4, y0 + 3);
      c.lineTo(x + lugW + 1, y0 + rowH - 3);
      c.lineTo(x + 9, y0 + rowH - 3);
      c.closePath();
      c.fill();
      b.fillStyle = '#b4b4b4';
      b.beginPath();
      b.moveTo(x + 2, y0 + 3);
      b.lineTo(x + lugW - 4, y0 + 3);
      b.lineTo(x + lugW + 1, y0 + rowH - 3);
      b.lineTo(x + 9, y0 + rowH - 3);
      b.closePath();
      b.fill();
    }
    // Transverse groove.
    c.strokeStyle = '#050607';
    c.lineWidth = 5;
    c.beginPath();
    c.moveTo(0, y0);
    c.lineTo(W, y0);
    c.stroke();
    b.strokeStyle = '#1a1a1a';
    b.lineWidth = 5;
    b.beginPath();
    b.moveTo(0, y0);
    b.lineTo(W, y0);
    b.stroke();
  }

  // Sipes every other block.
  c.strokeStyle = 'rgba(5,6,7,0.85)';
  c.lineWidth = 2;
  for (let row = 0; row < 4; row++) {
    const y0 = treadTop + (row * (treadBottom - treadTop)) / 4;
    const rowH = (treadBottom - treadTop) / 4;
    for (let i = 0; i < lugs; i++) {
      const x = i * lugW + (row % 2 ? lugW / 2 : 0);
      if (i % 2 === 0) {
        c.beginPath();
        c.moveTo(x + 9, y0 + rowH * 0.35);
        c.lineTo(x + 13, y0 + rowH * 0.72);
        c.stroke();
      }
    }
  }

  // Sidewall lettering.
  c.save();
  c.fillStyle = 'rgba(125,130,134,0.88)';
  c.font = '600 19px Manrope, Arial, sans-serif';
  c.textBaseline = 'middle';
  const lettering = 'VALOIS  SPORT    235/50 R20  104V    M+S';
  for (let k = 0; k < 3; k++) {
    c.fillText(lettering, k * 346 + 10, 449);
    c.fillText(lettering, k * 346 + 10, 61);
  }
  c.font = '700 26px Space Grotesk, Arial, sans-serif';
  c.fillStyle = 'rgba(155,160,164,0.9)';
  for (let k = 0; k < 6; k++) {
    c.fillText('V', k * 180 + 72, 44);
  }
  c.restore();

  // Raised bars every few cm at tread edges.
  for (let i = 0; i < 40; i++) {
    const x = i * 25.6;
    b.fillStyle = 'rgba(210,210,210,0.45)';
    b.fillRect(x, treadBottom + 7, 9, 5);
  }

  const map = canvasTexture(color, { srgb: true });
  map.wrapS = THREE.RepeatWrapping;
  const bumpMap = canvasTexture(bump, { srgb: false });
  bumpMap.wrapS = THREE.RepeatWrapping;
  return { map, bumpMap };
}

/** Seamless diamond mesh pattern used behind grille and intakes. */
export function makeGrilleTexture() {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const g = canvas.getContext('2d');
  g.fillStyle = '#050607';
  g.fillRect(0, 0, size, size);
  g.strokeStyle = '#3b4046';
  g.lineWidth = 2.2;
  const step = 32;
  for (let i = -size; i < size * 2; i += step) {
    g.beginPath();
    g.moveTo(i, 0);
    g.lineTo(i + size, size);
    g.stroke();
    g.beginPath();
    g.moveTo(i, size);
    g.lineTo(i + size, 0);
    g.stroke();
  }
  g.fillStyle = '#757b82';
  for (let y = 0; y <= size; y += step) {
    for (let x = 0; x <= size; x += step) {
      g.beginPath();
      g.arc(x, y, 2.1, 0, Math.PI * 2);
      g.fill();
    }
  }
  const tex = canvasTexture(canvas, { srgb: true, repeat: [12, 5] });
  return tex;
}

/** Soft radial sprite for headlight and taillight bloom. */
export function makeGlowTexture(inner = 'rgba(255,255,255,1)', mid = 'rgba(255,255,255,0.32)') {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const g = canvas.getContext('2d');
  const grad = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0, inner);
  grad.addColorStop(0.16, mid);
  grad.addColorStop(0.48, 'rgba(255,255,255,0.07)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Soft contact shadow decal under the car with subtle tire patches. */
export function makeContactShadowTexture() {
  const W = 512;
  const H = 820;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const g = canvas.getContext('2d');
  g.clearRect(0, 0, W, H);
  const blobs = [
    [W * 0.5, H * 0.5, W * 0.46, H * 0.37, 0.52],
    [W * 0.31, H * 0.235, 78, 128, 0.75],
    [W * 0.69, H * 0.235, 78, 128, 0.75],
    [W * 0.31, H * 0.755, 78, 128, 0.75],
    [W * 0.69, H * 0.755, 78, 128, 0.75],
    [W * 0.5, H * 0.5, W * 0.33, H * 0.27, 0.42],
  ];
  // front of car (+Z) is at the bottom of the plane texture.
  for (const [cx, cy, rx, ry, alpha] of blobs) {
    g.save();
    g.translate(cx, cy);
    g.scale(rx, ry);
    const grad = g.createRadialGradient(0, 0, 0, 0, 0, 1);
    grad.addColorStop(0, `rgba(0,0,0,${alpha})`);
    grad.addColorStop(0.55, `rgba(0,0,0,${alpha * 0.58})`);
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = grad;
    g.beginPath();
    g.arc(0, 0, 1, 0, Math.PI * 2);
    g.fill();
    g.restore();
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Perforated leather bump pattern. */
export function makeLeatherBumpTexture() {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const g = canvas.getContext('2d');
  g.fillStyle = '#b8b8b8';
  g.fillRect(0, 0, size, size);
  const rand = seededRandom(12);
  for (let i = 0; i < 1400; i++) {
    const v = 155 + Math.floor(rand() * 55);
    g.fillStyle = `rgba(${v},${v},${v},0.3)`;
    g.fillRect(rand() * size, rand() * size, 2, 2);
  }
  for (let y = 4; y < size; y += 8) {
    for (let x = 4 + ((y / 8) % 2) * 4; x < size; x += 8) {
      const grad = g.createRadialGradient(x, y, 0, x, y, 2.1);
      grad.addColorStop(0, 'rgba(20,20,20,0.95)');
      grad.addColorStop(0.7, 'rgba(40,40,40,0.8)');
      grad.addColorStop(1, 'rgba(120,120,120,0)');
      g.fillStyle = grad;
      g.beginPath();
      g.arc(x, y, 2.1, 0, Math.PI * 2);
      g.fill();
    }
  }
  return canvasTexture(canvas, { srgb: false, repeat: [5, 5] });
}

/** Satin brushed-metal micro-scratch bump map for brake discs and trim. */
export function makeBrushedTexture() {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const g = canvas.getContext('2d');
  g.fillStyle = '#808080';
  g.fillRect(0, 0, size, size);
  const rand = seededRandom(5);
  for (let i = 0; i < 900; i++) {
    const y = rand() * size;
    const v = 90 + Math.floor(rand() * 80);
    g.strokeStyle = `rgba(${v},${v},${v},0.23)`;
    g.lineWidth = 0.7 + rand();
    g.beginPath();
    g.moveTo(rand() * size * 0.4, y);
    g.lineTo(size * 0.6 + rand() * size * 0.4, y + (rand() - 0.5) * 2);
    g.stroke();
  }
  return canvasTexture(canvas, { srgb: false, repeat: [2, 2] });
}

/** Digital instrument cluster. */
export function makeClusterTexture() {
  const W = 768;
  const H = 340;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const g = canvas.getContext('2d');

  const bg = g.createLinearGradient(0, 0, W, H);
  bg.addColorStop(0, '#050a0f');
  bg.addColorStop(0.55, '#08131c');
  bg.addColorStop(1, '#0b1720');
  g.fillStyle = bg;
  g.fillRect(0, 0, W, H);

  // Ambient glow.
  const glow = g.createRadialGradient(W * 0.5, H * 0.52, 10, W * 0.5, H * 0.52, 260);
  glow.addColorStop(0, 'rgba(90,170,220,0.24)');
  glow.addColorStop(1, 'rgba(90,170,220,0)');
  g.fillStyle = glow;
  g.fillRect(0, 0, W, H);

  // Top gear strip.
  g.font = '600 22px Manrope, Arial, sans-serif';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  const gears = ['P', 'R', 'N', 'D'];
  gears.forEach((gear, i) => {
    const x = W / 2 - 72 + i * 48;
    g.fillStyle = gear === 'D' ? '#9fe1ff' : 'rgba(190,205,215,0.45)';
    if (gear === 'D') {
      rr(g, x - 16, 20, 32, 30, 7);
      g.strokeStyle = 'rgba(140,216,255,0.85)';
      g.lineWidth = 2;
      g.stroke();
    }
    g.fillText(gear, x, 36);
  });

  // Speed readout.
  g.fillStyle = '#f2f7fa';
  g.font = '500 126px Space Grotesk, Arial, sans-serif';
  g.fillText('0', W / 2 - 6, H * 0.50);
  g.fillStyle = 'rgba(180,200,212,0.72)';
  g.font = '600 21px Manrope, Arial, sans-serif';
  g.fillText('km/h', W / 2 - 6, H * 0.74);

  // Left battery arc.
  const cxL = 140;
  const cy = H * 0.52;
  g.lineCap = 'round';
  g.strokeStyle = 'rgba(130,150,165,0.2)';
  g.lineWidth = 9;
  g.beginPath();
  g.arc(cxL, cy, 78, Math.PI * 0.72, Math.PI * 2.28);
  g.stroke();
  g.strokeStyle = '#8fdcff';
  g.shadowColor = '#6bc5ff';
  g.shadowBlur = 12;
  g.beginPath();
  g.arc(cxL, cy, 78, Math.PI * 0.72, Math.PI * (0.72 + 1.56 * 0.62));
  g.stroke();
  g.shadowBlur = 0;
  g.fillStyle = '#e8f5fd';
  g.font = '600 42px Space Grotesk, Arial, sans-serif';
  g.fillText('62', cxL, cy - 4);
  g.font = '600 15px Manrope, Arial, sans-serif';
  g.fillStyle = 'rgba(170,195,210,0.8)';
  g.fillText('% CHARGE', cxL, cy + 28);

  // Right range arc.
  const cxR = W - 140;
  g.strokeStyle = 'rgba(130,150,165,0.2)';
  g.lineWidth = 9;
  g.beginPath();
  g.arc(cxR, cy, 78, Math.PI * -0.28, Math.PI * 1.28);
  g.stroke();
  g.strokeStyle = '#e7edf0';
  g.beginPath();
  g.arc(cxR, cy, 78, Math.PI * -0.28, Math.PI * (1.28 - 0.72));
  g.stroke();
  g.fillStyle = '#eef5f9';
  g.font = '600 42px Space Grotesk, Arial, sans-serif';
  g.fillText('482', cxR, cy - 4);
  g.font = '600 15px Manrope, Arial, sans-serif';
  g.fillStyle = 'rgba(170,195,210,0.8)';
  g.fillText('km RANGE', cxR, cy + 28);

  // Bottom status line.
  g.fillStyle = '#86dcff';
  g.beginPath();
  g.arc(W / 2 - 50, H - 31, 4, 0, Math.PI * 2);
  g.fill();
  g.fillStyle = 'rgba(210,230,242,0.8)';
  g.font = '600 15px Manrope, Arial, sans-serif';
  g.fillText('READY  ·  COMFORT MODE', W / 2, H - 30);

  // Subtle interior border.
  g.strokeStyle = 'rgba(150,190,215,0.12)';
  g.lineWidth = 2;
  rr(g, 8, 8, W - 16, H - 16, 26);
  g.stroke();

  const tex = canvasTexture(canvas, { srgb: true });
  return tex;
}

/** Infotainment screen with map, trip data, and media card. */
export function makeScreenTexture() {
  const W = 1024;
  const H = 576;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const g = canvas.getContext('2d');

  g.fillStyle = '#071016';
  g.fillRect(0, 0, W, H);
  const bg = g.createLinearGradient(0, 0, W, H);
  bg.addColorStop(0, 'rgba(16,35,48,0.8)');
  bg.addColorStop(1, 'rgba(6,12,17,0.9)');
  g.fillStyle = bg;
  g.fillRect(0, 0, W, H);

  // Top status bar.
  g.fillStyle = 'rgba(220,235,245,0.88)';
  g.font = '600 20px Manrope, Arial, sans-serif';
  g.textBaseline = 'middle';
  g.textAlign = 'left';
  g.fillText('21:04', 104, 38);
  g.textAlign = 'right';
  g.fillStyle = 'rgba(180,200,212,0.8)';
  g.font = '500 18px Manrope, Arial, sans-serif';
  g.fillText('21°C  ·  CLEAR', W - 26, 38);

  // Left navigation rail.
  g.fillStyle = 'rgba(7,15,21,0.92)';
  rr(g, 16, 16, 68, H - 32, 20);
  g.fill();
  const icons = ['home', 'map', 'music', 'climate', 'car'];
  icons.forEach((name, i) => {
    const x = 50;
    const y = 82 + i * 70;
    if (i === 1) {
      g.fillStyle = 'rgba(143,220,255,0.18)';
      rr(g, 25, y - 24, 50, 50, 14);
      g.fill();
    }
    g.strokeStyle = i === 1 ? '#9fe1ff' : 'rgba(180,200,212,0.55)';
    g.fillStyle = g.strokeStyle;
    g.lineWidth = 2;
    g.beginPath();
    if (name === 'home') {
      g.moveTo(x - 10, y);
      g.lineTo(x, y - 10);
      g.lineTo(x + 10, y);
      g.lineTo(x + 10, y + 10);
      g.lineTo(x - 10, y + 10);
      g.closePath();
      g.stroke();
    } else if (name === 'map') {
      g.moveTo(x - 10, y - 8);
      g.lineTo(x - 3, y - 11);
      g.lineTo(x + 3, y - 6);
      g.lineTo(x + 10, y - 9);
      g.lineTo(x + 10, y + 9);
      g.lineTo(x + 3, y + 11);
      g.lineTo(x - 3, y + 6);
      g.lineTo(x - 10, y + 9);
      g.closePath();
      g.stroke();
    } else if (name === 'music') {
      g.beginPath();
      g.arc(x - 5, y + 7, 4, 0, Math.PI * 2);
      g.arc(x + 6, y + 3, 4, 0, Math.PI * 2);
      g.fill();
      g.beginPath();
      g.moveTo(x - 1, y + 7);
      g.lineTo(x - 1, y - 8);
      g.lineTo(x + 10, y - 11);
      g.lineTo(x + 10, y + 3);
      g.stroke();
    } else if (name === 'climate') {
      g.beginPath();
      g.moveTo(x, y - 11);
      g.lineTo(x, y + 11);
      g.moveTo(x - 9, y - 5);
      g.lineTo(x + 9, y + 5);
      g.moveTo(x - 9, y + 5);
      g.lineTo(x + 9, y - 5);
      g.stroke();
    } else {
      rr(g, x - 11, y - 8, 22, 16, 4);
      g.stroke();
      g.beginPath();
      g.arc(x - 6, y + 10, 3, 0, Math.PI * 2);
      g.arc(x + 6, y + 10, 3, 0, Math.PI * 2);
      g.fill();
    }
  });

  // Map panel.
  g.save();
  rr(g, 98, 60, 594, H - 80, 20);
  g.clip();
  const mapBg = g.createLinearGradient(98, 60, 692, H - 20);
  mapBg.addColorStop(0, '#0c1d29');
  mapBg.addColorStop(1, '#0f2631');
  g.fillStyle = mapBg;
  g.fillRect(98, 60, 594, H - 80);

  // City blocks.
  g.fillStyle = 'rgba(30,62,76,0.36)';
  const blocks = [
    [120, 90, 100, 74], [250, 86, 138, 60], [430, 100, 80, 100], [560, 88, 110, 90],
    [136, 210, 84, 110], [250, 196, 80, 80], [380, 232, 94, 120], [530, 230, 90, 74],
    [490, 350, 120, 90], [120, 370, 130, 80], [270, 392, 110, 70], [82, 496, 88, 60],
  ];
  for (const [x, y, w, h] of blocks) {
    g.fillStyle = 'rgba(31,64,78,0.38)';
    rr(g, x, y, w, h, 9);
    g.fill();
  }

  // Park + river.
  g.fillStyle = 'rgba(31,88,80,0.5)';
  g.beginPath();
  g.ellipse(580, 410, 86, 52, -0.25, 0, Math.PI * 2);
  g.fill();
  g.strokeStyle = 'rgba(50,122,168,0.65)';
  g.lineWidth = 26;
  g.lineCap = 'round';
  g.beginPath();
  g.moveTo(80, 292);
  g.bezierCurveTo(210, 250, 300, 340, 430, 314);
  g.bezierCurveTo(540, 292, 600, 312, 720, 268);
  g.stroke();

  // Street grid.
  g.lineWidth = 1.4;
  g.strokeStyle = 'rgba(110,150,175,0.32)';
  for (let i = 0; i < 9; i++) {
    g.beginPath();
    g.moveTo(80 + i * 76, 60);
    g.lineTo(80 + i * 76 - 80 + ((i % 3) - 1) * 20, 566);
    g.stroke();
  }
  for (let i = 0; i < 7; i++) {
    g.beginPath();
    g.moveTo(90, 84 + i * 74);
    g.lineTo(720, 70 + i * 78 + (i % 2) * 16);
    g.stroke();
  }
  g.lineWidth = 3.4;
  g.strokeStyle = 'rgba(150,190,212,0.5)';
  g.beginPath();
  g.moveTo(100, 500);
  g.bezierCurveTo(220, 440, 310, 420, 420, 350);
  g.bezierCurveTo(490, 304, 560, 220, 690, 180);
  g.stroke();
  g.beginPath();
  g.moveTo(180, 300);
  g.bezierCurveTo(300, 200, 430, 190, 690, 290);
  g.stroke();

  // Active route.
  g.shadowColor = '#69c9ff';
  g.shadowBlur = 16;
  g.strokeStyle = '#9ae4ff';
  g.lineWidth = 8;
  g.lineCap = 'round';
  g.lineJoin = 'round';
  g.beginPath();
  g.moveTo(238, 468);
  g.bezierCurveTo(300, 420, 330, 392, 386, 336);
  g.bezierCurveTo(448, 276, 520, 268, 588, 190);
  g.stroke();
  g.shadowBlur = 0;
  g.strokeStyle = 'rgba(255,255,255,0.9)';
  g.lineWidth = 2.5;
  g.stroke();

  // Car marker.
  g.fillStyle = '#071016';
  g.beginPath();
  g.arc(238, 468, 20, 0, Math.PI * 2);
  g.fill();
  g.fillStyle = '#e9f7ff';
  g.beginPath();
  g.arc(238, 468, 13, 0, Math.PI * 2);
  g.fill();
  g.fillStyle = '#0c74a6';
  g.beginPath();
  g.moveTo(238, 456);
  g.lineTo(246, 474);
  g.lineTo(238, 470);
  g.lineTo(230, 474);
  g.closePath();
  g.fill();

  // Destination pin.
  g.fillStyle = '#8fdcff';
  g.beginPath();
  g.arc(588, 176, 11, 0, Math.PI * 2);
  g.fill();
  g.fillStyle = '#0b2531';
  g.beginPath();
  g.arc(588, 176, 4.5, 0, Math.PI * 2);
  g.fill();

  // Map labels.
  g.fillStyle = 'rgba(195,220,235,0.65)';
  g.font = '600 15px Manrope, Arial, sans-serif';
  g.textAlign = 'left';
  g.fillText('RIVERSIDE', 130, 310);
  g.fillText('QUARTER', 480, 140);
  g.fillText('AVENUE DES PARCS', 390, 438);
  g.fillStyle = 'rgba(140,216,255,0.92)';
  g.font = '600 17px Manrope, Arial, sans-serif';
  g.fillText('Studio Valois', 608, 152);

  // Floating ETA pill.
  g.fillStyle = 'rgba(7,16,22,0.85)';
  rr(g, 118, 78, 186, 62, 16);
  g.fill();
  g.fillStyle = 'rgba(160,190,205,0.75)';
  g.font = '600 14px Manrope, Arial, sans-serif';
  g.fillText('ARRIVAL', 136, 99);
  g.fillStyle = '#e9f6fd';
  g.font = '600 25px Space Grotesk, Arial, sans-serif';
  g.fillText('08 min', 136, 123);
  g.restore();

  // Map border.
  g.strokeStyle = 'rgba(150,200,225,0.16)';
  g.lineWidth = 2;
  rr(g, 98, 60, 594, H - 80, 20);
  g.stroke();

  // Right cards.
  const rx = 714;
  const rw = W - rx - 22;

  g.fillStyle = 'rgba(18,34,44,0.9)';
  rr(g, rx, 60, rw, 146, 18);
  g.fill();
  g.fillStyle = 'rgba(160,190,205,0.65)';
  g.font = '600 13px Manrope, Arial, sans-serif';
  g.textAlign = 'left';
  g.fillText('VEHICLE', rx + 20, 86);
  g.fillStyle = '#f1f7fa';
  g.font = '600 28px Space Grotesk, Arial, sans-serif';
  g.fillText('VALOIS S7', rx + 20, 119);
  g.fillStyle = 'rgba(180,205,218,0.72)';
  g.font = '500 15px Manrope, Arial, sans-serif';
  g.fillText('Touring · 7 seats', rx + 20, 148);
  // Mini charge bar.
  g.fillStyle = 'rgba(255,255,255,0.1)';
  rr(g, rx + 20, 172, rw - 40, 8, 4);
  g.fill();
  g.fillStyle = '#8fdcff';
  rr(g, rx + 20, 172, (rw - 40) * 0.62, 8, 4);
  g.fill();

  // Climate card.
  g.fillStyle = 'rgba(18,34,44,0.9)';
  rr(g, rx, 220, (rw - 12) / 2, 114, 18);
  g.fill();
  rr(g, rx + (rw - 12) / 2 + 12, 220, (rw - 12) / 2, 114, 18);
  g.fill();
  g.fillStyle = 'rgba(160,190,205,0.65)';
  g.font = '600 12px Manrope, Arial, sans-serif';
  g.fillText('CLIMATE', rx + 16, 245);
  g.fillText('RANGE', rx + (rw - 12) / 2 + 28, 245);
  g.fillStyle = '#f0f7fb';
  g.font = '600 33px Space Grotesk, Arial, sans-serif';
  g.fillText('21°', rx + 16, 292);
  g.fillText('482', rx + (rw - 12) / 2 + 28, 292);
  g.fillStyle = 'rgba(160,190,205,0.7)';
  g.font = '500 13px Manrope, Arial, sans-serif';
  g.fillText('AUTO · 3 zones', rx + 16, 316);
  g.fillText('km remaining', rx + (rw - 12) / 2 + 28, 316);

  // Media card.
  g.fillStyle = 'rgba(18,34,44,0.9)';
  rr(g, rx, 348, rw, 142, 18);
  g.fill();
  // Album art placeholder.
  const art = g.createLinearGradient(rx + 18, 368, rx + 108, 458);
  art.addColorStop(0, '#234c65');
  art.addColorStop(0.55, '#8fdcff');
  art.addColorStop(1, '#1a2b34');
  g.fillStyle = art;
  rr(g, rx + 18, 368, 88, 88, 12);
  g.fill();
  g.fillStyle = 'rgba(7,16,22,0.6)';
  g.beginPath();
  g.arc(rx + 62, 410, 23, 0, Math.PI * 2);
  g.fill();
  g.fillStyle = '#8fdcff';
  g.beginPath();
  g.arc(rx + 62, 410, 7, 0, Math.PI * 2);
  g.fill();
  g.fillStyle = '#f0f7fb';
  g.font = '600 19px Space Grotesk, Arial, sans-serif';
  g.fillText('Northern Lines', rx + 120, 392);
  g.fillStyle = 'rgba(165,195,210,0.75)';
  g.font = '500 14px Manrope, Arial, sans-serif';
  g.fillText('Aurelia Sound', rx + 120, 417);
  // Equalizer.
  for (let i = 0; i < 14; i++) {
    const h = 8 + Math.abs(Math.sin(i * 1.37)) * 28;
    g.fillStyle = i < 8 ? '#8fdcff' : 'rgba(150,190,210,0.35)';
    rr(g, rx + 120 + i * 10, 448 - h, 5, h, 2.5);
    g.fill();
  }

  // Bottom status pill.
  g.fillStyle = 'rgba(18,34,44,0.9)';
  rr(g, rx, 506, rw, 40, 14);
  g.fill();
  g.fillStyle = 'rgba(180,205,218,0.78)';
  g.font = '500 14px Manrope, Arial, sans-serif';
  g.fillText('Cabin 21°  ·  Air quality  Excellent', rx + 18, 526);

  const tex = canvasTexture(canvas, { srgb: true });
  return tex;
}

/** European-style showroom plate. */
export function makePlateTexture(text = 'VL 700 S7') {
  const W = 640;
  const H = 136;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const g = canvas.getContext('2d');
  g.fillStyle = '#eef0ea';
  g.fillRect(0, 0, W, H);
  // Subtle aluminum plate texture.
  const grad = g.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, 'rgba(255,255,255,0.25)');
  grad.addColorStop(0.5, 'rgba(190,195,190,0.08)');
  grad.addColorStop(1, 'rgba(255,255,255,0.18)');
  g.fillStyle = grad;
  g.fillRect(0, 0, W, H);

  // EU blue band.
  g.fillStyle = '#173e8f';
  g.fillRect(0, 0, 56, H);
  g.fillStyle = '#f4d24b';
  for (let i = 0; i < 10; i++) {
    const a = (i / 10) * Math.PI * 2 - Math.PI / 2;
    g.beginPath();
    g.arc(28 + Math.cos(a) * 15, 31 + Math.sin(a) * 15, 2.1, 0, Math.PI * 2);
    g.fill();
  }
  g.fillStyle = '#ffffff';
  g.font = '700 27px Manrope, Arial, sans-serif';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillText('EU', 28, 101);

  // Plate border.
  g.strokeStyle = '#24282c';
  g.lineWidth = 5;
  rr(g, 3, 3, W - 6, H - 6, 12);
  g.stroke();
  // Region strip at right.
  g.fillStyle = '#173e8f';
  rr(g, W - 58, 0, 58, H, 0);
  g.fill();
  // Red seal motif.
  g.fillStyle = 'rgba(220,80,66,0.9)';
  g.beginPath();
  g.arc(W - 29, 42, 11, 0, Math.PI * 2);
  g.fill();
  g.fillStyle = '#f2f3ef';
  g.beginPath();
  g.arc(W - 29, 42, 5, 0, Math.PI * 2);
  g.fill();

  // Main registration.
  g.fillStyle = '#16191c';
  g.font = '700 76px Space Grotesk, Arial, sans-serif';
  g.textAlign = 'center';
  g.fillText(text, (W - 42) / 2 + 10, H / 2 + 5);
  g.strokeStyle = 'rgba(40,44,48,0.35)';
  g.lineWidth = 1.5;
  g.beginPath();
  g.moveTo(150, 22);
  g.lineTo(150, H - 22);
  g.moveTo(466, 22);
  g.lineTo(466, H - 22);
  g.stroke();

  const tex = canvasTexture(canvas, { srgb: true, anisotropy: 16 });
  return tex;
}

/** Small badge texture for wheel center caps. */
export function makeCapTexture() {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const g = canvas.getContext('2d');
  g.fillStyle = '#101214';
  g.beginPath();
  g.arc(64, 64, 62, 0, Math.PI * 2);
  g.fill();
  g.strokeStyle = '#c9cdd1';
  g.lineWidth = 4;
  g.beginPath();
  g.arc(64, 64, 52, 0, Math.PI * 2);
  g.stroke();
  g.beginPath();
  g.moveTo(42, 44);
  g.lineTo(64, 86);
  g.lineTo(86, 44);
  g.moveTo(50, 44);
  g.lineTo(64, 70);
  g.lineTo(78, 44);
  g.strokeStyle = '#e7eaed';
  g.lineWidth = 7;
  g.lineCap = 'square';
  g.stroke();
  return canvasTexture(canvas, { srgb: true });
}

/** Subtle perforation-free leather grain. */
export function makeLeatherGrainTexture() {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const g = canvas.getContext('2d');
  g.fillStyle = '#808080';
  g.fillRect(0, 0, size, size);
  const rand = seededRandom(31);
  for (let i = 0; i < 4200; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const v = 98 + Math.floor(rand() * 56);
    g.fillStyle = `rgba(${v},${v},${v},0.28)`;
    g.beginPath();
    g.ellipse(x, y, 1.2 + rand() * 1.8, 0.8 + rand(), rand() * Math.PI, 0, Math.PI * 2);
    g.fill();
  }
  for (let i = 0; i < 240; i++) {
    g.strokeStyle = 'rgba(50,50,50,0.14)';
    g.lineWidth = 0.6;
    const x = rand() * size;
    const y = rand() * size;
    g.beginPath();
    g.moveTo(x, y);
    g.lineTo(x + (rand() - 0.5) * 16, y + (rand() - 0.5) * 16);
    g.stroke();
  }
  return canvasTexture(canvas, { srgb: false, repeat: [3, 3] });
}

/** Circular studio plinth surface with fine concentric grooves. */
export function makePlinthTexture() {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const g = canvas.getContext('2d');
  const grad = g.createRadialGradient(size / 2, size / 2, 20, size / 2, size / 2, size / 2);
  grad.addColorStop(0, '#cfd2d4');
  grad.addColorStop(0.65, '#c8cbcd');
  grad.addColorStop(0.9, '#bfc2c4');
  grad.addColorStop(1, '#aeb2b5');
  g.fillStyle = grad;
  g.fillRect(0, 0, size, size);
  const rand = seededRandom(19);
  for (let r = 40; r < size / 2; r += 2.2) {
    const alpha = 0.035 + rand() * 0.055;
    g.strokeStyle = `rgba(${rand() > 0.5 ? 255 : 60},${rand() > 0.5 ? 255 : 64},${rand() > 0.5 ? 255 : 68},${alpha})`;
    g.lineWidth = 0.8 + rand() * 0.7;
    g.beginPath();
    g.arc(size / 2, size / 2, r, 0, Math.PI * 2);
    g.stroke();
  }
  // Sparse radial dash marks for a subtle machined feel.
  for (let i = 0; i < 48; i++) {
    const a = (i / 48) * Math.PI * 2;
    g.strokeStyle = 'rgba(255,255,255,0.07)';
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(size / 2 + Math.cos(a) * 80, size / 2 + Math.sin(a) * 80);
    g.lineTo(size / 2 + Math.cos(a) * 505, size / 2 + Math.sin(a) * 505);
    g.stroke();
  }
  // Two fine accent rings.
  g.strokeStyle = 'rgba(70,76,82,0.22)';
  g.lineWidth = 3;
  g.beginPath();
  g.arc(size / 2, size / 2, 476, 0, Math.PI * 2);
  g.stroke();
  const tex = canvasTexture(canvas, { srgb: true, anisotropy: 16 });
  return tex;
}
