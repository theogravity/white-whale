import * as THREE from 'three';
import { canvasTexture, radialGlowTexture, roundRectPath } from './utils.js';

function spacedText(ctx, text, cx, y, spacing, align = 'center') {
  const chars = [...text];
  let width = 0;
  const widths = chars.map((ch) => {
    const w = ctx.measureText(ch).width;
    width += w;
    return w;
  });
  width += spacing * (chars.length - 1);
  let x = align === 'center' ? cx - width / 2 : cx;
  for (let i = 0; i < chars.length; i++) {
    ctx.fillText(chars[i], x, y);
    x += widths[i] + spacing;
  }
}

function flakeNormalTexture() {
  const size = 256;
  const data = new Uint8Array(size * size * 4);
  let seed = 92371;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0xffffffff;
  };
  for (let i = 0; i < size * size; i++) {
    const nx = 128 + (rand() - 0.5) * 46;
    const ny = 128 + (rand() - 0.5) * 46;
    data[i * 4] = nx;
    data[i * 4 + 1] = ny;
    data[i * 4 + 2] = 255;
    data[i * 4 + 3] = 255;
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(11, 11);
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

function leatherBumpTexture() {
  return canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#7d7d7d';
    ctx.fillRect(0, 0, w, h);
    let seed = 7123;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return seed / 2147483647;
    };
    for (let i = 0; i < 2600; i++) {
      const x = rand() * w;
      const y = rand() * h;
      const r = 1 + rand() * 2.2;
      const v = Math.floor(90 + rand() * 90);
      ctx.fillStyle = `rgba(${v},${v},${v},${0.16 + rand() * 0.22})`;
      ctx.beginPath();
      ctx.ellipse(x, y, r * 1.4, r, rand() * Math.PI, 0, Math.PI * 2);
      ctx.fill();
    }
  }, { srgb: false, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping });
}

function perforatedBumpTexture() {
  return canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#b8b8b8';
    ctx.fillRect(0, 0, w, h);
    const step = 16;
    for (let y = step / 2; y < h; y += step) {
      for (let x = step / 2; x < w; x += step) {
        const ox = (Math.round(y / step) % 2) * (step / 2);
        ctx.fillStyle = '#3d3d3d';
        ctx.beginPath();
        ctx.arc(x + ox, y, 3.3, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = 'rgba(255,255,255,0.25)';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
  }, { srgb: false, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping });
}

function fineGrainBump() {
  return canvasTexture(128, 128, (ctx, w, h) => {
    const img = ctx.createImageData(w, h);
    let seed = 4481;
    for (let i = 0; i < w * h; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const v = 96 + (seed >>> 24) * 0.25;
      img.data[i * 4] = v;
      img.data[i * 4 + 1] = v;
      img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, { srgb: false, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping });
}

function tireTreadBump() {
  // v runs across the tire profile (bead -> tread -> bead). Tread occupies the middle.
  return canvasTexture(1024, 512, (ctx, w, h) => {
    ctx.fillStyle = '#7b7b7b';
    ctx.fillRect(0, 0, w, h);
    const top = 172;
    const bottom = 340;
    // Raised tread ribs.
    ctx.fillStyle = '#b8b8b8';
    ctx.fillRect(0, top + 6, w, 40);
    ctx.fillRect(0, top + 62, w, 46);
    ctx.fillRect(0, top + 122, w, 40);
    // Circumferential grooves.
    ctx.fillStyle = '#2e2e2e';
    ctx.fillRect(0, top, w, 6);
    ctx.fillRect(0, top + 46, w, 16);
    ctx.fillRect(0, top + 108, w, 14);
    ctx.fillRect(0, top + 162, w, 6);
    // Lateral sipes & shoulder blocks, repeating every 32 px around the circumference.
    ctx.lineCap = 'round';
    for (let i = 0; i < 32; i++) {
      const x = i * 32;
      ctx.strokeStyle = '#252525';
      ctx.lineWidth = 5;
      // Shoulder lugs.
      ctx.beginPath();
      ctx.moveTo(x + 4, top + 7);
      ctx.lineTo(x + 18, top + 45);
      ctx.moveTo(x + 16, top + 7);
      ctx.lineTo(x + 2, top + 45);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(x + 12, top + 123);
      ctx.lineTo(x + 26, top + 161);
      ctx.moveTo(x + 24, top + 123);
      ctx.lineTo(x + 10, top + 161);
      ctx.stroke();
      // Center rib diagonal sipes.
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(x + (i % 2 ? 2 : 22), top + 63);
      ctx.lineTo(x + (i % 2 ? 23 : 3), top + 107);
      ctx.stroke();
      // Tiny dark notches at the very edge.
      ctx.fillStyle = '#363636';
      ctx.fillRect(x + 14, top + 1, 5, top + 4);
      ctx.fillRect(x + 14, top + 165, 5, 5);
    }
  }, { srgb: false, wrapS: THREE.RepeatWrapping, wrapT: THREE.ClampToEdgeWrapping });
}

function tireSidewallTexture() {
  return canvasTexture(2048, 160, (ctx, w, h) => {
    ctx.fillStyle = '#101113';
    ctx.fillRect(0, 0, w, h);
    // Subtle raised rings.
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, 'rgba(0,0,0,0)');
    grad.addColorStop(0.14, 'rgba(60,63,68,0.55)');
    grad.addColorStop(0.2, 'rgba(20,21,23,0)');
    grad.addColorStop(0.8, 'rgba(20,21,23,0)');
    grad.addColorStop(0.86, 'rgba(60,63,68,0.55)');
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    for (let i = 0; i < 3; i++) {
      const cx = 341 + i * 683;
      if (i === 1) {
        ctx.fillStyle = '#6d7075';
        ctx.font = '800 48px Arial, Helvetica, sans-serif';
        spacedText(ctx, 'AURELIA', cx, 92, 16);
        ctx.fillStyle = '#55585d';
        ctx.font = '600 21px Arial, Helvetica, sans-serif';
        spacedText(ctx, 'SPORT  255/45 R20  105Y XL', cx, 126, 5);
      } else {
        ctx.fillStyle = '#55585d';
        ctx.font = '700 24px Arial, Helvetica, sans-serif';
        spacedText(ctx, 'AURELIA  ·  GRAND TOURING  ·  M+S', cx, 96, 7);
        ctx.fillStyle = '#3f4247';
        ctx.font = '600 18px Arial, Helvetica, sans-serif';
        spacedText(ctx, 'TREADWEAR 320   TRACTION AA   TEMPERATURE A', cx, 128, 4);
      }
    }
  }, { srgb: true, wrapS: THREE.RepeatWrapping, wrapT: THREE.ClampToEdgeWrapping });
}

function brakeDiscTexture() {
  return canvasTexture(512, 512, (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    const cx = w / 2;
    const cy = h / 2;
    ctx.fillStyle = '#3a3d41';
    ctx.beginPath();
    ctx.arc(cx, cy, 250, 0, Math.PI * 2);
    ctx.fill();
    // Brushed rings.
    for (let r = 250; r > 110; r -= 3) {
      const v = 60 + Math.round(Math.sin(r * 0.83) * 9 + Math.random() * 7);
      ctx.strokeStyle = `rgba(${v + 28},${v + 30},${v + 33},0.55)`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
    }
    // Drilled cooling holes.
    for (let ring = 0; ring < 4; ring++) {
      const rad = 142 + ring * 25;
      const n = 22 + ring * 4;
      for (let i = 0; i < n; i++) {
        const a = (i / n) * Math.PI * 2 + ring * 0.13;
        const x = cx + Math.cos(a) * rad;
        const y = cy + Math.sin(a) * rad;
        ctx.fillStyle = '#0b0c0e';
        ctx.beginPath();
        ctx.arc(x, y, 4.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = 'rgba(190,195,200,0.32)';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }
    // Hub hat.
    ctx.fillStyle = '#272a2e';
    ctx.beginPath();
    ctx.arc(cx, cy, 108, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#55595e';
    ctx.lineWidth = 6;
    ctx.stroke();
    for (let i = 0; i < 5; i++) {
      const a = (i / 5) * Math.PI * 2 - Math.PI / 2;
      ctx.fillStyle = '#0a0b0d';
      ctx.beginPath();
      ctx.arc(cx + Math.cos(a) * 62, cy + Math.sin(a) * 62, 12, 0, Math.PI * 2);
      ctx.fill();
    }
  }, { srgb: true });
}

function licensePlateTexture() {
  return canvasTexture(520, 116, (ctx, w, h) => {
    ctx.fillStyle = '#eff0ed';
    ctx.fillRect(0, 0, w, h);
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, 'rgba(255,255,255,0.35)');
    grad.addColorStop(0.5, 'rgba(255,255,255,0)');
    grad.addColorStop(1, 'rgba(0,0,0,0.12)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);
    // EU blue band.
    ctx.fillStyle = '#173f9a';
    ctx.fillRect(0, 0, 54, h);
    const sx = 27;
    const sy = 40;
    ctx.fillStyle = '#ffd45a';
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * Math.PI * 2;
      ctx.beginPath();
      ctx.arc(sx + Math.cos(a) * 15, sy + Math.sin(a) * 15, 2.3, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = '#ffffff';
    ctx.font = '700 26px Arial, Helvetica, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('AUR', 27, 100);
    ctx.textAlign = 'left';
    ctx.fillStyle = '#14161a';
    ctx.font = '800 68px Arial, Helvetica, sans-serif';
    ctx.fillText('A7', 96, 86);
    ctx.fillStyle = '#173f9a';
    roundRectPath(ctx, 193, 46, 24, 20, 3);
    ctx.fill();
    ctx.fillStyle = '#173f9a';
    roundRectPath(ctx, 207, 26, 24, 20, 3);
    ctx.fill();
    ctx.fillStyle = '#14161a';
    ctx.fillText('GT', 258, 86);
    // Plate frame edge.
    ctx.strokeStyle = 'rgba(15,17,20,0.55)';
    ctx.lineWidth = 6;
    ctx.strokeRect(3, 3, w - 6, h - 6);
  }, { srgb: true });
}

function wordmarkTexture() {
  return canvasTexture(1024, 160, (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    ctx.font = '700 86px Arial, Helvetica, sans-serif';
    const g = ctx.createLinearGradient(0, 30, 0, 130);
    g.addColorStop(0, '#ffffff');
    g.addColorStop(0.42, '#c9ced3');
    g.addColorStop(0.55, '#8d949b');
    g.addColorStop(1, '#e3e6e9');
    ctx.fillStyle = g;
    ctx.shadowColor = 'rgba(0,0,0,0.55)';
    ctx.shadowBlur = 6;
    ctx.shadowOffsetY = 3;
    spacedText(ctx, 'AURELIA', w / 2, 115, 38);
  }, { srgb: true });
}

function infotainmentTexture() {
  return canvasTexture(1024, 512, (ctx, w, h) => {
    // Deep night-mode map UI.
    const bg = ctx.createLinearGradient(0, 0, w, h);
    bg.addColorStop(0, '#0b1119');
    bg.addColorStop(1, '#131d2a');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Map field.
    const mapX = 92;
    const mapY = 26;
    const mapW = 590;
    const mapH = 460;
    ctx.save();
    roundRectPath(ctx, mapX, mapY, mapW, mapH, 28);
    ctx.clip();
    const mg = ctx.createLinearGradient(mapX, mapY, mapX + mapW, mapY + mapH);
    mg.addColorStop(0, '#152638');
    mg.addColorStop(1, '#0d1724');
    ctx.fillStyle = mg;
    ctx.fillRect(mapX, mapY, mapW, mapH);
    // City blocks.
    for (let i = 0; i < 8; i++) {
      for (let j = 0; j < 6; j++) {
        ctx.fillStyle = `rgba(44, 68, 92, ${0.22 + ((i * 7 + j * 3) % 5) * 0.045})`;
        roundRectPath(ctx, mapX + 24 + i * 76, mapY + 20 + j * 74, 44 + ((i + j) % 3) * 8, 34 + ((i * 2 + j) % 3) * 7, 8);
        ctx.fill();
      }
    }
    // Roads.
    ctx.strokeStyle = '#294359';
    ctx.lineWidth = 9;
    for (let i = 0; i < 4; i++) {
      ctx.beginPath();
      ctx.moveTo(mapX - 20, mapY + 70 + i * 110);
      ctx.bezierCurveTo(mapX + 160, mapY + 40 + i * 120, mapX + 350, mapY + 130 + i * 100, mapX + mapW + 30, mapY + 60 + i * 105);
      ctx.stroke();
    }
    ctx.strokeStyle = '#33526d';
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(mapX + 90, mapY - 10);
    ctx.bezierCurveTo(mapX + 60, mapY + 200, mapX + 210, mapY + 250, mapX + 170, mapY + mapH + 20);
    ctx.moveTo(mapX + 380, mapY - 10);
    ctx.bezierCurveTo(mapX + 340, mapY + 150, mapX + 460, mapY + 330, mapX + 440, mapY + mapH + 20);
    ctx.stroke();
    // Navigation route.
    const route = ctx.createLinearGradient(mapX + 120, mapY + mapH, mapX + 400, mapY + 110);
    route.addColorStop(0, '#4f9cff');
    route.addColorStop(1, '#9ed8ff');
    ctx.strokeStyle = route;
    ctx.lineWidth = 13;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(mapX + 165, mapY + mapH - 20);
    ctx.bezierCurveTo(mapX + 190, mapY + 300, mapX + 330, mapY + 250, mapX + 355, mapY + 160);
    ctx.stroke();
    ctx.strokeStyle = '#e8f4ff';
    ctx.lineWidth = 3;
    ctx.setLineDash([10, 16]);
    ctx.stroke();
    ctx.setLineDash([]);
    // Destination marker.
    ctx.fillStyle = '#eaf5ff';
    ctx.beginPath();
    ctx.arc(mapX + 355, mapY + 152, 18, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#4f9cff';
    ctx.beginPath();
    ctx.arc(mapX + 355, mapY + 152, 10, 0, Math.PI * 2);
    ctx.fill();
    // Current position arrow.
    ctx.save();
    ctx.translate(mapX + 190, mapY + 360);
    ctx.rotate(0.55);
    ctx.shadowColor = '#3d92ff';
    ctx.shadowBlur = 26;
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.moveTo(0, -26);
    ctx.lineTo(17, 20);
    ctx.lineTo(0, 11);
    ctx.lineTo(-17, 20);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
    ctx.restore();

    // Map border + top info pill.
    ctx.strokeStyle = 'rgba(150,190,230,0.24)';
    ctx.lineWidth = 3;
    roundRectPath(ctx, mapX, mapY, mapW, mapH, 28);
    ctx.stroke();
    ctx.fillStyle = 'rgba(8,14,22,0.82)';
    roundRectPath(ctx, mapX + 24, mapY + 24, 228, 62, 18);
    ctx.fill();
    ctx.fillStyle = '#d6e7f8';
    ctx.font = '600 22px Arial, Helvetica, sans-serif';
    ctx.fillText('10:42', mapX + 46, mapY + 63);
    ctx.fillStyle = '#6f9cc5';
    ctx.font = '500 19px Arial, Helvetica, sans-serif';
    ctx.fillText('Grand Tour  ·  248 km', mapX + 112, mapY + 62);

    // Side tile stack.
    const sx = 712;
    ctx.fillStyle = 'rgba(19, 29, 42, 0.92)';
    roundRectPath(ctx, sx, 26, 286, 202, 26);
    ctx.fill();
    ctx.strokeStyle = 'rgba(140,180,220,0.2)';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = '#7fa6cd';
    ctx.font = '600 20px Arial, Helvetica, sans-serif';
    ctx.fillText('DESTINATION', sx + 28, 68);
    ctx.fillStyle = '#f3f7fb';
    ctx.font = '700 33px Arial, Helvetica, sans-serif';
    ctx.fillText('Alpine Retreat', sx + 28, 112);
    ctx.fillStyle = '#8ca6bf';
    ctx.font = '500 21px Arial, Helvetica, sans-serif';
    ctx.fillText('Arrival 12:26   ·   1 h 44 min', sx + 28, 150);
    // Battery / range bar.
    ctx.fillStyle = 'rgba(40,64,90,0.75)';
    roundRectPath(ctx, sx + 28, 176, 226, 10, 5);
    ctx.fill();
    ctx.fillStyle = '#6eb6ff';
    roundRectPath(ctx, sx + 28, 176, 172, 10, 5);
    ctx.fill();

    // Climate tile.
    ctx.fillStyle = 'rgba(19, 29, 42, 0.92)';
    roundRectPath(ctx, sx, 248, 286, 126, 26);
    ctx.fill();
    ctx.strokeStyle = 'rgba(140,180,220,0.2)';
    ctx.stroke();
    ctx.fillStyle = '#8ca6bf';
    ctx.font = '600 19px Arial, Helvetica, sans-serif';
    ctx.fillText('CABIN CLIMATE', sx + 28, 288);
    ctx.fillStyle = '#f3f7fb';
    ctx.font = '700 48px Arial, Helvetica, sans-serif';
    ctx.fillText('22.0°', sx + 28, 344);
    ctx.fillStyle = '#f3f7fb';
    ctx.font = '600 25px Arial, Helvetica, sans-serif';
    ctx.fillText('AUTO', sx + 178, 337);
    ctx.fillStyle = '#5b82a9';
    ctx.font = '500 17px Arial, Helvetica, sans-serif';
    ctx.fillText('SYNC ON', sx + 168, 360);

    // Media tile.
    ctx.fillStyle = 'rgba(19, 29, 42, 0.92)';
    roundRectPath(ctx, sx, 392, 286, 94, 24);
    ctx.fill();
    ctx.strokeStyle = 'rgba(140,180,220,0.2)';
    ctx.stroke();
    ctx.fillStyle = '#f3f7fb';
    ctx.font = '700 24px Arial, Helvetica, sans-serif';
    ctx.fillText('Ambient Sessions', sx + 28, 430);
    ctx.fillStyle = '#7fa6cd';
    ctx.font = '500 18px Arial, Helvetica, sans-serif';
    ctx.fillText('Aurelia Sound  ·  Track 07', sx + 28, 460);
    for (let i = 0; i < 4; i++) {
      ctx.fillStyle = i === 0 ? '#9fd3ff' : '#39536c';
      roundRectPath(ctx, sx + 218 + i * 10, 422 + i * 2, 5, 26 - i * 4, 2);
      ctx.fill();
    }

    // Left dock.
    ctx.fillStyle = 'rgba(8, 14, 22, 0.78)';
    roundRectPath(ctx, 18, 26, 58, 460, 24);
    ctx.fill();
    const icons = ['M', 'N', '♪', 'C', '⚙'];
    icons.forEach((ic, i) => {
      const cy = 74 + i * 83;
      if (i === 1) {
        ctx.fillStyle = 'rgba(90,160,235,0.3)';
        roundRectPath(ctx, 27, cy - 27, 40, 54, 14);
        ctx.fill();
      }
      ctx.fillStyle = i === 1 ? '#e9f4ff' : '#6f8ca8';
      ctx.font = '700 23px Arial, Helvetica, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(ic, 47, cy + 9);
    });
    ctx.textAlign = 'left';

    // Glass edge highlight.
    const gloss = ctx.createLinearGradient(0, 0, w, h * 0.55);
    gloss.addColorStop(0, 'rgba(255,255,255,0.07)');
    gloss.addColorStop(0.4, 'rgba(255,255,255,0)');
    ctx.fillStyle = gloss;
    roundRectPath(ctx, 0, 0, w, h, 30);
    ctx.fill();
  }, { srgb: true, anisotropy: 16 });
}

function clusterTexture() {
  return canvasTexture(1024, 384, (ctx, w, h) => {
    const bg = ctx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, '#080c12');
    bg.addColorStop(1, '#101923');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Left dial arc.
    ctx.lineWidth = 13;
    ctx.lineCap = 'round';
    ctx.strokeStyle = '#1d2c3d';
    ctx.beginPath();
    ctx.arc(205, 200, 128, Math.PI * 0.78, Math.PI * 2.22);
    ctx.stroke();
    const arcGrad = ctx.createLinearGradient(80, 80, 330, 330);
    arcGrad.addColorStop(0, '#6fb6ff');
    arcGrad.addColorStop(1, '#d4efff');
    ctx.strokeStyle = arcGrad;
    ctx.beginPath();
    ctx.arc(205, 200, 128, Math.PI * 0.78, Math.PI * 1.38);
    ctx.stroke();
    // Tick marks.
    for (let i = 0; i < 24; i++) {
      const a = Math.PI * 0.78 + (i / 23) * Math.PI * 1.44;
      const r0 = 108;
      const r1 = i % 4 === 0 ? 92 : 99;
      ctx.strokeStyle = i < 10 ? '#9fd3ff' : '#39516a';
      ctx.lineWidth = i % 4 === 0 ? 4 : 2;
      ctx.beginPath();
      ctx.moveTo(205 + Math.cos(a) * r0, 200 + Math.sin(a) * r0);
      ctx.lineTo(205 + Math.cos(a) * r1, 200 + Math.sin(a) * r1);
      ctx.stroke();
    }
    ctx.fillStyle = '#f6fbff';
    ctx.textAlign = 'center';
    ctx.font = '700 96px Arial, Helvetica, sans-serif';
    ctx.fillText('0', 205, 222);
    ctx.fillStyle = '#86a5c2';
    ctx.font = '600 22px Arial, Helvetica, sans-serif';
    ctx.fillText('km/h', 205, 262);

    // Center ADAS lane visual.
    ctx.strokeStyle = 'rgba(100,150,200,0.32)';
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(462, 318);
    ctx.lineTo(548, 150);
    ctx.moveTo(562, 318);
    ctx.lineTo(548, 150);
    ctx.stroke();
    ctx.strokeStyle = 'rgba(130,190,245,0.3)';
    ctx.lineWidth = 4;
    ctx.setLineDash([22, 22]);
    ctx.beginPath();
    ctx.moveTo(512, 320);
    ctx.lineTo(512, 156);
    ctx.stroke();
    ctx.setLineDash([]);
    // Stylised car.
    ctx.fillStyle = '#e8f4ff';
    ctx.shadowColor = '#68b3ff';
    ctx.shadowBlur = 24;
    roundRectPath(ctx, 480, 196, 64, 104, 22);
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.fillStyle = '#1a2d40';
    roundRectPath(ctx, 492, 214, 40, 30, 8);
    ctx.fill();
    roundRectPath(ctx, 492, 282, 40, 14, 5);
    ctx.fill();

    // Speed limit sign.
    ctx.strokeStyle = '#ff6d6d';
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.arc(512, 100, 34, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = '#f5f7fa';
    ctx.font = '700 36px Arial, Helvetica, sans-serif';
    ctx.fillText('50', 512, 113);

    // Right EV / range panel.
    ctx.textAlign = 'left';
    ctx.fillStyle = '#7f9dba';
    ctx.font = '600 21px Arial, Helvetica, sans-serif';
    ctx.fillText('RANGE', 676, 88);
    ctx.fillStyle = '#f4f9ff';
    ctx.font = '700 64px Arial, Helvetica, sans-serif';
    ctx.fillText('612', 676, 148);
    ctx.fillStyle = '#7f9dba';
    ctx.font = '600 21px Arial, Helvetica, sans-serif';
    ctx.fillText('km', 792, 148);
    // Battery bar.
    ctx.strokeStyle = '#456480';
    ctx.lineWidth = 4;
    roundRectPath(ctx, 678, 172, 254, 36, 10);
    ctx.stroke();
    const batt = ctx.createLinearGradient(686, 0, 910, 0);
    batt.addColorStop(0, '#6fb6ff');
    batt.addColorStop(1, '#c8ecff');
    ctx.fillStyle = batt;
    roundRectPath(ctx, 686, 180, 190, 20, 5);
    ctx.fill();
    ctx.fillStyle = '#456480';
    roundRectPath(ctx, 934, 182, 8, 16, 3);
    ctx.fill();
    ctx.fillStyle = '#dceaf7';
    ctx.font = '600 22px Arial, Helvetica, sans-serif';
    ctx.fillText('78%  ·  Comfort', 678, 246);
    ctx.fillStyle = '#6a87a2';
    ctx.font = '500 19px Arial, Helvetica, sans-serif';
    ctx.fillText('Outside 14°C   ·   ODO 12,480 km', 678, 280);

    // Gear indicator.
    ctx.textAlign = 'center';
    ctx.fillStyle = '#f3f8fd';
    ctx.font = '700 28px Arial, Helvetica, sans-serif';
    ctx.fillText('P', 818, 332);
    ctx.fillStyle = '#58738e';
    for (const [l, x] of [['R', 758], ['N', 788], ['D', 848]]) {
      ctx.fillText(l, x, 332);
    }
    ctx.textAlign = 'left';
  }, { srgb: true, anisotropy: 16 });
}

function floorDiscTexture() {
  return canvasTexture(1024, 1024, (ctx, w, h) => {
    const cx = w / 2;
    const cy = h / 2;
    ctx.clearRect(0, 0, w, h);
    const g = ctx.createRadialGradient(cx, cy, 20, cx, cy, w / 2);
    g.addColorStop(0, '#d9d8d4');
    g.addColorStop(0.55, '#d2d1cd');
    g.addColorStop(0.9, '#c3c2be');
    g.addColorStop(1, '#b5b4b0');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(cx, cy, w / 2, 0, Math.PI * 2);
    ctx.fill();

    // Fine concentric machining rings.
    for (let r = 40; r < 495; r += 22) {
      ctx.strokeStyle = r % 44 === 18 ? 'rgba(255,255,255,0.15)' : 'rgba(70,74,80,0.055)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Inlay ring.
    ctx.strokeStyle = 'rgba(52,58,66,0.34)';
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.arc(cx, cy, 464, 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = 'rgba(255,255,255,0.25)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, 458, 0, Math.PI * 2);
    ctx.stroke();

    // Azimuth ticks so turntable rotation reads clearly.
    for (let i = 0; i < 72; i++) {
      const a = (i / 72) * Math.PI * 2;
      const rIn = i % 6 === 0 ? 470 : 477;
      const rOut = 491;
      ctx.strokeStyle = i % 6 === 0 ? 'rgba(35,40,46,0.5)' : 'rgba(50,55,62,0.3)';
      ctx.lineWidth = i % 6 === 0 ? 3.5 : 2;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * rIn, cy + Math.sin(a) * rIn);
      ctx.lineTo(cx + Math.cos(a) * rOut, cy + Math.sin(a) * rOut);
      ctx.stroke();
    }
  }, { srgb: true, anisotropy: 16 });
}

function studioFloorTexture() {
  return canvasTexture(1024, 1024, (ctx, w, h) => {
    const g = ctx.createRadialGradient(w / 2, h * 0.46, 40, w / 2, h / 2, w * 0.68);
    g.addColorStop(0, '#d2d1cd');
    g.addColorStop(0.45, '#c5c4c0');
    g.addColorStop(0.8, '#b5b4b1');
    g.addColorStop(1, '#a7a6a3');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
  }, { srgb: true, anisotropy: 16 });
}

export function createTextures(renderer) {
  const aniso = Math.min(16, renderer.capabilities.getMaxAnisotropy());
  const tread = tireTreadBump();
  tread.anisotropy = aniso;
  const sidewall = tireSidewallTexture();
  sidewall.anisotropy = aniso;
  const leather = leatherBumpTexture();
  leather.anisotropy = aniso;
  const perf = perforatedBumpTexture();
  perf.anisotropy = aniso;
  const grain = fineGrainBump();
  grain.anisotropy = aniso;
  const plate = licensePlateTexture();
  plate.anisotropy = aniso;

  return {
    flake: flakeNormalTexture(),
    leatherBump: leather,
    perfBump: perf,
    fineGrain: grain,
    tread,
    sidewall,
    brakeDisc: brakeDiscTexture(),
    plate,
    wordmark: wordmarkTexture(),
    infotainment: infotainmentTexture(),
    cluster: clusterTexture(),
    floorDisc: floorDiscTexture(),
    studioFloor: studioFloorTexture(),
    glowWhite: radialGlowTexture(256, 'rgba(255,255,255,1)', 'rgba(230,242,255,0.36)', 'rgba(255,255,255,0)'),
    glowWarm: radialGlowTexture(256, 'rgba(255,255,255,1)', 'rgba(255,225,190,0.36)', 'rgba(255,255,255,0)'),
    glowRed: radialGlowTexture(256, 'rgba(255,200,190,1)', 'rgba(255,40,40,0.42)', 'rgba(255,0,0,0)'),
  };
}
