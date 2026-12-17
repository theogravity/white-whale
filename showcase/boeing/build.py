#!/usr/bin/env python3
"""
Procedural Boeing 747-8 Intercontinental ("Boeing House" concept livery).

Run headless:
    blender -b -P build.py

Everything (airframe, livery textures, engines, landing gear, stage, lighting,
GLB export and hero render) is generated from code in this file. No external
models, textures, HDRIs or images are used.
"""

import bpy
import bmesh
import math
import os
import random
import shutil
import sys
import time
from math import sin, cos, tan, pi, sqrt, radians, atan2, floor, ceil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ----------------------------------------------------------------------------
# Paths & global dimensions (metres)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / ".build_assets"
ASSETS.mkdir(exist_ok=True)

X_NOSE = 38.15
X_TAIL = -38.15
LENGTH = X_NOSE - X_TAIL                 # 76.30 m
Z_F = 5.35                               # fuselage centreline above ground
HALF_W = 3.25
HALF_H = 2.90
HUMP_Z = 1.72                            # upper-lobe centre above main centre
HUMP_HW = 2.78
HUMP_HH = 2.45
NOSE_LEN = 7.20
NOSE_FULL_X = X_NOSE - NOSE_LEN
TAIL_START = -12.0
TAIL_LEN = TAIL_START - X_TAIL
K_SMOOTH = 10.0

WING_SPAN = 34.2                         # semi-span
FIN_Z0 = 7.85
FIN_Z1 = 19.40
FIN_UX0, FIN_UX1 = -38.50, -26.50
FIN_UZ0, FIN_UZ1 = 7.50, 19.50
CIRC_EST = 21.4

FONT_BLACK_ITALIC = "/usr/share/fonts/truetype/lato/Lato-BlackItalic.ttf"
FONT_BLACK = "/usr/share/fonts/truetype/lato/Lato-Black.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"
FONT_BOLD_ITALIC = "/usr/share/fonts/truetype/lato/Lato-BoldItalic.ttf"
FONT_REGULAR = "/usr/share/fonts/truetype/lato/Lato-Regular.ttf"
FONT_TITLE = "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf"

for _f in (FONT_BLACK_ITALIC, FONT_BLACK, FONT_BOLD, FONT_BOLD_ITALIC, FONT_REGULAR, FONT_TITLE):
    if not Path(_f).exists():
        raise RuntimeError(f"Required system font missing: {_f}")

T_START = time.time()


def log(msg):
    print(f"[747] {msg}  ({time.time() - T_START:5.1f}s)", flush=True)


# ----------------------------------------------------------------------------
# Small maths helpers
# ----------------------------------------------------------------------------
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def lerp(a, b, t):
    return a + (b - a) * t


def sstep(a, b, x):
    """Smoothstep that also works when a > b."""
    if a == b:
        return 0.0 if x < a else 1.0
    t = clamp((x - a) / (b - a))
    return t * t * (3.0 - 2.0 * t)


def lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hexcol(h, a=1.0):
    h = h.lstrip("#")
    return (lin(int(h[0:2], 16) / 255.0), lin(int(h[2:4], 16) / 255.0),
            lin(int(h[4:6], 16) / 255.0), a)


# ----------------------------------------------------------------------------
# Fuselage mathematical definition (double-bubble cross section)
# ----------------------------------------------------------------------------
def fuselage_params(x):
    """
    Returns (W, B, dz, hump, nw, nh, s):
      W/B half-width/height of main lobe, dz pole z-offset, hump factor,
      nw/nh nose scaling factors (width stays fuller, roof slopes down).
    """
    nw = 1.0
    nh = 1.0
    nose_u = 0.0
    if x > NOSE_FULL_X:
        nose_u = clamp((x - NOSE_FULL_X) / NOSE_LEN, 0.0, 1.0)
        # width: wedge-shaped radome, broad through the cockpit and tapering forward
        nw = max(0.0, 1.0 - nose_u ** 1.7) ** 0.60
        # height: roof line sweeps smoothly down to the nose tip
        nh = max(0.0, 1.0 - nose_u ** 1.5) ** 0.68
    # tail cone
    s = clamp((TAIL_START - x) / TAIL_LEN, 0.0, 1.0) if x < TAIL_START else 0.0
    tws = 1.0 - 0.88 * (s ** 1.6)
    ths = 1.0 - 0.82 * (s ** 1.5)
    if s > 0.97:
        close = sqrt(max(0.0, 1.0 - ((s - 0.97) / 0.03) ** 2))
        tws *= 0.35 + 0.65 * close
        ths *= 0.35 + 0.65 * close
    W = HALF_W * nw * tws
    B = HALF_H * nh * ths
    dz = -0.22 * nose_u * nose_u + 1.50 * (s ** 1.6) * nw
    # hump factor
    if x > NOSE_FULL_X:
        h = 1.0
    else:
        h_fwd = sstep(25.8, 30.8, x)
        h_aft = 1.0 - sstep(-0.5, 7.8, x)
        h = h_fwd * h_aft
    return W, B, dz, h, nw, nh, s


def fuselage_point(x, phi):
    """Surface point for station x and polar angle phi (0=belly, pi/2=+Y, pi=top)."""
    W, B, dz, h, nw, nh, s = fuselage_params(x)
    W = max(W, 1e-4)
    B = max(B, 1e-4)
    sp, cp = sin(phi), cos(phi)
    # main lobe: origin at (0, dz)
    rm = 1.0 / sqrt((sp / W) ** 2 + (cp / B) ** 2)
    # hump lobe, scaled by h and independent width/height nose scales
    hu = h
    au = max(HUMP_HW * hu * nw, 1e-5)
    bu = max(HUMP_HH * hu * nh, 1e-5)
    zc = HUMP_Z * hu * nh
    if hu > 1e-5:
        A = (sp / au) ** 2 + (cp / bu) ** 2
        Bc = 2.0 * cp * zc / (bu * bu)
        C = (zc / bu) ** 2 - 1.0
        disc = Bc * Bc - 4.0 * A * C
        if disc > 0.0:
            ru = (-Bc + sqrt(disc)) / (2.0 * A)
            if ru < 0.0:
                ru = 0.0
        else:
            ru = 0.0
        r = (rm ** K_SMOOTH + ru ** K_SMOOTH) ** (1.0 / K_SMOOTH)
    else:
        r = rm
    y = r * sp
    z = dz - r * cp
    return (x, y, Z_F + z)


def fuselage_normal(x, phi):
    e = 1e-3
    p = fuselage_point(x, phi)
    px1 = fuselage_point(x + e, phi)
    px0 = fuselage_point(x - e, phi)
    pp1 = fuselage_point(x, phi + e)
    pp0 = fuselage_point(x, phi - e)
    tx = tuple(px1[i] - px0[i] for i in range(3))
    tp = tuple(pp1[i] - pp0[i] for i in range(3))
    nx = tx[1] * tp[2] - tx[2] * tp[1]
    ny = tx[2] * tp[0] - tx[0] * tp[2]
    nz = tx[0] * tp[1] - tx[1] * tp[0]
    ln = sqrt(nx * nx + ny * ny + nz * nz) or 1.0
    n = (nx / ln, ny / ln, nz / ln)
    # outward check
    out = (p[1], p[2] - Z_F)
    if n[1] * out[0] + n[2] * out[1] < 0.0:
        n = (-n[0], -n[1], -n[2])
    return p, n


def fuselage_top_z(x, y=0.0):
    """Approximate top surface used by the dorsal fin fillet (x in tail region)."""
    W, B, dz, h, nw, nh, s = fuselage_params(x)
    W = max(W, 1e-3)
    yy = clamp(abs(y) / W, 0.0, 0.999)
    z_main = dz + B * sqrt(1.0 - yy * yy)
    if h > 0.05 and nh > 0.0 and y == 0.0:
        z_upper = dz + h * nh * (HUMP_Z + HUMP_HH)
        z_main = max(z_main, z_upper)
    return Z_F + z_main


# Wing planform helpers
TAN_WING_SWEEP = tan(radians(34.0))
WING_DIHEDRAL = radians(6.5)
TAN_DIHEDRAL = tan(WING_DIHEDRAL)


def wing_planform(y):
    """Returns LE x, TE x, chord, quarter-chord x for semi-span station y."""
    y = clamp(y, 0.0, WING_SPAN)
    if y <= 12.0:
        c = 15.5 - (7.3 / 12.0) * y
        qc = 1.725 - (7.675 / 12.0) * y
    elif y <= 32.0:
        c = 8.2 - (5.8 / 20.0) * (y - 12.0)
        qc = -5.95 - TAN_WING_SWEEP * (y - 12.0)
    else:
        c = 2.4 - (1.28 / 2.2) * (y - 32.0)
        qc = -5.95 - TAN_WING_SWEEP * (y - 12.0)
    le = qc + 0.25 * c
    te = qc - 0.75 * c
    return le, te, c, qc


def wing_zc(y):
    return 4.55 + TAN_DIHEDRAL * y


def wing_twist(y):
    if y <= 12.0:
        return radians(lerp(2.0, 0.5, y / 12.0))
    return radians(lerp(0.5, -1.5, clamp((y - 12.0) / (WING_SPAN - 12.0))))


def wing_thickness(y):
    if y <= 12.0:
        return lerp(0.145, 0.124, y / 12.0)
    return lerp(0.124, 0.100, clamp((y - 12.0) / (WING_SPAN - 12.0)))


def wing_camber(y):
    if y <= 12.0:
        return lerp(0.024, 0.018, y / 12.0)
    return lerp(0.018, 0.012, clamp((y - 12.0) / (WING_SPAN - 12.0)))


def naca_half_thickness(s, t):
    s = clamp(s, 0.0, 1.0)
    return 5.0 * t * (0.2969 * sqrt(s) - 0.1260 * s - 0.3516 * s * s +
                      0.2843 * s ** 3 - 0.1036 * s ** 4)


def naca_camber(s, m, p=0.42):
    s = clamp(s, 0.0, 1.0)
    if m <= 1e-6:
        return 0.0
    if s < p:
        return m / (p * p) * (2.0 * p * s - s * s)
    return m / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * s - s * s)


def airfoil_ring(s_values, thickness, camber=0.0, camber_p=0.42, close_mode="both"):
    """
    Returns (list of (s, sign, z_frac)) for a closed-ish airfoil ring.
    sign=+1 upper, -1 lower. z_frac = camber + sign*half_thickness.
    close_mode: 'both' (s_lo==0 & s_hi==1), 'le' (s_lo==0), 'te' (s_hi==1), 'open'.
    """
    svals = list(s_values)
    upper = [(s, +1, naca_camber(s, camber, camber_p) + naca_half_thickness(s, thickness)) for s in svals]
    lower_s = list(reversed(svals))
    if svals and abs(svals[-1] - 1.0) < 1e-9:
        lower_s = lower_s[1:]
    if svals and abs(svals[0] - 0.0) < 1e-9:
        lower_s = lower_s[:-1]
    lower = [(s, -1, naca_camber(s, camber, camber_p) - naca_half_thickness(s, thickness)) for s in lower_s]
    return upper + lower


def cosine_samples(lo, hi, n):
    return [lo + (hi - lo) * 0.5 * (1.0 - cos(pi * i / (n - 1))) for i in range(n)]


# ----------------------------------------------------------------------------
# Texture generation (all painted procedurally with PIL + numpy)
# ----------------------------------------------------------------------------
PXM_X = 8192 / LENGTH
PXM_V = 2048 / CIRC_EST


def make_text_layer(text, font_path, font_size, color, tracking=0.0, pad=20):
    font = ImageFont.truetype(font_path, font_size)
    if tracking:
        widths = [font.getlength(ch) for ch in text]
        step = font_size * tracking
        total = sum(widths) + step * (len(text) - 1)
        asc, desc = font.getmetrics()
        img = Image.new("RGBA", (int(total + 2 * pad), int(asc + desc + 2 * pad)), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        x = pad
        for ch, w in zip(text, widths):
            d.text((x, pad), ch, font=font, fill=color)
            x += w + step
        bbox = img.getbbox()
        return img.crop(bbox) if bbox else img
    bbox = font.getbbox(text)
    w = max(1, bbox[2] - bbox[0] + 2 * pad)
    h = max(1, bbox[3] - bbox[1] + 2 * pad)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=color)
    bbox = img.getbbox()
    return img.crop(bbox) if bbox else img


def fit_layer(layer, target_w=None, target_h=None):
    w, h = layer.size
    if target_w is None and target_h is None:
        return layer
    if target_w is not None and target_h is not None:
        scale = min(target_w / w, target_h / h)
    elif target_w is not None:
        scale = target_w / w
    else:
        scale = target_h / h
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return layer.resize((nw, nh), Image.Resampling.LANCZOS)


def generate_fuselage_texture(path):
    log("Painting fuselage livery texture (8192 x 2048)")
    W, H = 8192, 2048
    x = np.linspace(X_TAIL, X_NOSE, W, dtype=np.float32)[None, :]
    v = np.linspace(1.0, 0.0, H, dtype=np.float32)[:, None]
    vs = np.minimum(v, 1.0 - v)

    # livery boundary: navy belly sweeping up to the tail
    t = np.clip(((-14.0) - x) / ((-14.0) - X_TAIL), 0.0, 1.0)
    vb = 0.142 + 0.36 * (t ** 2.6)

    # pearl white upper fuselage
    wt = np.array([0.968, 0.972, 0.978], dtype=np.float32)
    ws = np.array([0.905, 0.918, 0.935], dtype=np.float32)
    wgrad = np.clip(1.0 - vs / 0.34, 0.0, 1.0)[..., None]
    white = ws + (wt - ws) * wgrad

    # deep metallic navy belly
    dcol = np.array([0.018, 0.055, 0.125], dtype=np.float32)
    mcol = np.array([0.060, 0.200, 0.385], dtype=np.float32)
    tn = np.clip(vs / np.maximum(vb, 1e-4), 0.0, 1.0)[..., None]
    navy = dcol + (mcol - dcol) * (tn ** 0.72)

    aa = 0.00085
    navy_a = np.clip((vb - vs) / aa + 0.5, 0.0, 1.0)[..., None]
    col = white * (1.0 - navy_a) + navy * navy_a

    # pinstripes above the navy boundary: sky blue band + thin gold line
    o = vs - vb
    def band(center, half, colour, current):
        m = np.clip((half - np.abs(o - center)) / aa + 0.5, 0.0, 1.0)[..., None]
        return current * (1.0 - m) + np.array(colour, dtype=np.float32) * m
    col = band(0.0180, 0.0062, (0.195, 0.665, 0.930), col)
    col = band(0.0312, 0.0017, (0.885, 0.690, 0.315), col)

    # faint paint micro-variation
    rng = np.random.default_rng(7478)
    col += rng.normal(0.0, 0.0028, (H, W, 1)).astype(np.float32)
    col = np.clip(col, 0.0, 1.0)
    arr = (col * 255.0 + 0.5).astype(np.uint8)
    alpha = np.full((H, W, 1), 255, dtype=np.uint8)
    base = Image.fromarray(np.concatenate([arr, alpha], axis=2), "RGBA")
    draw = ImageDraw.Draw(base, "RGBA")

    def px(xx):
        return (xx - X_TAIL) / LENGTH * W

    def py(vv):
        return (1.0 - vv) * H

    # subtle barrel joints / panel seams
    for xs in [-31.5, -24.5, -17.5, -10.5, -3.5, 3.5, 10.5, 17.5, 24.5, 31.0]:
        xx = px(xs)
        draw.line([(xx, 0), (xx, H)], fill=(15, 25, 40, 22), width=2)
        draw.line([(xx + 2, 0), (xx + 2, H)], fill=(255, 255, 255, 24), width=1)
    # radome seam
    rr = px(36.80)
    draw.line([(rr, 0), (rr, H)], fill=(20, 28, 40, 70), width=3)
    draw.line([(rr + 3, 0), (rr + 3, H)], fill=(255, 255, 255, 45), width=1)
    # crown and belly longitudinal seams
    draw.line([(0, py(0.5)), (W, py(0.5))], fill=(20, 30, 45, 26), width=2)

    # ---- painted wrap-around cockpit glazing ----
    # Drawn directly into the livery for a perfectly flush, conforming windscreen.
    def chamfer_poly(pts, frac=0.11):
        out = []
        n = len(pts)
        for i, p in enumerate(pts):
            prv = pts[(i - 1) % n]
            nxt = pts[(i + 1) % n]
            out.append((p[0] + (prv[0] - p[0]) * frac, p[1] + (prv[1] - p[1]) * frac))
            out.append((p[0] + (nxt[0] - p[0]) * frac, p[1] + (nxt[1] - p[1]) * frac))
        return out

    def cockpit_pane(pts, frame=(26, 36, 50, 255), highlight=True):
        # pts are (x, v) on the port side (v<0.5); top edge = pts[0], pts[1]; mirror for starboard
        q = chamfer_poly(pts, 0.12)
        for mirror in (False, True):
            poly = [(px(x_), py(1.0 - v_ if mirror else v_)) for (x_, v_) in q]
            draw.polygon(poly, fill=frame)
        cx_ = sum(p[0] for p in pts) / len(pts)
        cv_ = sum(p[1] for p in pts) / len(pts)
        inset = [(cx_ + (x_ - cx_) * 0.92, cv_ + (v_ - cv_) * 0.84) for (x_, v_) in q]
        for mirror in (False, True):
            poly = [(px(x_), py(1.0 - v_ if mirror else v_)) for (x_, v_) in inset]
            draw.polygon(poly, fill=(10, 23, 38, 255))
            # lighter sky-reflection gradient toward the top of each pane
            top0 = (cx_ + (pts[0][0] - cx_) * 0.86, cv_ + (pts[0][1] - cv_) * 0.24 + (pts[3][1] - cv_) * 0.76)
            top1 = (cx_ + (pts[1][0] - cx_) * 0.86, cv_ + (pts[1][1] - cv_) * 0.24 + (pts[2][1] - cv_) * 0.76)
            refl = [(cx_ + (pts[0][0] - cx_) * 0.84, cv_ + (pts[0][1] - cv_) * 0.82),
                    (cx_ + (pts[1][0] - cx_) * 0.84, cv_ + (pts[1][1] - cv_) * 0.82),
                    (top1[0], top1[1]), (top0[0], top0[1])]
            draw.polygon([(px(x_), py(1.0 - v_ if mirror else v_)) for (x_, v_) in refl],
                         fill=(33, 64, 93, 160))
        if highlight:
            # top two original points are the top edge
            t0 = (cx_ + (pts[0][0] - cx_) * 0.84, cv_ + (pts[0][1] - cv_) * 0.82)
            t1 = (cx_ + (pts[1][0] - cx_) * 0.84, cv_ + (pts[1][1] - cv_) * 0.82)
            for mirror in (False, True):
                v0 = 1.0 - t0[1] if mirror else t0[1]
                v1 = 1.0 - t1[1] if mirror else t1[1]
                py0 = py(v0)
                py1 = py(v1)
                if mirror:
                    py0 += 7
                    py1 += 7
                else:
                    py0 -= 7
                    py1 -= 7
                draw.line([(px(t0[0]), py0), (px(t1[0]), py1)], fill=(120, 165, 200, 165), width=7)

    # front windshield panes: tall quads leaning forward, meeting across the crown to form a visor
    cockpit_pane([(33.66, 0.5025), (35.00, 0.5025), (35.82, 0.430), (34.42, 0.430)])
    # side panes
    cockpit_pane([(32.54, 0.458), (33.66, 0.458), (34.30, 0.396), (33.14, 0.396)])
    # aft quarter lights
    cockpit_pane([(31.84, 0.427), (32.34, 0.427), (32.68, 0.390), (32.16, 0.390)], highlight=False)
    # narrow frame line where the front panes meet along the crown
    draw.line([(px(33.90), py(0.5)), (px(35.02), py(0.5))], fill=(95, 110, 126, 235), width=6)

    # ---- cabin windows ----
    V_MAIN = 0.268
    V_UPPER = 0.361

    def draw_window(vv, xx, wm=0.25, hm=0.42):
        cx, cy = px(xx), py(vv)
        ww, hh = wm * PXM_X, hm * PXM_V
        r = ww * 0.28
        draw.rounded_rectangle([cx - ww / 2 - 2.5, cy - hh / 2 - 2.5, cx + ww / 2 + 2.5, cy + hh / 2 + 2.5],
                               radius=r + 2.5, fill=(142, 150, 160, 235))
        draw.rounded_rectangle([cx - ww / 2, cy - hh / 2, cx + ww / 2, cy + hh / 2],
                               radius=r, fill=(12, 23, 37, 255))
        draw.rounded_rectangle([cx - ww / 2 + 2.5, cy - hh / 2 + 2.5, cx + ww / 2 - 2.5, cy + hh / 2 - 2.5],
                               radius=max(2, r - 2), fill=(22, 42, 63, 255))
        draw.rounded_rectangle([cx - ww / 2 + 4, cy - hh / 2 + 4, cx + ww / 2 - 4, cy - hh * 0.06],
                               radius=2.5, fill=(45, 72, 96, 135))
        draw.line([(cx - ww * 0.16, cy - hh * 0.30), (cx + ww * 0.04, cy - hh * 0.08)],
                  fill=(175, 215, 245, 70), width=2)

    doors_main = [28.9, 14.2, -9.8, -24.4]
    door_half = 0.95
    main_win_x = []
    xx = -27.0
    while xx <= 27.2:
        if all(abs(xx - d) > door_half for d in doors_main):
            main_win_x.append(round(xx, 3))
        xx += 0.57
    main_win_x += [29.85]  # forward-most window ahead of door 1
    for xx in main_win_x:
        for vv in (V_MAIN, 1.0 - V_MAIN):
            draw_window(vv, xx, 0.25, 0.42)

    # upper deck windows (title gap 9.6..23.7, door at 28.3)
    up_x = []
    xx = 5.6
    while xx <= 27.0:
        if not (9.6 <= xx <= 23.7) and abs(xx - 28.3) > 0.95:
            up_x.append(round(xx, 3))
        xx += 0.58
    for xx in up_x:
        for vv in (V_UPPER, 1.0 - V_UPPER):
            draw_window(vv, xx, 0.24, 0.35)

    # ---- doors ----
    def draw_door(xx, vv, wm, hm, fill_white=True, title=None):
        cx, cy = px(xx), py(vv)
        ww, hh = wm * PXM_X, hm * PXM_V
        rad = min(ww, hh) * 0.12
        rect = [cx - ww / 2, cy - hh / 2, cx + ww / 2, cy + hh / 2]
        if fill_white:
            draw.rounded_rectangle(rect, radius=rad, fill=(233, 236, 240, 255))
        draw.rounded_rectangle(rect, radius=rad, outline=(35, 47, 63, 255), width=5)
        draw.rounded_rectangle([rect[0] + 6, rect[1] + 6, rect[2] - 6, rect[3] - 6],
                               radius=max(2, rad - 4), outline=(255, 255, 255, 115), width=2)
        # small dark handle / latch detail
        hx = cx + ww * 0.32
        draw.rounded_rectangle([hx - 5, cy - 14, hx + 5, cy + 14], radius=4, fill=(45, 56, 70, 255))
        # warning stripes near top
        draw.line([(cx - ww * 0.32, cy - hh * 0.38), (cx + ww * 0.14, cy - hh * 0.38)],
                  fill=(170, 180, 190, 150), width=3)

    for d in doors_main:
        for vv in (V_MAIN, 1.0 - V_MAIN):
            draw_door(d, vv, 1.05, 1.95, True)
    for vv in (V_UPPER, 1.0 - V_UPPER):
        draw_door(28.3, vv, 1.02, 1.72, True)

    # lower cargo doors, subtle
    for cx_ in (-6.0, -21.0, 6.5):
        for vv in (0.070, 0.930):
            ccx, ccy = px(cx_), py(vv)
            draw.rounded_rectangle([ccx - 150, ccy - 35, ccx + 150, ccy + 35], radius=10,
                                   outline=(110, 150, 195, 70), width=3)

    # ---- titles (normal on starboard copy v=1-vc, flipped on port copy v=vc) ----
    def paste_both(layer, xx_center, vv_center):
        cx = px(xx_center)
        for port in (True, False):
            L = layer.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if port else layer
            cy = py(vv_center if port else 1.0 - vv_center)
            base.alpha_composite(L, (int(round(cx - L.width / 2)), int(round(cy - L.height / 2))))

    title = make_text_layer("BOEING", FONT_BLACK, 280, (10, 36, 68, 255), tracking=0.045)
    title = fit_layer(title, target_w=6.2 * PXM_X)
    paste_both(title, 16.5, 0.376)

    tag = make_text_layer("747-8  INTERCONTINENTAL", FONT_BOLD, 96, (150, 108, 48, 255), tracking=0.16)
    tag = fit_layer(tag, target_h=0.22 * PXM_V)
    paste_both(tag, 16.5, 0.323)

    reg = make_text_layer("N748BX", FONT_BOLD, 120, (12, 40, 74, 255), tracking=0.05)
    reg = fit_layer(reg, target_h=0.28 * PXM_V)
    paste_both(reg, 21.6, 0.193)

    # small technical stencils
    st = make_text_layer("DO NOT WALK ON WING ROOT", FONT_REGULAR, 48, (30, 45, 65, 130), tracking=0.05)
    st = fit_layer(st, target_h=0.10 * PXM_V)
    paste_both(st, -3.0, 0.185)

    base.convert("RGB").save(path, optimize=False)
    return path


# ----------------------------------------------------------------------------
# Wing skin texture
# ----------------------------------------------------------------------------
def generate_wing_texture(path):
    log("Painting wing skin texture")
    W, H = 2048, 1024
    # v=0 root at image bottom, v=1 tip at top; u=0 LE left, u=1 TE right
    y = np.linspace(H, 0, H, dtype=np.float32)[:, None]
    xx = np.linspace(0, W, W, dtype=np.float32)[None, :]
    u = xx / W
    v = 1.0 - y / H
    base = np.zeros((H, W, 3), dtype=np.float32)
    n = 0.78 + 0.05 * v + 0.035 * np.sin(u * 8.0) * 0.0
    # grey painted skin with a slight spanwise gradient and metallic LE
    grey = np.array([0.745, 0.765, 0.790], dtype=np.float32)
    for k in range(3):
        base[..., k] = grey[k] * (0.93 + 0.08 * v)
    # subtle brushed streaks along chord
    rng = np.random.default_rng(74781)
    streak = rng.normal(0.0, 0.008, (H, 1)).astype(np.float32) + rng.normal(0.0, 0.004, (1, W)).astype(np.float32)
    base += streak[..., None]
    # leading edge: bare polished aluminium band (u < 0.076)
    le_mask = np.clip((0.079 - u) / 0.004 + 0.5, 0.0, 1.0)
    le_col = np.zeros((H, W, 3), dtype=np.float32)
    g = 0.74 + 0.17 * np.clip(1.0 - u / 0.079, 0, 1) + 0.025 * np.sin(v * 140.0)
    le_col[..., 0] = g
    le_col[..., 1] = g * 1.005
    le_col[..., 2] = g * 1.025
    base = base * (1 - le_mask[..., None]) + le_col * le_mask[..., None]
    img = Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8), "RGB").convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")

    def X(uu):
        return uu * W

    def Y(vv):
        return (1.0 - vv) * H

    def hline(vv, u0, u1, col, width=2):
        draw.line([(X(u0), Y(vv)), (X(u1), Y(vv))], fill=col, width=width)

    def vline(uu, v0, v1, col, width=2):
        draw.line([(X(uu), Y(v0)), (X(uu), Y(v1))], fill=col, width=width)

    seam = (52, 62, 75, 120)
    seam_soft = (58, 68, 82, 60)
    hi = (255, 255, 255, 65)

    # span fraction for spanwise stations (y / 34.2)
    def v_from_y(yy):
        return yy / WING_SPAN

    # slat & flap chordwise boundaries
    for uu, alpha in [(0.079, 150), (0.245, 80), (0.60, 70), (0.72, 150)]:
        vline(uu, 0.0, 1.0, (55, 65, 78, alpha), 3 if uu in (0.079, 0.72) else 2)
        vline(uu + 0.003, 0.0, 1.0, hi, 1)
    # spanwise panel breaks
    for yy, a0, a1, alpha in [
        (12.0, 0.079, 0.245, 110), (12.0, 0.72, 1.0, 110),
        (6.0, 0.72, 1.0, 80), (18.0, 0.72, 1.0, 80), (24.0, 0.72, 1.0, 80),
        (29.0, 0.72, 1.0, 80), (4.0, 0.0, 0.079, 110), (12.0, 0.245, 0.60, 55),
        (21.0, 0.245, 0.60, 55),
    ]:
        hline(v_from_y(yy), a0, a1, (52, 62, 75, alpha), 2)
    # spoilers (3 panels) on inboard wing
    for yy0, yy1 in [(6.2, 9.0), (9.5, 12.2), (12.8, 15.2)]:
        hline(v_from_y(yy0), 0.55, 0.72, (52, 62, 75, 95), 2)
        hline(v_from_y(yy1), 0.55, 0.72, (52, 62, 75, 95), 2)
    vline(0.55, v_from_y(6.2), v_from_y(15.2), (52, 62, 75, 85), 2)
    # access panels
    for yy, uu, rw, rh in [(3.0, 0.32, 0.11, 0.018), (2.0, 0.46, 0.07, 0.016),
                           (16.0, 0.44, 0.085, 0.014), (21.0, 0.36, 0.08, 0.012),
                           (27.0, 0.46, 0.06, 0.009), (8.5, 0.40, 0.06, 0.012)]:
        y_top = Y(v_from_y(yy) + rh)
        y_bot = Y(v_from_y(yy) - rh)
        draw.rounded_rectangle([X(uu - rw), y_top, X(uu + rw), y_bot],
                               radius=4, outline=(60, 70, 84, 85), width=2)
    # rivet rows
    for uu in (0.070, 0.086, 0.735, 0.985):
        for yy in np.arange(0.5, 34.0, 0.45):
            cy_ = Y(v_from_y(float(yy)))
            cx_ = X(uu)
            draw.ellipse([cx_ - 1.8, cy_ - 1.8, cx_ + 1.8, cy_ + 1.8], fill=(72, 82, 96, 70))
    # wing walk grey panel + NO STEP
    draw.rounded_rectangle([X(0.205), Y(v_from_y(9.2)), X(0.355), Y(v_from_y(4.6))], radius=5,
                           fill=(70, 78, 88, 110), outline=(38, 45, 55, 150), width=3)
    txt = make_text_layer("NO STEP", FONT_BOLD, 96, (28, 36, 48, 190), tracking=0.10)
    txt = txt.rotate(90, expand=True)
    txt = fit_layer(txt, target_h=3.5 * (H / WING_SPAN))
    img.alpha_composite(txt, (int(X(0.278) - txt.width / 2), int(Y(v_from_y(6.9)) - txt.height / 2)))

    img.convert("RGB").save(path)
    return path


# ----------------------------------------------------------------------------
# Vertical fin livery texture (planar x,z mapping)
# ----------------------------------------------------------------------------
def generate_fin_texture(path, port=False):
    log("Painting vertical fin livery texture" + (" (port)" if port else ""))
    S = 2048
    x0, x1, z0, z1 = FIN_UX0, FIN_UX1, FIN_UZ0, FIN_UZ1
    xs = np.linspace(x0, x1, S, dtype=np.float32)[None, :]
    zs = np.linspace(z1, z0, S, dtype=np.float32)[:, None]
    ux = (xs - x0) / (x1 - x0)
    vz = (zs - z0) / (z1 - z0)
    # navy base with a slightly lighter, metallic sweep
    glow = np.clip(0.15 + 0.55 * ux + 0.35 * vz, 0.0, 1.0)
    deep = np.array([0.016, 0.050, 0.120], dtype=np.float32)
    mid = np.array([0.040, 0.140, 0.285], dtype=np.float32)
    col = deep + (mid - deep) * (glow[..., None] ** 0.85)
    # soft diagonal highlight
    diag = np.exp(-((ux * 0.9 - vz * 0.7 + 0.05) / 0.22) ** 2) * 0.045
    col += diag[..., None]
    rng = np.random.default_rng(7479)
    col += rng.normal(0, 0.0025, (S, S, 1)).astype(np.float32)
    arr = (np.clip(col, 0, 1) * 255).astype(np.uint8)
    base = Image.fromarray(np.concatenate([arr, np.full((S, S, 1), 255, dtype=np.uint8)], axis=2), "RGBA")
    draw = ImageDraw.Draw(base, "RGBA")

    def X(x_):
        return (x_ - x0) / (x1 - x0) * S

    def Y(z_):
        return (1.0 - (z_ - z0) / (z1 - z0)) * S

    def bezier(p0, p1, p2, p3, t):
        mt = 1.0 - t
        return (mt ** 3 * p0[0] + 3 * mt * mt * t * p1[0] + 3 * mt * t * t * p2[0] + t ** 3 * p3[0],
                mt ** 3 * p0[1] + 3 * mt * mt * t * p1[1] + 3 * mt * t * t * p2[1] + t ** 3 * p3[1])

    def ribbon(ctrl, width, color, offset=0.0, n=140):
        pts = []
        for i in range(n + 1):
            t = i / n
            px_, pz_ = bezier(*ctrl, t)
            e = 1e-3
            a = bezier(*ctrl, max(0.0, t - e))
            b = bezier(*ctrl, min(1.0, t + e))
            tx, tz = b[0] - a[0], b[1] - a[1]
            ln = sqrt(tx * tx + tz * tz) or 1.0
            nx, nz = -tz / ln, tx / ln
            cx_, cz_ = px_ + nx * offset, pz_ + nz * offset
            pts.append((X(cx_ + nx * width / 2), Y(cz_ + nz * width / 2)))
        for i in range(n, -1, -1):
            t = i / n
            px_, pz_ = bezier(*ctrl, t)
            e = 1e-3
            a = bezier(*ctrl, max(0.0, t - e))
            b = bezier(*ctrl, min(1.0, t + e))
            tx, tz = b[0] - a[0], b[1] - a[1]
            ln = sqrt(tx * tx + tz * tz) or 1.0
            nx, nz = -tz / ln, tx / ln
            cx_, cz_ = px_ + nx * offset, pz_ + nz * offset
            pts.append((X(cx_ - nx * width / 2), Y(cz_ - nz * width / 2)))
        draw.polygon(pts, fill=color)

    main_curve = [(-28.5, 8.15), (-36.5, 9.6), (-31.0, 15.8), (-37.15, 19.34)]
    ribbon(main_curve, 2.35, (10, 62, 118, 150), offset=0.25)
    ribbon(main_curve, 1.05, (22, 148, 224, 255), offset=0.10)
    ribbon(main_curve, 0.23, (126, 224, 255, 255), offset=0.48)
    ribbon(main_curve, 0.15, (242, 196, 96, 255), offset=-0.62)
    ribbon([(-28.8, 8.35), (-36.9, 10.0), (-30.3, 15.0), (-37.0, 18.43)], 0.12, (130, 220, 255, 220), offset=0.0)

    # subtle registration and fin tip stripes
    draw.line([(X(-38.3), Y(18.95)), (X(-35.45), Y(19.08))], fill=(242, 196, 96, 190), width=5)
    draw.line([(X(-38.3), Y(18.78)), (X(-35.45), Y(18.92))], fill=(126, 224, 255, 160), width=3)

    def put(layer, xc, zc):
        if port:
            layer = layer.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        base.alpha_composite(layer, (int(round(X(xc) - layer.width / 2)), int(round(Y(zc) - layer.height / 2))))

    # giant 747 with soft drop shadow
    big = make_text_layer("747", FONT_BLACK_ITALIC, 520, (255, 255, 255, 255))
    big = fit_layer(big, target_w=4.95 * (S / 12.0), target_h=2.60 * (S / 12.0))
    shadow = make_text_layer("747", FONT_BLACK_ITALIC, 520, (2, 12, 26, 150))
    shadow = fit_layer(shadow, target_w=4.95 * (S / 12.0), target_h=2.60 * (S / 12.0))
    put(shadow, -33.55 + 0.07, 11.82 - 0.08)
    put(big, -33.55, 11.82)

    tag = make_text_layer("INTERCONTINENTAL", FONT_BOLD, 120, (240, 200, 112, 255), tracking=0.16)
    tag = fit_layer(tag, target_w=4.0 * (S / 12.0))
    put(tag, -33.05, 10.14)

    reg = make_text_layer("N748BX", FONT_BOLD, 120, (244, 247, 252, 235), tracking=0.08)
    reg = fit_layer(reg, target_w=2.05 * (S / 12.0))
    put(reg, -35.55, 16.55)

    small = make_text_layer("BOEING", FONT_BLACK_ITALIC, 160, (242, 247, 255, 230))
    small = fit_layer(small, target_w=1.55 * (S / 12.0))
    put(small, -32.7, 9.05)

    base.convert("RGB").save(path)
    return path


# ----------------------------------------------------------------------------
# Materials
# ----------------------------------------------------------------------------
MATS = {}


def make_material(name, hex_color="#8a8f99", metallic=0.0, roughness=0.5, coat=0.0,
                  coat_rough=0.08, emission=None, emission_strength=0.0, texture=None,
                  specular=0.5, double_sided=False, ior=1.5, sheen=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = not double_sided
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = hexcol(hex_color)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Specular IOR Level"].default_value = specular
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = coat_rough
    bsdf.inputs["Sheen Weight"].default_value = sheen
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = hexcol(emission)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if texture is not None:
        img = bpy.data.images.load(str(texture), check_existing=False)
        img.colorspace_settings.name = "sRGB"
        img.pack()
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.interpolation = "Linear"
        tex.location = (-420, 220)
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    MATS[name] = mat
    return mat


def build_materials():
    log("Creating materials")
    tex_fuse = ASSETS / "fuselage_livery.png"
    tex_wing = ASSETS / "wing_skin.png"
    tex_fin = ASSETS / "fin_livery.png"
    tex_fin_port = ASSETS / "fin_livery_port.png"
    generate_fuselage_texture(tex_fuse)
    generate_wing_texture(tex_wing)
    generate_fin_texture(tex_fin, port=False)
    generate_fin_texture(tex_fin_port, port=True)

    make_material("Fuselage_Livery", metallic=0.10, roughness=0.24, coat=0.80, coat_rough=0.06,
                  texture=tex_fuse, specular=0.55)
    make_material("Wing_Skin", metallic=0.34, roughness=0.33, coat=0.35, coat_rough=0.10,
                  texture=tex_wing, specular=0.55)
    make_material("Fin_Livery", metallic=0.12, roughness=0.25, coat=0.80, coat_rough=0.06,
                  texture=tex_fin, specular=0.55)
    make_material("Fin_Livery_Port", metallic=0.12, roughness=0.25, coat=0.80, coat_rough=0.06,
                  texture=tex_fin_port, specular=0.55)
    make_material("Stabilizer_Paint", "#b9bdc4", metallic=0.35, roughness=0.34, coat=0.35, coat_rough=0.10)
    make_material("Belly_Navy", "#0b2a50", metallic=0.25, roughness=0.26, coat=0.75, coat_rough=0.07)
    make_material("Engine_Cowl", "#dfe2e6", metallic=0.32, roughness=0.25, coat=0.60, coat_rough=0.07)
    make_material("Accent_Blue", "#0d4f8f", metallic=0.45, roughness=0.22, coat=0.65, coat_rough=0.07)
    make_material("Polished_Metal", "#cfd3d8", metallic=1.0, roughness=0.12, coat=0.0)
    make_material("Gear_Metal", "#9da2aa", metallic=0.85, roughness=0.30)
    make_material("Chrome", "#e2e5e9", metallic=1.0, roughness=0.06)
    make_material("Dark_Metal", "#3e444d", metallic=0.85, roughness=0.32)
    make_material("Exhaust_Metal", "#6f5b4e", metallic=1.0, roughness=0.30)
    make_material("Core_Metal", "#81868d", metallic=0.9, roughness=0.34)
    make_material("Inlet_Dark", "#14181e", metallic=0.2, roughness=0.55, double_sided=True)
    make_material("Fan_Blade", "#b9c2cd", metallic=0.95, roughness=0.17, specular=0.65)
    make_material("Spinner_Dark", "#18202b", metallic=0.75, roughness=0.22, coat=0.5)
    make_material("Spinner_Stripe", "#eef1f5", metallic=0.2, roughness=0.28)
    make_material("Tire_Rubber", "#0b0c0e", metallic=0.0, roughness=0.78, specular=0.35)
    make_material("Hub_Metal", "#b4b8be", metallic=0.9, roughness=0.22)
    make_material("Glass_Dark", "#06111c", metallic=0.45, roughness=0.05, coat=1.0, coat_rough=0.02, specular=0.8)
    make_material("Gear_Bay_Dark", "#252a31", metallic=0.25, roughness=0.6)
    make_material("Door_Inner_Red", "#94302c", metallic=0.1, roughness=0.55)
    make_material("Nav_Red", "#ff2a1a", roughness=0.25, emission="#ff1a0c", emission_strength=8.0)
    make_material("Nav_Green", "#1dff6a", roughness=0.25, emission="#10ff55", emission_strength=8.0)
    make_material("Nav_White", "#ffffff", roughness=0.25, emission="#fff6df", emission_strength=9.0)
    make_material("Beacon_Red", "#ff2015", roughness=0.25, emission="#ff1408", emission_strength=10.0)
    make_material("Light_Warm", "#fff1cd", roughness=0.2, emission="#ffe6b0", emission_strength=12.0)
    make_material("Ground_Dark", "#141821", roughness=1.0, metallic=0.0, specular=0.05)
    make_material("Backdrop_Black", "#070a10", roughness=0.8)


# ----------------------------------------------------------------------------
# Scene / collection / mesh helpers
# ----------------------------------------------------------------------------
COL_AIR = None
COL_STAGE = None
ROOT_EMPTY = None


def setup_scene():
    global COL_AIR, COL_STAGE, ROOT_EMPTY
    # new empty scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    COL_AIR = bpy.data.collections.new("AIRCRAFT")
    COL_STAGE = bpy.data.collections.new("STAGE")
    scene.collection.children.link(COL_AIR)
    scene.collection.children.link(COL_STAGE)
    ROOT_EMPTY = bpy.data.objects.new("Boeing747_8", None)
    ROOT_EMPTY.empty_display_type = "PLAIN_AXES"
    COL_AIR.objects.link(ROOT_EMPTY)
    return scene


def link_obj(obj, collection=None, parent=None):
    coll = collection or COL_AIR
    if obj.name not in coll.objects:
        coll.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def recalc_normals(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def set_uv_from_func(mesh, func):
    """Assigns per-loop UVs using func(poly, vertex_index, loop_index) -> (u, v)."""
    uv = mesh.uv_layers.new(name="UVMap")
    flat = []
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            u, v = func(poly, vi, li)
            flat.extend((u, v))
    uv.data.foreach_set("uv", flat)


def finish_mesh_obj(name, mesh, material=None, parent=None, collection=None, smooth=True):
    mesh.update()
    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    if material is not None:
        mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj, collection, parent)
    return obj


def loft_object(name, rings, material, parent=None, collection=None, u_mode=None,
                station_param=None, ring_param=None, cap_start=None, cap_end=None,
                smooth=True, wrap_v=False, recalc=True):
    """
    Builds a lofted mesh from rings (M rings, N points each).
    u_mode 'tube': u=station_param[i], v=ring_param[j] with seam wrap at j=0 if wrap_v.
    u_mode 'wing': u=ring_param[j], v=station_param[i].
    """
    M = len(rings)
    N = len(rings[0])
    verts = [tuple(p) for ring in rings for p in ring]
    faces = []
    for i in range(M - 1):
        for j in range(N):
            j2 = (j + 1) % N
            faces.append((i * N + j, i * N + j2, (i + 1) * N + j2, (i + 1) * N + j))
    if cap_start is not None:
        ci = len(verts)
        verts.append(tuple(cap_start))
        for j in range(N):
            faces.append((ci, j, (j + 1) % N))
    if cap_end is not None:
        ci = len(verts)
        verts.append(tuple(cap_end))
        base = (M - 1) * N
        for j in range(N):
            faces.append((ci, base + (j + 1) % N, base + j))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    if recalc:
        recalc_normals(mesh)
    if u_mode is not None:
        uv = mesh.uv_layers.new(name="UVMap")
        flat = []
        for poly in mesh.polygons:
            loops = list(poly.loop_indices)
            vids = [mesh.loops[li].vertex_index for li in loops]
            main = [vi for vi in vids if vi < M * N]
            iis = [vi // N for vi in main]
            js = [vi % N for vi in main]
            has_wrap = wrap_v and (N - 1 in js) and (0 in js)
            for li, vi in zip(loops, vids):
                if vi < M * N:
                    i = vi // N
                    j = vi % N
                    if u_mode == "tube":
                        u = station_param[i]
                        v = ring_param[j]
                        if has_wrap and j == 0:
                            v = 1.0
                    else:
                        u = ring_param[j]
                        v = station_param[i]
                else:
                    # cap centre: average of the non-centre corners
                    us, vs = [], []
                    for lj, vj in zip(loops, vids):
                        if vj < M * N:
                            ii, jj = vj // N, vj % N
                            if u_mode == "tube":
                                us.append(station_param[ii])
                                vv = ring_param[jj] + (1.0 if (has_wrap and jj == 0) else 0.0)
                                vs.append(vv)
                            else:
                                us.append(ring_param[jj])
                                vs.append(station_param[ii])
                    u = sum(us) / max(1, len(us))
                    v = sum(vs) / max(1, len(vs))
                flat.extend((u, v))
        uv.data.foreach_set("uv", flat)
    return finish_mesh_obj(name, mesh, material, parent, collection, smooth)


def lathe_object(name, profile, material, parent=None, axis="X", segments=36,
                 center=(0.0, 0.0, 0.0), closed_profile=True, caps=False, smooth=True,
                 collection=None, recalc=True):
    """
    Revolves a 2D profile [(axial, radius), ...] around X or Y axis.
    If closed_profile, the profile is treated as a closed loop and joined back to the first ring.
    """
    rings = []
    prof = list(profile)
    for (a, r) in prof:
        ring = []
        for j in range(segments):
            th = 2.0 * pi * j / segments
            c_, s_ = cos(th), sin(th)
            if axis == "X":
                p = (center[0] + a, center[1] + r * c_, center[2] + r * s_)
            else:  # Y axis
                p = (center[0] + r * c_, center[1] + a, center[2] + r * s_)
            ring.append(p)
        rings.append(ring)
    M = len(rings)
    N = segments
    verts = [p for ring in rings for p in ring]
    faces = []
    loops_m = M if closed_profile else M - 1
    for i in range(loops_m):
        i2 = (i + 1) % M
        for j in range(N):
            j2 = (j + 1) % N
            faces.append((i * N + j, i * N + j2, i2 * N + j2, i2 * N + j))
    if caps and not closed_profile:
        c0 = len(verts)
        verts.append((center[0], center[1], center[2]))
        c1 = len(verts)
        if axis == "X":
            verts.append((center[0] + prof[-1][0], center[1], center[2]))
        else:
            verts.append((center[0], center[1] + prof[-1][0], center[2]))
        for j in range(N):
            j2 = (j + 1) % N
            faces.append((c0, j2, j))
            faces.append((c1, (M - 1) * N + j, (M - 1) * N + j2))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    if recalc:
        recalc_normals(mesh)
    return finish_mesh_obj(name, mesh, material, parent, collection, smooth)


def cylinder_between(name, p1, p2, radius, material, parent=None, segments=14, caps=True, collection=None):
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    axis = p2 - p1
    ln = np.linalg.norm(axis)
    if ln < 1e-8:
        return None
    ae = axis / ln
    ref = np.array([0.0, 1.0, 0.0]) if abs(ae[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ae, ref)
    u /= np.linalg.norm(u)
    v = np.cross(ae, u)
    rings = []
    for p in (p1, p2):
        ring = []
        for j in range(segments):
            th = 2.0 * pi * j / segments
            ring.append(tuple(p + radius * (cos(th) * u + sin(th) * v)))
        rings.append(ring)
    c0 = tuple(p1 - ae * 0.0)
    c1 = tuple(p2)
    # build closed cylinder using loft_object with tiny inset caps
    return loft_object(name, rings, material, parent=parent, cap_start=c0, cap_end=c1,
                       smooth=True, collection=collection)


def box_object(name, center, size, material, parent=None, rotation=(0.0, 0.0, 0.0),
               bevel=0.0, collection=None):
    mesh = bpy.data.meshes.new(name)
    hx, hy, hz = size[0] / 2.0, size[1] / 2.0, size[2] / 2.0
    verts = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
             (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = finish_mesh_obj(name, mesh, material, parent, collection, smooth=False)
    obj.location = center
    obj.rotation_euler = rotation
    if bevel > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
        mod.limit_method = "ANGLE"
    return obj


def ellipsoid_object(name, center, radii, material, parent=None, segs=32, rings=20, collection=None):
    """Clean UV ellipsoid with single pole vertices (no degenerate faces)."""
    rings = max(4, rings)
    segs = max(6, segs)
    verts = [(center[0], center[1], center[2] + radii[2])]  # top pole
    for i in range(1, rings):
        v = pi * i / rings
        for j in range(segs):
            u = 2.0 * pi * j / segs
            verts.append((center[0] + radii[0] * sin(v) * cos(u),
                          center[1] + radii[1] * sin(v) * sin(u),
                          center[2] + radii[2] * cos(v)))
    bottom = len(verts)
    verts.append((center[0], center[1], center[2] - radii[2]))
    faces = []
    # top cap
    for j in range(segs):
        j2 = (j + 1) % segs
        faces.append((0, 1 + j, 1 + j2))
    # quad bands
    for i in range(rings - 2):
        a = 1 + i * segs
        b = 1 + (i + 1) * segs
        for j in range(segs):
            j2 = (j + 1) % segs
            faces.append((a + j, b + j, b + j2, a + j2))
    # bottom cap
    last = 1 + (rings - 2) * segs
    for j in range(segs):
        j2 = (j + 1) % segs
        faces.append((bottom, last + j2, last + j))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    recalc_normals(mesh)
    return finish_mesh_obj(name, mesh, material, parent, collection, smooth=True)


def new_empty(name, location=(0, 0, 0), parent=None, collection=None):
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_size = 0.5
    obj.location = location
    link_obj(obj, collection, parent)
    return obj


def smooth_uv_sphere(name, center, radius, material, parent=None, segs=12, rings=8, collection=None):
    return ellipsoid_object(name, center, (radius, radius, radius), material, parent, segs, rings, collection)


# ----------------------------------------------------------------------------
# Airframe builders
# ----------------------------------------------------------------------------
def build_fuselage():
    log("Lofting double-bubble fuselage")
    N = 128
    xs = []
    # tail cone: dense at the tip
    n_tail = 28
    for i in range(n_tail):
        t = i / (n_tail - 1)
        s = 0.995 * (1.0 - t ** 1.55)
        xs.append(TAIL_START - s * TAIL_LEN)
    # constant barrel
    n_body = 66
    for i in range(1, n_body + 1):
        xs.append(lerp(TAIL_START, NOSE_FULL_X, i / n_body))
    # nose cap: dense near the nose tip
    n_nose = 26
    u_max = 0.997
    for i in range(1, n_nose + 1):
        t = i / n_nose
        u = u_max * sin(0.5 * pi * t)
        xs.append(NOSE_FULL_X + u * NOSE_LEN)

    rings = []
    for x in xs:
        rings.append([fuselage_point(x, 2.0 * pi * j / N) for j in range(N)])

    station_u = [(x - X_TAIL) / LENGTH for x in xs]
    ring_param = [j / N for j in range(N)]
    fus = loft_object("Fuselage", rings, MATS["Fuselage_Livery"], parent=ROOT_EMPTY,
                      u_mode="tube", station_param=station_u, ring_param=ring_param,
                      cap_start=(X_TAIL, 0.0, Z_F + 1.5), cap_end=(X_NOSE, 0.0, Z_F - 0.22),
                      wrap_v=True, smooth=True)
    return fus


def make_surface_patch(name, x_center, width_x, v_center, height_v, material,
                       corner=0.26, offset=0.022, parent=None, rings=4, segs=28):
    """Conforming rounded-rectangle glass panel on the fuselage."""
    phi_c = v_center * 2.0 * pi
    half_x = width_x / 2.0
    half_phi = height_v * 2.0 * pi / 2.0
    # rounded rectangle boundary in normalized [-1,1]^2
    pts = []
    r = corner
    # corner arcs centers
    arc_centers = [(1 - r, 1 - r, 0.0), (-(1 - r), 1 - r, pi / 2.0),
                   (-(1 - r), -(1 - r), pi), ((1 - r), -(1 - r), 1.5 * pi)]
    n_arc = max(4, segs // 4)
    for (cx, cy, a0) in arc_centers:
        for k in range(n_arc + 1):
            a = a0 + 0.5 * pi * k / n_arc
            pts.append((cx + r * cos(a), cy + r * sin(a), 1.0))
    # rings scaled toward the centre
    scales = [1.0 - (1.0 - 0.25) * (i / rings) for i in range(rings)]
    n_ring = len(pts)
    verts = []
    for sc in scales:
        for (ax, ay, _) in pts:
            xx = x_center + ax * half_x * sc
            vv = v_center + ay * (half_phi / (2.0 * pi)) * sc
            p, nrm = fuselage_normal(xx, vv * 2.0 * pi)
            verts.append((p[0] + nrm[0] * offset, p[1] + nrm[1] * offset, p[2] + nrm[2] * offset))
    # centre vertex
    pc, nc = fuselage_normal(x_center, phi_c)
    ci = len(verts)
    verts.append((pc[0] + nc[0] * offset, pc[1] + nc[1] * offset, pc[2] + nc[2] * offset))
    faces = []
    # inner ring to centre
    inner = (rings - 1) * n_ring
    for j in range(n_ring):
        j2 = (j + 1) % n_ring
        faces.append((ci, inner + j, inner + j2))
    for ri in range(rings - 1):
        a = ri * n_ring
        b = (ri + 1) * n_ring
        for j in range(n_ring):
            j2 = (j + 1) % n_ring
            faces.append((a + j, b + j, b + j2, a + j2))
    # orient faces consistently outward
    v0, v1, v2 = (np.array(verts[faces[0][0]]), np.array(verts[faces[0][1]]), np.array(verts[faces[0][2]]))
    fn = np.cross(v1 - v0, v2 - v0)
    if float(np.dot(fn, np.array(nc))) < 0.0:
        faces = [tuple(reversed(f)) for f in faces]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    return finish_mesh_obj(name, mesh, material, parent=parent, smooth=True)


def build_cockpit_glazing():
    # Cockpit glazing is painted flush into the fuselage livery texture.
    return


def build_belly_fairing_and_dorsal():
    log("Shaping wing-body fairing and dorsal fin fillet")
    # wing-body fairing: buried ellipsoid, reads as a smooth belly bulge
    ellipsoid_object("WingBodyFairing", (-1.2, 0.0, 3.58), (9.8, 4.02, 1.10),
                     MATS["Belly_Navy"], parent=ROOT_EMPTY, segs=56, rings=28)

    # dorsal fin fillet lofted along the crown
    M, K = 36, 23
    xs = [lerp(-31.6, -12.8, i / (M - 1)) for i in range(M)]
    HMAX = 3.55
    verts = []
    for x in xs:
        t = sstep(-12.8, -31.6, x)
        h = HMAX * (t ** 1.88)
        w = 0.18 + 0.97 * t
        W, B, dz, hu, nw, nh, s = fuselage_params(x)
        W = max(W, 1e-3)
        zc = fuselage_top_z(x, 0.0)
        yy = clamp(w / W, 0.0, 0.98)
        ze = Z_F + dz + B * sqrt(1.0 - yy * yy) - 0.07
        for j in range(K):
            a = -1.0 + 2.0 * j / (K - 1)
            prof = (1.0 - abs(a) ** 1.8) ** 0.85
            z = ze + (zc + h - ze) * prof
            verts.append((x, a * w, z))
    faces = []
    for i in range(M - 1):
        for j in range(K - 1):
            faces.append((i * K + j, (i + 1) * K + j, (i + 1) * K + j + 1, i * K + j + 1))
    mesh = bpy.data.meshes.new("DorsalFin")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    finish_mesh_obj("DorsalFin", mesh, MATS["Belly_Navy"], parent=ROOT_EMPTY, smooth=True)

    # SATCOM radome bump
    zt = fuselage_top_z(-7.6, 0.0)
    ellipsoid_object("SatcomRadome", (-7.6, 0.0, zt - 0.035), (0.85, 0.37, 0.18),
                     MATS["Fuselage_Livery"] if False else MATS["Engine_Cowl"],
                     parent=ROOT_EMPTY, segs=24, rings=10)


# ----------------------------------------------------------------------------
# Wings
# ----------------------------------------------------------------------------
WING_STATIONS = [0.0, 1.7, 3.2, 4.7, 6.2, 7.7, 9.2, 10.4, 11.4, 12.0, 12.8, 14.2,
                 15.8, 17.4, 19.0, 20.6, 22.2, 23.8, 25.4, 27.0, 28.4, 29.8,
                 31.0, 32.0, 32.8, 33.5, 34.2]


def wing_ring(y, side, s_values):
    le, te, c, qc = wing_planform(y)
    t = wing_thickness(y)
    m = wing_camber(y)
    tw = wing_twist(y)
    zc = wing_zc(y)
    info = airfoil_ring(s_values, t, m, 0.42, close_mode="both")
    pts = []
    s_list = []
    for s, sign, zf in info:
        xloc = -c * (s - 0.25)
        x = qc + xloc * cos(tw)
        z = zc + xloc * sin(tw) + zf * c
        pts.append((x, side * y, z))
        s_list.append(s)
    return pts, s_list


def build_half_wing(side, suffix):
    s_values = cosine_samples(0.0, 1.0, 29)
    rings = []
    ring_param_ref = None
    for y in WING_STATIONS:
        ring, s_list = wing_ring(y, side, s_values)
        rings.append(ring)
        if ring_param_ref is None:
            ring_param_ref = s_list
    station_v = [y / WING_SPAN for y in WING_STATIONS]
    le0, te0, c0, qc0 = wing_planform(0.0)
    le1, te1, c1, qc1 = wing_planform(WING_SPAN)
    wing = loft_object(f"Wing_{suffix}", rings, MATS["Wing_Skin"], parent=ROOT_EMPTY,
                       u_mode="wing", station_param=station_v, ring_param=ring_param_ref,
                       cap_start=(qc0, side * 0.0, wing_zc(0.0)),
                       cap_end=(qc1, side * WING_SPAN, wing_zc(WING_SPAN)), smooth=True)
    # flap track fairings (canoe-shaped pods under the trailing edge)
    for idx, yf in enumerate([9.6, 14.2, 18.8, 23.4, 28.0]):
        le, te, c, qc = wing_planform(yf)
        zc = wing_zc(yf) - 0.43
        length = 5.6 - 0.05 * yf
        n_st = 12
        segs = 16
        frings = []
        for i in range(n_st):
            tt = i / (n_st - 1)
            f = sin(pi * (tt ** 0.72)) ** 0.72
            r_y = 0.04 + 0.28 * f
            r_z = 0.05 + 0.44 * f
            cx_ = te + 1.05 - length * tt
            ring = []
            for j in range(segs):
                a = 2.0 * pi * j / segs
                ring.append((cx_, side * yf + r_y * cos(a), zc + r_z * sin(a)))
            frings.append(ring)
        loft_object(f"FlapTrack_{suffix}_{idx}", frings, MATS["Stabilizer_Paint"], parent=ROOT_EMPTY,
                    cap_start=(te + 1.05, side * yf, zc),
                    cap_end=(te + 1.05 - length, side * yf, zc), smooth=True)
    # wingtip navigation light
    le, te, c, qc = wing_planform(WING_SPAN)
    tip_z = wing_zc(WING_SPAN) + 0.02
    tip_x = le - 0.35 * c
    name = "NavLight_Port" if side > 0 else "NavLight_Starboard"
    mat = MATS["Nav_Red"] if side > 0 else MATS["Nav_Green"]
    ellipsoid_object(name, (tip_x, side * (WING_SPAN + 0.03), tip_z), (0.13, 0.15, 0.08),
                     mat, parent=ROOT_EMPTY, segs=14, rings=8)


# ----------------------------------------------------------------------------
# Vertical fin + rudder
# ----------------------------------------------------------------------------
def fin_planform(z):
    t = clamp((z - FIN_Z0) / (FIN_Z1 - FIN_Z0), 0.0, 1.0)
    le = lerp(-27.15, -35.45, t)
    te = lerp(-37.05, -38.10, t)
    mid = 0.5 * (le + te)
    c = le - te
    tt = lerp(0.078, 0.060, t)
    if t > 0.972:
        q = clamp((t - 0.972) / 0.028, 0.0, 1.0)
        f = sqrt(max(0.0, 1.0 - q * q))
        c *= 0.86 + 0.14 * f
        tt *= 0.35 + 0.65 * f
    le2 = mid + 0.5 * c
    te2 = mid - 0.5 * c
    return le2, te2, c, tt


def fin_ring(z, s_values, close_mode):
    le, te, c, tt = fin_planform(z)
    info = airfoil_ring(s_values, tt, 0.0, close_mode=close_mode)
    pts = []
    for s, sign, zf in info:
        x = le - c * s
        y = zf * c
        pts.append((x, y, z))
    return pts


def build_fin_piece(name, s_lo, s_hi, n_s, n_z=22):
    close_mode = "both"
    if abs(s_lo) < 1e-9 and abs(s_hi - 1.0) > 1e-9:
        close_mode = "le"
    elif abs(s_lo) > 1e-9 and abs(s_hi - 1.0) < 1e-9:
        close_mode = "te"
    s_vals = cosine_samples(s_lo, s_hi, n_s)
    z_vals = cosine_samples(FIN_Z0, FIN_Z1, n_z)
    rings = [fin_ring(z, s_vals, close_mode) for z in z_vals]
    N = len(rings[0])
    M = len(rings)
    verts = [tuple(p) for ring in rings for p in ring]
    faces = []
    for i in range(M - 1):
        for j in range(N):
            j2 = (j + 1) % N
            faces.append((i * N + j, i * N + j2, (i + 1) * N + j2, (i + 1) * N + j))
    # caps
    le0, te0, c0, tt0 = fin_planform(FIN_Z0)
    le1, te1, c1, tt1 = fin_planform(FIN_Z1)
    cstart = len(verts)
    verts.append((0.5 * (le0 + te0), 0.0, FIN_Z0))
    cend = len(verts)
    verts.append((0.5 * (le1 + te1), 0.0, FIN_Z1))
    for j in range(N):
        j2 = (j + 1) % N
        faces.append((cstart, j, j2))
        base = (M - 1) * N
        faces.append((cend, base + j2, base + j))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    recalc_normals(mesh)

    def uv_fn(poly, vi, li):
        x, y, z = verts[vi]
        u = (x - FIN_UX0) / (FIN_UX1 - FIN_UX0)
        v = (z - FIN_UZ0) / (FIN_UZ1 - FIN_UZ0)
        return (u, v)

    set_uv_from_func(mesh, uv_fn)
    mesh.materials.append(MATS["Fin_Livery"])        # starboard side
    mesh.materials.append(MATS["Fin_Livery_Port"])   # port side
    mesh.update()
    for poly in mesh.polygons:
        poly.material_index = 1 if poly.center.y > 0.0 else 0
    return finish_mesh_obj(name, mesh, None, parent=ROOT_EMPTY, smooth=True)


def build_tail():
    log("Building fin, rudder, stabilisers and elevators")
    build_fin_piece("Fin_Fixed", 0.0, 0.740, 20, 22)
    build_fin_piece("Rudder", 0.746, 1.0, 14, 22)

    # horizontal stabilisers & elevators
    STAB_SPAN = 11.0
    TAN_STAB = tan(radians(32.0))
    TAN_STAB_DIH = tan(radians(2.5))

    def stab_planform(y):
        y = clamp(y, 0.0, STAB_SPAN)
        c = 8.2 - (5.6 / STAB_SPAN) * y
        qc = -29.3 - TAN_STAB * y
        le = qc + 0.25 * c
        te = qc - 0.75 * c
        return le, te, c, qc

    def stab_zc(y):
        return 8.32 + TAN_STAB_DIH * y

    def stab_thickness(y):
        return lerp(0.092, 0.078, clamp(y / STAB_SPAN))

    def stab_ring(y, side, s_values, close_mode):
        le, te, c, qc = stab_planform(y)
        tt = stab_thickness(y)
        info = airfoil_ring(s_values, tt, 0.0, close_mode=close_mode)
        zc = stab_zc(y)
        pts = []
        for s, sign, zf in info:
            x = qc - c * (s - 0.25)
            z = zc + zf * c
            pts.append((x, side * y, z))
        return pts

    y_stations = [0.0, 1.4, 2.8, 4.2, 5.6, 7.0, 8.4, 9.6, 10.4, 11.0]
    for side, suffix in ((1.0, "L"), (-1.0, "R")):
        # fixed stabiliser
        s_vals = cosine_samples(0.0, 0.72, 18)
        rings = [stab_ring(y, side, s_vals, "le") for y in y_stations]
        le0, te0, c0, qc0 = stab_planform(0.0)
        le1, te1, c1, qc1 = stab_planform(STAB_SPAN)
        loft_object(f"Tailplane_{suffix}", rings, MATS["Stabilizer_Paint"], parent=ROOT_EMPTY,
                    cap_start=(qc0, side * 0.0, stab_zc(0.0)),
                    cap_end=(qc1, side * STAB_SPAN, stab_zc(STAB_SPAN)), smooth=True)
        # elevator
        s_vals = cosine_samples(0.724, 1.0, 12)
        rings = [stab_ring(y, side, s_vals, "te") for y in y_stations]
        loft_object(f"Elevator_{suffix}", rings, MATS["Stabilizer_Paint"], parent=ROOT_EMPTY,
                    cap_start=(qc0 - c0 * 0.47, side * 0.0, stab_zc(0.0)),
                    cap_end=(qc1 - c1 * 0.47, side * STAB_SPAN, stab_zc(STAB_SPAN)), smooth=True)
    # tail white navigation light
    ellipsoid_object("NavLight_Tail", (X_TAIL + 0.04, 0.0, Z_F + 1.5 + 0.62), (0.10, 0.10, 0.10),
                     MATS["Nav_White"], parent=ROOT_EMPTY, segs=12, rings=8)


# ----------------------------------------------------------------------------
# Engines (4 x GEnx-2B67 style high-bypass turbofans)
# ----------------------------------------------------------------------------
FAN_L = -1.12
ENGINE_SEGS = 72


def build_fan_blades(fan_empty, name):
    n_blades = 22
    n_rad = 11
    n_ch = 7
    verts = []
    faces = []
    for b in range(n_blades):
        phase = 2.0 * pi * b / n_blades
        base = len(verts)
        # grid layout: radial i, chord k, thickness side s (top/bottom)
        for i in range(n_rad):
            t = i / (n_rad - 1)
            r = 0.335 + 0.985 * t
            chord = 0.335 + 0.255 * (t ** 0.85)
            beta = radians(lerp(27.0, 63.0, t ** 0.9))
            sweep = 0.22 * (t ** 1.45)
            th = 0.016 * (1.0 - 0.35 * t)
            for k in range(n_ch):
                c_ = -0.5 + k / (n_ch - 1)
                camber = 0.045 * t * (1.0 - (2.0 * c_) ** 2)
                for ss in (1.0, -1.0):
                    ax = c_ * chord * sin(beta) + camber + ss * th * cos(beta)
                    tang = c_ * chord * cos(beta) - ss * th * sin(beta)
                    theta = phase + sweep + tang / r
                    verts.append((ax, r * cos(theta), r * sin(theta)))
        def vid(i, k, s):
            return base + (i * n_ch + k) * 2 + s
        for i in range(n_rad - 1):
            for k in range(n_ch - 1):
                for s in (0, 1):
                    faces.append((vid(i, k, s), vid(i + 1, k, s), vid(i + 1, k + 1, s), vid(i, k + 1, s)))
                # trailing/leading chord edges
                faces.append((vid(i, k, 0), vid(i, k, 1), vid(i + 1, k, 1), vid(i + 1, k, 0)))
                faces.append((vid(i, k + 1, 0), vid(i + 1, k + 1, 0), vid(i + 1, k + 1, 1), vid(i, k + 1, 1)))
            # tip/root edges
            faces.append((vid(i, 0, 0), vid(i, 0, 1), vid(i, n_ch - 1, 1), vid(i, n_ch - 1, 0)))
            faces.append((vid(i + 1, n_ch - 1, 0), vid(i + 1, n_ch - 1, 1), vid(i + 1, 0, 1), vid(i + 1, 0, 0)))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    recalc_normals(mesh)
    return finish_mesh_obj(name, mesh, MATS["Fan_Blade"], parent=fan_empty, smooth=True)


def build_engine(root_engine, fan_empty, cowl=True):
    """All child geometry lives in engine-local coords: x=0 at inlet lip, aft is negative x."""
    m_cowl = MATS["Engine_Cowl"]
    m_pol = MATS["Polished_Metal"]
    m_chrome = MATS["Chrome"]
    m_dark = MATS["Dark_Metal"]
    m_inlet = MATS["Inlet_Dark"]
    m_exh = MATS["Exhaust_Metal"]
    m_core = MATS["Core_Metal"]

    # inlet lip (solid revolved profile)
    lip = [(-0.37, 1.690), (-0.18, 1.688), (-0.055, 1.655), (0.000, 1.600),
           (-0.004, 1.550), (-0.045, 1.490), (-0.12, 1.445), (-0.26, 1.425),
           (-0.26, 1.500), (-0.14, 1.530), (-0.05, 1.585), (-0.06, 1.625),
           (-0.17, 1.650), (-0.37, 1.655)]
    lathe_object("InletLip", lip, m_pol, parent=root_engine, axis="X", segments=ENGINE_SEGS, closed_profile=True)

    # dark acoustic inlet barrel
    barrel = [(-0.26, 1.425), (-1.38, 1.318), (-1.38, 1.295), (-0.26, 1.375)]
    lathe_object("InletBarrel", barrel, m_inlet, parent=root_engine, axis="X", segments=ENGINE_SEGS, closed_profile=True)

    # fan cowl: closed thick shell
    cowl_prof = [(-0.36, 1.690), (-1.30, 1.705), (-2.40, 1.696), (-3.40, 1.676), (-4.12, 1.650),
                 (-4.12, 1.572), (-3.40, 1.598), (-2.40, 1.618), (-1.30, 1.628), (-0.36, 1.602)]
    lathe_object("FanCowl", cowl_prof, m_cowl, parent=root_engine, axis="X", segments=ENGINE_SEGS, closed_profile=True)

    # chrome trim ring behind inlet lip
    trim = [(-0.36, 1.694), (-0.47, 1.701), (-0.47, 1.688), (-0.36, 1.680)]
    lathe_object("InletTrim", trim, m_chrome, parent=root_engine, axis="X", segments=ENGINE_SEGS, closed_profile=True)

    # navy livery band
    band = [(-0.60, 1.714), (-0.98, 1.717), (-0.98, 1.700), (-0.60, 1.696)]
    lathe_object("CowlBand", band, MATS["Accent_Blue"], parent=root_engine, axis="X", segments=ENGINE_SEGS, closed_profile=True)
    band2 = [(-0.53, 1.711), (-0.56, 1.713), (-0.56, 1.700), (-0.53, 1.698)]
    lathe_object("CowlPin", band2, MATS["Polished_Metal"], parent=root_engine, axis="X", segments=ENGINE_SEGS, closed_profile=True)

    # cowl panel seams
    for idx, lx in enumerate((-2.15, -3.35)):
        seam = [(lx - 0.018, 1.704), (lx + 0.018, 1.704), (lx + 0.018, 1.696), (lx - 0.018, 1.696)]
        lathe_object(f"CowlSeam_{idx}", seam, m_dark, parent=root_engine, axis="X", segments=ENGINE_SEGS, closed_profile=True)

    # fan backing disk
    disk = [(-1.62, 1.335), (-1.50, 1.335), (-1.50, 0.03), (-1.62, 0.03)]
    lathe_object("FanBacking", disk, m_dark, parent=root_engine, axis="X", segments=ENGINE_SEGS, closed_profile=True)

    # spinner (lives under the rotating fan empty; coordinates relative to FAN_L)
    spin_eng = [(-0.73, 0.018), (-0.80, 0.115), (-0.93, 0.225), (-1.10, 0.315),
                (-1.28, 0.360), (-1.38, 0.360), (-1.38, 0.04), (-1.28, 0.025)]
    spin_local = [(lx - FAN_L, r) for lx, r in spin_eng]
    lathe_object("Spinner", spin_local, MATS["Spinner_Dark"], parent=fan_empty, axis="X",
                 segments=40, closed_profile=True)

    # white spiral on spinner
    n_sw = 36
    sw_verts = []
    sw_faces = []
    for i in range(n_sw + 1):
        t = lerp(0.16, 0.95, i / n_sw)
        lx = lerp(-0.815, -1.335, t) - FAN_L
        r = 0.365 * (t ** 0.82) + 0.012
        ang = 2.0 * pi * 1.10 * t + 0.5
        for da in (-0.085, 0.085):
            a = ang + da
            sw_verts.append((lx, r * cos(a), r * sin(a)))
    for i in range(n_sw):
        a = i * 2
        sw_faces.append((a, a + 1, a + 3, a + 2))
    mesh = bpy.data.meshes.new("SpinnerSpiral")
    mesh.from_pydata(sw_verts, [], sw_faces)
    mesh.update()
    finish_mesh_obj("SpinnerSpiral", mesh, MATS["Spinner_Stripe"], parent=fan_empty, smooth=True)

    # fan blades under rotating empty
    build_fan_blades(fan_empty, "FanBlades")

    # ---- bypass nozzle with chevrons ----
    def chevron_grid(name, rows, chev_base, amp, n_chev, segs, mat, inward=False):
        rings = []
        for ri, (r, l0, is_chev) in enumerate(rows):
            ring = []
            for j in range(segs):
                a = 2.0 * pi * j / segs
                lx = l0
                if is_chev:
                    lx = chev_base + amp * cos(n_chev * a)
                ring.append((lx, r * cos(a), r * sin(a)))
            rings.append(ring)
        M = len(rings)
        N = segs
        verts = [p for ring in rings for p in ring]
        faces = []
        for i in range(M - 1):
            for j in range(N):
                j2 = (j + 1) % N
                if inward:
                    faces.append((i * N + j, (i + 1) * N + j, (i + 1) * N + j2, i * N + j2))
                else:
                    faces.append((i * N + j, i * N + j2, (i + 1) * N + j2, (i + 1) * N + j))
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        finish_mesh_obj(name, mesh, mat, parent=root_engine, smooth=True)

    # outer bypass nozzle (chevron trailing edge, 16 lobes)
    BYP_N = 16
    BYP_SEGS = BYP_N * 8
    byp_rows = [(1.650, -4.12, False), (1.625, -4.55, False), (1.592, -4.98, False),
                (1.555, -5.42, False), (1.510, -5.85, False), (1.490, -6.05, True)]
    chevron_grid("BypassNozzleOuter", byp_rows, -6.05, 0.22, BYP_N, BYP_SEGS, m_cowl, inward=False)
    byp_inner_rows = [(1.572, -4.14, False), (1.535, -4.60, False), (1.500, -5.08, False),
                      (1.470, -5.55, False), (1.440, -5.96, False), (1.420, -6.03, True)]
    chevron_grid("BypassNozzleInner", byp_inner_rows, -6.03, 0.22, BYP_N, BYP_SEGS, m_inlet, inward=True)
    # lip joining outer & inner trailing edges
    def chevron_lip(name, r_outer, r_inner, chev_base, amp, n_chev, segs, mat):
        verts = []
        for j in range(segs):
            a = 2.0 * pi * j / segs
            lx = chev_base + amp * cos(n_chev * a)
            verts.append((lx, r_outer * cos(a), r_outer * sin(a)))
            verts.append((lx, r_inner * cos(a), r_inner * sin(a)))
        faces = []
        for j in range(segs):
            j2 = (j + 1) % segs
            faces.append((2 * j, 2 * j + 1, 2 * j2 + 1, 2 * j2))
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        finish_mesh_obj(name, mesh, mat, parent=root_engine, smooth=True)
    chevron_lip("BypassLip", 1.490, 1.420, -6.05, 0.22, BYP_N, BYP_SEGS, m_dark)

    # ---- core cowl & chevron core nozzle ----
    core_cowl = [(-4.14, 1.11), (-5.30, 0.975), (-6.27, 0.83),
                 (-6.27, 0.78), (-5.30, 0.905), (-4.24, 1.035)]
    lathe_object("CoreCowl", core_cowl, m_core, parent=root_engine, axis="X", segments=ENGINE_SEGS, closed_profile=True)

    CORE_N = 18
    CORE_SEGS = CORE_N * 8
    core_rows = [(0.825, -6.25, False), (0.77, -6.70, False), (0.715, -7.15, False),
                 (0.66, -7.60, False), (0.63, -7.90, False), (0.595, -8.08, True)]
    chevron_grid("CoreNozzle", core_rows, -8.08, 0.16, CORE_N, CORE_SEGS, m_exh, inward=False)
    # inner core liner, dark
    core_in = [(0.79, -6.28, False), (0.70, -7.0, False), (0.615, -7.75, False), (0.585, -8.05, True)]
    chevron_grid("CoreNozzleInner", core_in, -8.05, 0.16, CORE_N, CORE_SEGS, m_inlet, inward=True)
    chevron_lip("CoreLip", 0.595, 0.585, -8.08, 0.16, CORE_N, CORE_SEGS, m_exh)

    # exhaust centre plug
    plug = [(-7.80, 0.012), (-7.80, 0.29), (-8.22, 0.24), (-8.65, 0.10), (-8.86, 0.010)]
    lathe_object("ExhaustPlug", plug, m_exh, parent=root_engine, axis="X", segments=36, closed_profile=True)

    # ---- pylon ----
    # wing geometry at engine span station (engine root knows its own world x/y; pylon built in local coords)
    # caller passes wing span station through root_engine["wing_y"] custom property
    # (set in build_engines)
    build_engine_pylon(root_engine, fan_empty, cowl)


ENGINE_AHEAD = 5.7


def build_engine_pylon(root_engine, fan_empty, cowl=True):
    """Pylon lofted in engine-local coordinates (z=0 is the engine centreline)."""
    y_w = float(root_engine.get("wing_y", 11.0))
    z_eng = float(root_engine.location.z)
    le, te, c, qc = wing_planform(y_w)
    z_wing_center = wing_zc(y_w)
    t = wing_thickness(y_w)
    # actual wing lower skin around 35-40% chord, in engine-local z
    z_lower_local = (z_wing_center - 0.45 * t * c) - z_eng
    top_z = z_lower_local + 0.50
    z_bot = 1.50  # inside the top of the nacelle (radius 1.70)
    # wing LE local x = -ENGINE_AHEAD
    top_front = -(ENGINE_AHEAD - 0.32)
    top_back = -(ENGINE_AHEAD + 0.35 * c)
    top_center = 0.5 * (top_front + top_back)
    top_half = max(0.9, 0.5 * (top_front - top_back))
    M = 10
    N = 28
    rings = []
    for i in range(M):
        tt = i / (M - 1)
        cz = lerp(z_bot, top_z, tt)
        cl = lerp(-3.05, top_center, tt ** 0.92)
        hl = lerp(2.55, top_half, tt)
        hw = lerp(0.32, 0.40, tt)
        ring = []
        for j in range(N):
            a = 2.0 * pi * j / N
            ca, sa = cos(a), sin(a)
            ex = math.copysign(abs(ca) ** 0.92, ca)
            ey = math.copysign(abs(sa) ** 0.92, sa)
            ring.append((cl + hl * ex, hw * ey, cz))
        rings.append(ring)
    loft_object("EnginePylon", rings, MATS["Stabilizer_Paint"], parent=root_engine,
                cap_start=(-3.05, 0.0, z_bot), cap_end=(top_center, 0.0, top_z), smooth=True)


def build_engines():
    log("Building four GEnx turbofans with pylons and spinning fan groups")
    specs = [
        ("InnerL", +1.0, 10.8), ("InnerR", -1.0, 10.8),
        ("OuterL", +1.0, 20.6), ("OuterR", -1.0, 20.6),
    ]
    for label, side, y_w in specs:
        le, te, c, qc = wing_planform(y_w)
        x_inlet = le + ENGINE_AHEAD
        z_eng = wing_zc(y_w) - 1.85
        root = new_empty(f"Engine_{label}", (x_inlet, side * y_w, z_eng), parent=ROOT_EMPTY)
        root["wing_y"] = y_w
        root["x_inlet"] = x_inlet
        fan = new_empty(f"Fan_{label}", (FAN_L, 0.0, 0.0), parent=root)
        build_engine(root, fan)
        # fan hub barrel behind the spinner (rotates with the fan empty)
        lathe_object(f"FanHub_{label}", [(-0.22, 0.345), (0.08, 0.345), (0.08, 0.02), (-0.22, 0.02)],
                     MATS["Spinner_Dark"], parent=fan, axis="X", segments=32, closed_profile=True)


# ----------------------------------------------------------------------------
# Landing gear
# ----------------------------------------------------------------------------
def tire_profile(R, width, hub_R):
    w = width
    rc = hub_R * 0.94
    return [
        (-0.36 * w, rc), (-0.50 * w, rc + 0.075), (-0.50 * w, R - 0.13),
        (-0.42 * w, R - 0.045), (-0.34 * w, R),
        (-0.23 * w, R), (-0.19 * w, R - 0.014), (-0.13 * w, R - 0.014), (-0.09 * w, R),
        (0.09 * w, R), (0.13 * w, R - 0.014), (0.19 * w, R - 0.014), (0.23 * w, R),
        (0.34 * w, R), (0.42 * w, R - 0.045), (0.50 * w, R - 0.13),
        (0.50 * w, rc + 0.075), (0.36 * w, rc),
    ]


def hub_profile(width, hub_R):
    hw = width * 0.38
    return [
        (-hw, hub_R * 0.95), (-hw, hub_R * 1.03), (-hw * 0.8, hub_R * 1.055),
        (hw * 0.8, hub_R * 1.055), (hw, hub_R * 1.03), (hw, hub_R * 0.95),
        (hw * 0.6, hub_R * 0.62), (hw * 0.18, hub_R * 0.34), (0.004, 0.035),
        (-hw * 0.18, hub_R * 0.34), (-hw * 0.6, hub_R * 0.62),
    ]


def build_wheel(name, center, R, width, hub_R, parent, segments=36):
    lathe_object(name + "_Tire", tire_profile(R, width, hub_R), MATS["Tire_Rubber"],
                 parent=parent, axis="Y", segments=segments, center=center, closed_profile=True)
    lathe_object(name + "_Hub", hub_profile(width, hub_R), MATS["Hub_Metal"],
                 parent=parent, axis="Y", segments=28, center=center, closed_profile=True)


def build_nose_gear():
    gear = new_empty("Gear_Nose", (30.2, 0.0, 0.0), parent=ROOT_EMPTY)
    R, W_, HR = 0.54, 0.46, 0.27
    for idx, yy in enumerate((-0.40, 0.40)):
        build_wheel(f"NoseWheel_{idx}", (0.0, yy, R), R, W_, HR, gear)
    cylinder_between("NoseAxle", (0.0, -0.72, R), (0.0, 0.72, R), 0.082, MATS["Chrome"], parent=gear)
    # strut
    cylinder_between("NoseStrutTop", (0.0, 0.0, 2.50), (0.0, 0.0, 1.32), 0.145, MATS["Gear_Metal"], parent=gear)
    cylinder_between("NoseStrutCollar", (0.0, 0.0, 1.35), (0.0, 0.0, 1.22), 0.165, MATS["Chrome"], parent=gear)
    cylinder_between("NoseStrutPiston", (0.0, 0.0, 1.28), (0.0, 0.0, R), 0.105, MATS["Chrome"], parent=gear)
    # torque links
    cylinder_between("NoseTorque1", (0.13, 0.0, 1.26), (0.34, 0.0, 1.03), 0.032, MATS["Dark_Metal"], parent=gear)
    cylinder_between("NoseTorque2", (0.34, 0.0, 1.03), (0.15, 0.0, 0.64), 0.032, MATS["Dark_Metal"], parent=gear)
    # drag brace
    cylinder_between("NoseDragBrace", (-0.09, 0.0, 1.95), (0.85, 0.0, 2.33), 0.048, MATS["Gear_Metal"], parent=gear)
    cylinder_between("NoseDragBrace2", (-0.09, 0.0, 1.58), (0.75, 0.0, 2.33), 0.040, MATS["Gear_Metal"], parent=gear)
    # landing/taxi lights on strut front
    for idx, yy in enumerate((-0.24, 0.24)):
        lathe_object(f"NoseLight_{idx}", [(-0.02, 0.075), (0.06, 0.075), (0.06, 0.02), (-0.02, 0.02)],
                     MATS["Light_Warm"], parent=gear, axis="X", segments=18, center=(0.15, yy, 1.28), closed_profile=True)
    # dark bay slab
    box_object("NoseGearBay", (0.0, 0.0, 2.445), (1.45, 0.98, 0.06), MATS["Gear_Bay_Dark"], parent=gear)
    # open bay doors
    box_object("NoseDoor_L", (0.05, 0.60, 2.07), (1.16, 0.04, 0.56), MATS["Engine_Cowl"], parent=gear,
               rotation=(radians(-14.0), 0.0, 0.0), bevel=0.01)
    box_object("NoseDoor_R", (0.05, -0.60, 2.07), (1.16, 0.04, 0.56), MATS["Engine_Cowl"], parent=gear,
               rotation=(radians(14.0), 0.0, 0.0), bevel=0.01)


def build_main_gear(name, xg, yg, z_top, is_body=False):
    gear = new_empty(name, (xg, yg, 0.0), parent=ROOT_EMPTY)
    R, W_, HR = 0.62, 0.46, 0.305
    for ix in (-0.82, 0.82):
        for iy in (-0.345, 0.345):
            build_wheel(f"{name}_Wheel_{'f' if ix > 0 else 'a'}{'o' if iy > 0 else 'i'}",
                        (ix, iy, R), R, W_, HR, gear)
        cylinder_between(f"{name}_Axle_{'f' if ix > 0 else 'a'}", (ix, -0.66, R), (ix, 0.66, R), 0.078,
                         MATS["Chrome"], parent=gear)
    # bogie beam
    cylinder_between(name + "_Bogie", (-1.18, 0.0, 1.20), (1.18, 0.0, 1.20), 0.105, MATS["Gear_Metal"], parent=gear)
    lathe_object(name + "_Pivot", [(-0.20, 0.16), (0.20, 0.16), (0.20, 0.03), (-0.20, 0.03)],
                 MATS["Gear_Metal"], parent=gear, axis="Y", segments=24, center=(0.0, 0.0, 1.20), closed_profile=True)
    # main strut
    cylinder_between(name + "_Strut", (0.0, 0.0, z_top), (0.0, 0.0, 1.84), 0.17, MATS["Gear_Metal"], parent=gear)
    cylinder_between(name + "_Collar", (0.0, 0.0, 1.89), (0.0, 0.0, 1.76), 0.19, MATS["Chrome"], parent=gear)
    cylinder_between(name + "_Piston", (0.0, 0.0, 1.82), (0.0, 0.0, 1.20), 0.12, MATS["Chrome"], parent=gear)
    # torque links
    cylinder_between(name + "_Torque1", (0.18, 0.0, 1.78), (0.42, 0.0, 1.53), 0.045, MATS["Dark_Metal"], parent=gear)
    cylinder_between(name + "_Torque2", (0.42, 0.0, 1.53), (0.20, 0.0, 1.28), 0.045, MATS["Dark_Metal"], parent=gear)
    # A-frame braces
    zmid = lerp(1.95, z_top, 0.20)
    cylinder_between(name + "_Brace1", (0.0, 0.0, zmid), (-0.95, 0.0, z_top - 0.06), 0.065, MATS["Gear_Metal"], parent=gear)
    cylinder_between(name + "_Brace2", (0.0, 0.0, zmid), (0.72, 0.0, z_top - 0.06), 0.060, MATS["Gear_Metal"], parent=gear)
    # side hydraulic line
    cylinder_between(name + "_Line", (0.13, 0.14, z_top - 0.25), (0.13, 0.14, 1.95), 0.022, MATS["Dark_Metal"], parent=gear)
    if is_body:
        side = 1.0 if yg > 0 else -1.0
        box_object(name + "_Door", (0.05, side * 0.86, 2.16), (2.45, 0.045, 0.82), MATS["Engine_Cowl"],
                   parent=gear, rotation=(radians(-side * 16.0), 0.0, 0.0), bevel=0.01)


def build_landing_gear():
    log("Building landing gear (nose + 4 four-wheel bogies)")
    build_nose_gear()
    # wing gear (under wing), body gear (under fuselage)
    build_main_gear("Gear_WingL", -3.20, 5.15, 4.30, is_body=False)
    build_main_gear("Gear_WingR", -3.20, -5.15, 4.30, is_body=False)
    build_main_gear("Gear_BodyL", -5.00, 2.65, 2.68, is_body=True)
    build_main_gear("Gear_BodyR", -5.00, -2.65, 2.68, is_body=True)


# ----------------------------------------------------------------------------
# Small exterior details
# ----------------------------------------------------------------------------
def blade_antenna(name, x, zbase, mat, parent=None, scale=1.0):
    h = 0.55 * scale
    w = 0.20 * scale
    th = 0.022 * scale
    verts = [(x + w, -th, zbase - 0.03), (x - w, -th, zbase - 0.03), (x - w * 1.1, -th * 0.5, zbase + h),
             (x + w, th, zbase - 0.03), (x - w, th, zbase - 0.03), (x - w * 1.1, th * 0.5, zbase + h)]
    faces = [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    recalc_normals(mesh)
    return finish_mesh_obj(name, mesh, mat, parent=parent, smooth=False)


def build_details():
    log("Adding antennas, beacons, pitots and APU exhaust")
    # blade antennas on crown
    for idx, (x, sc) in enumerate([(21.5, 1.0), (-2.5, 0.9), (-14.5, 0.85), (-19.5, 0.8)]):
        zt = fuselage_top_z(x, 0.0)
        blade_antenna(f"BladeAntenna_{idx}", x, zt, MATS["Engine_Cowl"], parent=ROOT_EMPTY, scale=sc)

    # anti-collision beacons
    top = fuselage_point(9.5, pi)
    ellipsoid_object("Beacon_Top", (top[0], 0.0, top[2] + 0.015), (0.16, 0.16, 0.085),
                     MATS["Beacon_Red"], parent=ROOT_EMPTY, segs=16, rings=8)
    bot = fuselage_point(1.5, 0.0)
    ellipsoid_object("Beacon_Bottom", (bot[0], 0.0, bot[2] - 0.015), (0.15, 0.15, 0.08),
                     MATS["Beacon_Red"], parent=ROOT_EMPTY, segs=16, rings=8)

    # pitot tubes (both sides near cockpit)
    for side in (1.0, -1.0):
        phi = radians(74.0) if side > 0 else 2.0 * pi - radians(74.0)
        p = fuselage_point(35.1, phi)
        cylinder_between(f"Pitot_{'L' if side > 0 else 'R'}", p, (p[0] + 0.48, p[1] + side * 0.05, p[2] + 0.015),
                         0.018, MATS["Chrome"], parent=ROOT_EMPTY, segments=10)

    # APU exhaust at tail cone tip
    lathe_object("APU_Exhaust", [(-0.10, 0.255), (0.09, 0.255), (0.09, 0.165), (-0.03, 0.165)],
                 MATS["Exhaust_Metal"], parent=ROOT_EMPTY, axis="X", segments=32,
                 center=(X_TAIL + 0.01, 0.0, Z_F + 1.50), closed_profile=True)
    lathe_object("APU_Hole", [(0.055, 0.18), (0.075, 0.18), (0.075, 0.02), (0.055, 0.02)],
                 MATS["Gear_Bay_Dark"], parent=ROOT_EMPTY, axis="X", segments=24,
                 center=(X_TAIL + 0.01, 0.0, Z_F + 1.50), closed_profile=True)


def build_aircraft():
    build_fuselage()
    build_cockpit_glazing()
    build_belly_fairing_and_dorsal()
    build_half_wing(+1.0, "Port")
    build_half_wing(-1.0, "Starboard")
    build_tail()
    build_engines()
    build_landing_gear()
    build_details()


# ----------------------------------------------------------------------------
# Stage: procedural apron texture, sky, lighting, camera, hero render
# ----------------------------------------------------------------------------
def generate_apron_texture(path):
    log("Painting procedural wet apron texture")
    S = 4096
    GX0, GX1, GY0, GY1 = -264.0, 312.0, -312.0, 312.0
    TU, TV = GX1 - GX0, GY1 - GY0
    rng = np.random.default_rng(74782)

    def up_noise(n, resample=Image.Resampling.BICUBIC):
        a = rng.normal(0.0, 1.0, (n, n)).astype(np.float32)
        a = (a - a.min()) / (a.max() - a.min() + 1e-6)
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), "L").resize((S, S), resample)
        return np.asarray(im, dtype=np.float32) / 255.0 - 0.5

    n_coarse = up_noise(18)
    n_med = up_noise(96)
    n_fine = up_noise(512, Image.Resampling.BILINEAR)
    n_grain = rng.normal(0.0, 1.0, (S, S)).astype(np.float32) * 0.018
    wet = up_noise(22)
    wet_mask = np.clip((wet + 0.05) * 3.0, 0.0, 1.0)
    base = 0.090 + 0.040 * n_coarse + 0.022 * n_med + 0.012 * n_fine + n_grain
    base *= (1.0 - 0.25 * wet_mask)
    rgb = np.stack([base * 0.93, base * 0.985, base * 1.07], axis=2)
    rgb = np.clip(rgb, 0.015, 0.5)
    arr = (rgb * 255.0).astype(np.uint8)
    img = Image.fromarray(arr, "RGB").convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")

    def X(x):
        return (x - GX0) / (GX1 - GX0) * S

    def Y(y):
        return (1.0 - (y - GY0) / (GY1 - GY0)) * S

    # concrete slab joints (6 m grid, darker every 24 m)
    for xm in range(-264, 313, 6):
        major = (xm % 24 == 0)
        draw.line([(X(xm), 0), (X(xm), S)], fill=(5, 8, 12, 46 if major else 18), width=3 if major else 2)
    for ym in range(-312, 313, 6):
        major = (ym % 24 == 0)
        draw.line([(0, Y(ym)), (S, Y(ym))], fill=(5, 8, 12, 46 if major else 18), width=3 if major else 2)
    # white apron edge line and yellow taxiway centerline
    def world_line(x0, y0, x1, y1, col, width_m=0.16, dash=None):
        if dash is None:
            draw.line([(X(x0), Y(y0)), (X(x1), Y(y1))], fill=col, width=max(1, int(width_m * S / (GX1 - GX0))))
            return
        dx, dy = x1 - x0, y1 - y0
        ln = sqrt(dx * dx + dy * dy)
        ux, uy = dx / ln, dy / ln
        pos = 0.0
        on, off = dash
        while pos < ln:
            e = min(ln, pos + on)
            draw.line([(X(x0 + ux * pos), Y(y0 + uy * pos)), (X(x0 + ux * e), Y(y0 + uy * e))],
                      fill=col, width=max(1, int(width_m * S / (GX1 - GX0))))
            pos += on + off

    # yellow taxiway centreline on the camera side
    world_line(GX0, -30.0, GX1, -30.0, (228, 176, 36, 175), 0.32)
    world_line(GX0, -31.0, GX1, -31.0, (228, 176, 36, 70), 0.08)
    # apron service markings
    world_line(GX0, 27.0, GX1, 27.0, (230, 235, 240, 105), 0.14)
    world_line(GX0, 34.0, GX1, 34.0, (228, 176, 36, 130), 0.16, dash=(4.5, 4.5))
    # lead-in stop bar in front of the nose and stand box corners
    world_line(44.6, -11.0, 44.6, 11.0, (230, 234, 238, 160), 0.20)
    world_line(44.6, -11.0, 47.0, -11.0, (230, 234, 238, 120), 0.14)
    world_line(44.6, 11.0, 47.0, 11.0, (230, 234, 238, 120), 0.14)
    # safety box lines around the aircraft stand (faint)
    for xx in (-22.0, 36.0):
        world_line(xx, -24.0, xx, 24.0, (230, 190, 60, 55), 0.10)
    world_line(-22.0, 24.0, 36.0, 24.0, (230, 190, 60, 55), 0.10)
    world_line(-22.0, -24.0, 36.0, -24.0, (230, 190, 60, 55), 0.10)

    # subtle painted tie-down ring marks around the stand
    for (mx, my) in [(39.0, -15.0), (39.0, 15.0), (-18.0, -15.0), (-18.0, 15.0)]:
        cx_, cy_ = X(mx), Y(my)
        rr = 0.45 * S / TU
        draw.ellipse([cx_ - rr, cy_ - rr, cx_ + rr, cy_ + rr], outline=(230, 190, 60, 95), width=4)
        draw.ellipse([cx_ - rr * 0.4, cy_ - rr * 0.4, cx_ + rr * 0.4, cy_ + rr * 0.4], fill=(20, 24, 30, 200))

    img.convert("RGB").save(path)
    rough = np.clip(0.56 - 0.36 * wet_mask + 0.07 * n_med + 0.03 * n_fine, 0.15, 0.68)
    rim = Image.fromarray((rough * 255.0 + 0.5).astype(np.uint8), "L").resize((1024, 1024), Image.Resampling.LANCZOS)
    rough_path = Path(str(path).replace("apron_livery", "apron_rough"))
    rim.save(rough_path)
    return rough_path


def aim_object(obj, target, roll=0.0):
    from mathutils import Vector
    loc = Vector(obj.location)
    direction = Vector(target) - loc
    quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_euler = quat.to_euler()
    if roll:
        obj.rotation_euler.rotate_axis("Z", roll)


def setup_world(scene, sun_dir):
    world = bpy.data.worlds.new("SunsetSky")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nodes, links = nt.nodes, nt.links
    for n in list(nodes):
        nodes.remove(n)
    out = nodes.new("ShaderNodeOutputWorld")
    bg = nodes.new("ShaderNodeBackground")
    links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Strength"].default_value = 0.80

    tc = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # h = z*0.5 + 0.5
    madd = nodes.new("ShaderNodeMath")
    madd.operation = "MULTIPLY_ADD"
    madd.inputs[1].default_value = 0.5
    madd.inputs[2].default_value = 0.5
    links.new(sep.outputs["Z"], madd.inputs[0])

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "EASE"
    cr = ramp.color_ramp
    # default two elements at 0 and 1
    stops = [
        (0.000, (0.001, 0.002, 0.008, 1.0)),
        (0.400, (0.004, 0.010, 0.028, 1.0)),
        (0.460, (0.009, 0.028, 0.072, 1.0)),
        (0.486, (0.045, 0.085, 0.150, 1.0)),
        (0.4955, (0.430, 0.090, 0.022, 1.0)),
        (0.5015, (0.920, 0.250, 0.045, 1.0)),
        (0.512, (0.700, 0.260, 0.100, 1.0)),
        (0.532, (0.170, 0.185, 0.260, 1.0)),
        (0.565, (0.045, 0.130, 0.300, 1.0)),
        (0.650, (0.018, 0.060, 0.185, 1.0)),
        (0.760, (0.006, 0.022, 0.075, 1.0)),
        (1.000, (0.0015, 0.005, 0.020, 1.0)),
    ]
    # configure first two, then add the rest
    cr.elements[0].position = stops[0][0]
    cr.elements[0].color = stops[0][1]
    cr.elements[1].position = stops[-1][0]
    cr.elements[1].color = stops[-1][1]
    for pos, col_ in stops[1:-1]:
        el = cr.elements.new(pos)
        el.color = col_
    links.new(madd.outputs[0], ramp.inputs["Fac"])

    # warm/procedural cloud streaks around the horizon
    noise = nodes.new("ShaderNodeTexNoise")
    links.new(tc.outputs["Generated"], noise.inputs["Vector"])
    noise.inputs["Scale"].default_value = 2.4
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.62
    noise.inputs["Distortion"].default_value = 0.55
    cramp = nodes.new("ShaderNodeValToRGB")
    cramp.color_ramp.interpolation = "LINEAR"
    cramp.color_ramp.elements[0].position = 0.52
    cramp.color_ramp.elements[0].color = (0, 0, 0, 1)
    cramp.color_ramp.elements[1].position = 0.74
    cramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    links.new(noise.outputs["Fac"], cramp.inputs["Fac"])

    # height band for clouds (mostly near horizon and mid sky)
    band = nodes.new("ShaderNodeValToRGB")
    band.color_ramp.interpolation = "LINEAR"
    be = band.color_ramp.elements
    be[0].position = 0.492
    be[0].color = (0, 0, 0, 1)
    be[1].position = 0.64
    be[1].color = (0, 0, 0, 1)
    e1 = be.new(0.512)
    e1.color = (1, 1, 1, 1)
    e2 = be.new(0.565)
    e2.color = (0.45, 0.45, 0.45, 1)
    links.new(madd.outputs[0], band.inputs["Fac"])

    cmask = nodes.new("ShaderNodeMath")
    cmask.operation = "MULTIPLY"
    links.new(cramp.outputs["Color"], cmask.inputs[0])
    links.new(band.outputs["Color"], cmask.inputs[1])

    # cloud tint ramp by height (warm near horizon, cool aloft)
    ccol = nodes.new("ShaderNodeValToRGB")
    ccol.color_ramp.interpolation = "EASE"
    ccol.color_ramp.elements[0].position = 0.50
    ccol.color_ramp.elements[0].color = (0.72, 0.19, 0.07, 1.0)
    ccol.color_ramp.elements[1].position = 0.70
    ccol.color_ramp.elements[1].color = (0.035, 0.060, 0.12, 1.0)
    links.new(madd.outputs[0], ccol.inputs["Fac"])

    cmix = nodes.new("ShaderNodeMixRGB")
    cmix.blend_type = "MIX"
    cmul = nodes.new("ShaderNodeMath")
    cmul.operation = "MULTIPLY"
    cmul.inputs[1].default_value = 0.36
    links.new(cmask.outputs[0], cmul.inputs[0])
    links.new(cmul.outputs[0], cmix.inputs["Fac"])
    links.new(ramp.outputs["Color"], cmix.inputs["Color1"])
    links.new(ccol.outputs["Color"], cmix.inputs["Color2"])

    # sun glow and core
    dotn = nodes.new("ShaderNodeVectorMath")
    dotn.operation = "DOT_PRODUCT"
    links.new(tc.outputs["Generated"], dotn.inputs[0])
    sd = tuple(sun_dir)
    sn = sqrt(sd[0] ** 2 + sd[1] ** 2 + sd[2] ** 2) or 1.0
    dotn.inputs[1].default_value = (sd[0] / sn, sd[1] / sn, sd[2] / sn)
    dmax = nodes.new("ShaderNodeMath")
    dmax.operation = "MAXIMUM"
    dmax.inputs[1].default_value = 0.0
    links.new(dotn.outputs["Value"], dmax.inputs[0])

    def powterm(exponent, scale):
        p = nodes.new("ShaderNodeMath")
        p.operation = "POWER"
        p.inputs[1].default_value = exponent
        links.new(dmax.outputs[0], p.inputs[0])
        m = nodes.new("ShaderNodeMath")
        m.operation = "MULTIPLY"
        m.inputs[1].default_value = scale
        links.new(p.outputs[0], m.inputs[0])
        return m

    g1 = powterm(48.0, 0.26)
    g2 = powterm(900.0, 3.0)
    gcol1 = nodes.new("ShaderNodeMixRGB")
    gcol1.blend_type = "MULTIPLY"
    gcol1.inputs["Fac"].default_value = 1.0
    gcol1.inputs["Color1"].default_value = (1.0, 0.36, 0.10, 1.0)
    links.new(g1.outputs[0], gcol1.inputs["Color2"])
    gcol2 = nodes.new("ShaderNodeMixRGB")
    gcol2.blend_type = "MULTIPLY"
    gcol2.inputs["Fac"].default_value = 1.0
    gcol2.inputs["Color1"].default_value = (1.0, 0.82, 0.55, 1.0)
    links.new(g2.outputs[0], gcol2.inputs["Color2"])

    add1 = nodes.new("ShaderNodeMixRGB")
    add1.blend_type = "ADD"
    add1.inputs["Fac"].default_value = 1.0
    links.new(cmix.outputs["Color"], add1.inputs["Color1"])
    links.new(gcol1.outputs["Color"], add1.inputs["Color2"])
    add2 = nodes.new("ShaderNodeMixRGB")
    add2.blend_type = "ADD"
    add2.inputs["Fac"].default_value = 1.0
    links.new(add1.outputs["Color"], add2.inputs["Color1"])
    links.new(gcol2.outputs["Color"], add2.inputs["Color2"])
    links.new(add2.outputs["Color"], bg.inputs["Color"])


def build_stage(scene):
    log("Building sunset apron stage")
    sun_dir = (-0.62, 0.65, 0.045)
    setup_world(scene, sun_dir)

    apron_path = ASSETS / "apron_livery.png"
    rough_path = generate_apron_texture(apron_path)
    apron_mat = make_material("Apron_Wet", metallic=0.0, roughness=0.45, coat=0.0, coat_rough=0.16,
                              texture=apron_path, specular=0.5)
    # roughness map: matte tarmac with glossy wet patches
    nt = apron_mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    rimg = bpy.data.images.load(str(rough_path), check_existing=False)
    rimg.colorspace_settings.name = "Non-Color"
    rimg.pack()
    rtex = nt.nodes.new("ShaderNodeTexImage")
    rtex.image = rimg
    rtex.interpolation = "Linear"
    rtex.location = (-420, -160)
    nt.links.new(rtex.outputs["Color"], bsdf.inputs["Roughness"])
    # procedural bump for fine tarmac grain
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 220.0
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.62
    nt.links.new(tc.outputs["Generated"], noise.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # One seamless apron plane extending to the horizon. UVs are 0..1 across the
    # painted tile [-264,312] x [-312,312] and continue linearly outside, so the
    # repeating tile keeps continuous slabs and wet-sheen right up to the horizon.
    GX0, GX1, GY0, GY1 = -264.0, 312.0, -312.0, 312.0
    OX0, OX1, OY0, OY1 = -3600.0, 3700.0, -3700.0, 3700.0
    z0 = -0.004
    TU = GX1 - GX0
    TV = GY1 - GY0

    def uvx(x):
        return (x - GX0) / TU

    def uvy(y):
        return (y - GY0) / TV

    verts = [(OX0, OY0, z0), (OX1, OY0, z0), (OX1, OY1, z0), (OX0, OY1, z0)]
    mesh = bpy.data.meshes.new("Apron")
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()
    uv = mesh.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", [uvx(OX0), uvy(OY0), uvx(OX1), uvy(OY0),
                               uvx(OX1), uvy(OY1), uvx(OX0), uvy(OY1)])
    finish_mesh_obj("Apron", mesh, apron_mat, parent=None, collection=COL_STAGE, smooth=False)
    for node in apron_mat.node_tree.nodes:
        if node.type == "TEX_IMAGE":
            node.extension = "REPEAT"

    # lights
    def add_light(name, kind, energy, color_hex, location, target, size=None, size_y=None, angle=None,
                  specular=1.0, diffuse=1.0):
        data = bpy.data.lights.new(name, kind)
        data.energy = energy
        c = hexcol(color_hex)
        data.color = (c[0], c[1], c[2])
        data.specular_factor = specular
        data.diffuse_factor = diffuse
        if size is not None and kind == "AREA":
            data.shape = "RECTANGLE" if size_y is not None else "SQUARE"
            data.size = size
            if size_y is not None:
                data.size_y = size_y
        if angle is not None and kind == "SUN":
            data.angle = angle
        obj = bpy.data.objects.new(name, data)
        COL_STAGE.objects.link(obj)
        obj.location = location
        aim_object(obj, target)
        return obj

    sn = sqrt(sum(v * v for v in sun_dir))
    sdir = tuple(v / sn for v in sun_dir)
    add_light("Sun", "SUN", 5.6, "#ffcf9d", (sdir[0] * 120.0, sdir[1] * 120.0, sdir[2] * 120.0),
              (0.0, 0.0, 5.0), angle=radians(2.4), specular=1.0)
    # key / fill from the camera side (modest specular so no giant boxes reflect in the apron)
    add_light("Key_FrontFill", "AREA", 85000.0, "#d7e5ff", (66.0, -74.0, 40.0), (-2.0, -2.0, 6.5),
              size=30.0, size_y=22.0, specular=0.12)
    add_light("Warm_Rim", "AREA", 60000.0, "#ff9f60", (-74.0, 44.0, 22.0), (-8.0, 0.0, 8.0),
              size=26.0, size_y=18.0, specular=0.30)
    add_light("Top_Fill", "AREA", 30000.0, "#bdd2ff", (4.0, -8.0, 58.0), (0.0, 0.0, 6.0),
              size=46.0, size_y=34.0, specular=0.08)
    add_light("Tail_Accent", "AREA", 12000.0, "#ffd2a8", (-52.0, -34.0, 18.0), (-30.0, 0.0, 11.0),
              size=18.0, size_y=12.0, specular=0.15)

    # hero camera
    cam_data = bpy.data.cameras.new("HeroCam")
    cam_data.lens = 47.5
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.5
    cam_data.clip_end = 5000.0
    cam = bpy.data.objects.new("HeroCam", cam_data)
    COL_STAGE.objects.link(cam)
    cam.location = (83.0, -62.0, 18.5)
    aim_object(cam, (-2.0, -2.5, 7.8))
    scene.camera = cam
    return cam


def configure_render(scene):
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1200
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.render.use_file_extension = True
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        pass
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    ee = scene.eevee
    ee.taa_render_samples = 96
    ee.taa_samples = 32
    for attr, val in [("use_raytracing", True), ("use_shadows", True), ("shadow_ray_count", 2),
                      ("shadow_step_count", 8), ("shadow_resolution_scale", 1.0),
                      ("use_fast_gi", True), ("fast_gi_distance", 6.0), ("fast_gi_quality", 0.5),
                      ("fast_gi_resolution", "2"), ("gi_diffuse_bounces", 2)]:
        try:
            setattr(ee, attr, val)
        except Exception:
            pass
    try:
        if ee.ray_tracing_options is not None:
            ee.ray_tracing_options.resolution_scale = "1"
            ee.ray_tracing_options.use_denoise = True
            ee.ray_tracing_options.screen_trace_quality = 0.5
            ee.ray_tracing_options.trace_max_roughness = 0.6
    except Exception:
        pass
    try:
        scene.render.image_settings.color_mode = "RGB"
    except Exception:
        pass
    scene["generated_by"] = "Procedural Boeing 747-8 Intercontinental - build.py"


def render_hero(scene):
    log("Rendering hero image (Eevee, 1920 x 1200)")
    scene.render.filepath = str(ROOT / "render.png")
    bpy.ops.render.render(write_still=True)
    log("render.png saved")


def render_extra_views(scene, hero_cam):
    """Development / verification renders. Enabled with B747_MULTI=1."""
    extra = ROOT / "verify"
    extra.mkdir(exist_ok=True)
    views = {
        "front": ((95.0, 0.0, 11.0), (8.0, 0.0, 7.0), 42.0),
        "side": ((2.0, -100.0, 15.0), (0.0, 0.0, 8.5), 48.0),
        "rear": ((-82.0, 62.0, 28.0), (-5.0, 4.0, 7.5), 46.0),
        "top": ((8.0, -10.0, 150.0), (-2.0, 0.0, 5.0), 46.0),
        "nose": ((62.0, -28.0, 12.0), (24.0, -2.0, 6.5), 46.0),
        "tail": ((-56.0, -36.0, 15.0), (-26.0, 0.0, 10.0), 46.0),
        "engine": ((20.0, -30.0, 9.0), (2.0, -11.0, 4.5), 52.0),
    }
    old_rx, old_ry = scene.render.resolution_x, scene.render.resolution_y
    scene.render.resolution_x = 1100
    scene.render.resolution_y = 700
    try:
        scene.eevee.taa_render_samples = 32
    except Exception:
        pass
    cam = hero_cam
    for name, (loc, tgt, lens) in views.items():
        cam.location = loc
        cam.data.lens = lens
        aim_object(cam, tgt)
        scene.render.filepath = str(extra / f"{name}.png")
        log(f"Rendering verification view: {name}")
        bpy.ops.render.render(write_still=True)
    scene.render.resolution_x, scene.render.resolution_y = old_rx, old_ry
    try:
        scene.eevee.taa_render_samples = 96
    except Exception:
        pass


def export_glb():
    log("Exporting scene.glb")
    # only aircraft objects; stage is not built yet, but filter anyway
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in COL_AIR.objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = ROOT_EMPTY
    out = ROOT / "scene.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_cameras=False,
        export_lights=False,
        export_extras=True,
        export_animations=False,
    )
    sz = out.stat().st_size / (1024.0 * 1024.0)
    log(f"scene.glb written ({sz:.1f} MB)")


# The three.js showcase is authored inline in index.html.  It is embedded here
# (zlib + base64) so a clean `blender -b -P build.py` restores every delivery
# file, including index.html, without depending on network access or leftovers.
SHOWCASE_HTML_Z = (
    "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"
    "0UW+mJ89+L+/pern"
)


def write_showcase():
    import base64
    import zlib
    out = ROOT / "index.html"
    out.write_bytes(zlib.decompress(base64.b64decode("".join(SHOWCASE_HTML_Z))))
    log(f"index.html written ({out.stat().st_size / 1024.0:.1f} KB)")


def cleanup_assets():
    if os.environ.get("B747_KEEP", "0") == "1":
        return
    try:
        shutil.rmtree(ASSETS)
    except Exception:
        pass


def main():
    scene = setup_scene()
    build_materials()
    build_aircraft()
    export_glb()
    write_showcase()
    hero_cam = build_stage(scene)
    configure_render(scene)
    render_hero(scene)
    if os.environ.get("B747_MULTI", "0") == "1":
        render_extra_views(scene, hero_cam)
    cleanup_assets()
    log("Done.")


if __name__ == "__main__":
    main()
