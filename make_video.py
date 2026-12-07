#!/usr/bin/env python3
"""Astral Age Sprint - procedural renderer for a 60 s vertical pilot.

An original 80s New Age space magic fantasy series pilot, rendered entirely
from scratch by this program (numpy + Pillow, no borrowed images, clips,
music or art): a hooded traveller crosses a neon cosmos, meets a star-fox,
casts a sigil storm, and returns under a newborn star.

8 shots x 7.5 s at 24 fps, 1080x1920. Frames are piped as raw video to
ffmpeg (H.264) with an original synthesized synth-pad soundtrack, then the
sheet keyframes.jpg is built with the kit's exact ffmpeg commands.

Usage:
  python3 make_video.py [--seconds S] [--fps F] [--scale S] [--out DIR]
  --smoke : quick 4 s / 12 fps / half-res test render
"""
import argparse
import math
import os
import random
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 1080, 1920
FPS = 24
DUR = 60.0
SHOT_DUR = DUR / 8.0

# ---------------------------------------------------------------- helpers

def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * t


def hex2rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def vgrad(w, h, stops):
    """Vertical gradient. stops: list of (pos 0..1, '#rrggbb'). Returns RGB array."""
    ys = np.linspace(0, 1, h, dtype=np.float64)
    cols = np.array([hex2rgb(c) for _, c in stops], dtype=np.float64)
    pos = np.array([p for p, _ in stops], dtype=np.float64)
    out = np.zeros((h, w, 3), dtype=np.float64)
    for ch in range(3):
        out[:, :, ch] = np.interp(ys, pos, cols[:, ch])[:, None]
    return out


def add_blob(arr, cx, cy, r, color, peak=1.0):
    """Add a soft radial glow blob to a float RGB array (in place)."""
    h, w, _ = arr.shape
    x0, x1 = max(0, int(cx - r)), min(w, int(cx + r))
    y0, y1 = max(0, int(cy - r)), min(h, int(cy + r))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d2 = ((xx - cx) / r) ** 2 + ((yy - cy) / r) ** 2
    fall = np.exp(-d2 * 2.2) * peak
    for ch in range(3):
        arr[y0:y1, x0:x1, ch] += fall * color[ch]


def arr_to_img(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


_GLOW_CACHE = {}


def glow_sprite(size, color):
    """Pre-rendered radial glow sprite (RGBA), cached."""
    key = (size, color)
    if key in _GLOW_CACHE:
        return _GLOW_CACHE[key]
    s = size
    yy, xx = np.mgrid[0:s, 0:s]
    d = np.sqrt(((xx - s / 2) / (s / 2)) ** 2 + ((yy - s / 2) / (s / 2)) ** 2)
    a = np.clip(1 - d, 0, 1) ** 2.2
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    img.putdata(list(zip(
        [color[0]] * (s * s), [color[1]] * (s * s), [color[2]] * (s * s),
        (a * 255).astype(np.uint8).ravel().tolist())))
    _GLOW_CACHE[key] = img
    return img


def paste_glow(frame, cx, cy, size, color, alpha=1.0):
    spr = glow_sprite(size, color)
    if alpha < 1.0:
        spr = spr.copy()
        a = spr.split()[3].point(lambda v: int(v * alpha))
        spr.putalpha(a)
    frame.alpha_composite(spr, (int(cx - size / 2), int(cy - size / 2)))


def make_stars(rng, n, w, h, ymin=0, ymax=1.0):
    stars = []
    for _ in range(n):
        stars.append({
            "x": rng.uniform(0, w), "y": rng.uniform(h * ymin, h * ymax),
            "r": rng.uniform(0.7, 2.6), "ph": rng.uniform(0, 6.28),
            "sp": rng.uniform(0.6, 2.2), "base": rng.uniform(0.35, 1.0),
        })
    return stars


def draw_stars(d, stars, t, color=(255, 255, 255)):
    """Twinkling stars on an existing ImageDraw d (frame space)."""
    for s in stars:
        a = s["base"] * (0.55 + 0.45 * math.sin(t * s["sp"] + s["ph"]))
        if a < 0.08:
            continue
        r = s["r"]
        x, y = s["x"], s["y"]
        d.ellipse([x - r, y - r, x + r, y + r],
                  fill=color + (int(255 * a),))
        if r > 1.8 and a > 0.7:  # cross sparkle on the bright ones
            d.line([x - r * 3, y, x + r * 3, y], fill=color + (int(160 * a),), width=1)
            d.line([x, y - r * 3, x, y + r * 3], fill=color + (int(160 * a),), width=1)


def vignette_mask(w, h, strength=0.32):
    yy, xx = np.mgrid[0:h, 0:w]
    dx = (xx - w / 2) / (w / 2)
    dy = (yy - h / 2) / (h / 2)
    d = np.sqrt(dx ** 2 + dy ** 2)
    v = 1.0 - strength * np.clip(d - 0.55, 0, 1) ** 1.6
    return v.astype(np.float32)


VIG = vignette_mask(W, H)


def finish(frame):
    """Apply vignette, return RGB image."""
    arr = np.asarray(frame.convert("RGB"), dtype=np.float32)
    arr *= VIG[:, :, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def ken_burns(base, t, dur, zoom0=1.0, zoom1=1.10, px=0.0, py=0.0):
    """Slow zoom/pan crop from a larger base canvas (1200x2133) to 1080x1920."""
    bw, bh = base.size
    f = clamp(t / dur)
    z = lerp(zoom0, zoom1, f)
    cw, ch = bw / z, bh / z
    cx = bw / 2 + px * f * bw * 0.06
    cy = bh / 2 + py * f * bh * 0.06
    # clamp the window inside the base so no black edge ever shows
    cx = clamp(cx, cw / 2, bw - cw / 2)
    cy = clamp(cy, ch / 2, bh - ch / 2)
    box = (int(cx - cw / 2), int(cy - ch / 2), int(cx + cw / 2), int(cy + ch / 2))
    return base.crop(box).resize((W, H), Image.LANCZOS)


# ------------------------------------------------------- shared characters

def draw_traveller(d, x, y, s, rim=(0, 229, 255), body=(8, 6, 18), staff=True,
                   flip=False, rim_w=3):
    """Hooded traveller silhouette, feet at (x, y), height ~ s px.
    Drawn as a dark cloak with a coloured rim light on one side."""
    f = -1 if flip else 1
    # rim pass: same cloak shifted toward the light
    pts_rim = [
        (x + f * rim_w + 0, y - s * 1.00),
        (x + f * rim_w + s * 0.16, y - s * 0.86),
        (x + f * rim_w + s * 0.15, y - s * 0.55),
        (x + f * rim_w + s * 0.185, y - s * 0.30),
        (x + f * rim_w + s * 0.22, y - s * 0.05),
        (x + f * rim_w + s * 0.24, y),
        (x + f * rim_w - s * 0.24, y),
        (x + f * rim_w - s * 0.20, y - s * 0.10),
        (x + f * rim_w - s * 0.185, y - s * 0.30),
        (x + f * rim_w - s * 0.15, y - s * 0.55),
        (x + f * rim_w - s * 0.15, y - s * 0.86),
    ]
    d.polygon(pts_rim, fill=rim + (255,))
    pts = [
        (x, y - s * 1.00),
        (x + s * 0.16, y - s * 0.86),
        (x + s * 0.15, y - s * 0.55),
        (x + s * 0.185, y - s * 0.30),
        (x + s * 0.22, y - s * 0.05),
        (x + s * 0.24, y),
        (x - s * 0.24, y),
        (x - s * 0.20, y - s * 0.10),
        (x - s * 0.185, y - s * 0.30),
        (x - s * 0.15, y - s * 0.55),
        (x - s * 0.15, y - s * 0.86),
    ]
    d.polygon(pts, fill=body + (255,))
    # hood: dark cowl with a hint of face shadow
    d.ellipse([x - s * 0.115, y - s * 1.02, x + s * 0.115, y - s * 0.80],
              fill=body + (255,))
    d.ellipse([x - s * 0.07, y - s * 0.985, x + s * 0.07, y - s * 0.86],
              fill=(2, 1, 8, 255))
    # two faint star-eyes inside the hood
    d.ellipse([x - s * 0.038, y - s * 0.945, x - s * 0.012, y - s * 0.925],
              fill=(150, 240, 255, 255))
    d.ellipse([x + s * 0.012, y - s * 0.945, x + s * 0.038, y - s * 0.925],
              fill=(150, 240, 255, 255))
    if staff:
        sx = x + f * s * 0.30
        d.line([sx, y - s * 0.02, sx, y - s * 1.12], fill=(20, 14, 34, 255), width=max(3, int(s * 0.02)))
        return (sx, y - s * 1.12)
    return None


def draw_sigil(d, cx, cy, r, angle, color=(0, 229, 255), color2=(255, 64, 200),
               alpha=255, spokes=12):
    """Rotating mandala sigil: concentric rings, spokes, rune ticks."""
    a = int(alpha)
    c1 = color + (a,)
    c2 = color2 + (a,)
    lw = max(2, int(r * 0.02))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=c1, width=lw)
    d.ellipse([cx - r * 0.78, cy - r * 0.78, cx + r * 0.78, cy + r * 0.78],
              outline=c2, width=max(1, lw - 1))
    d.ellipse([cx - r * 0.30, cy - r * 0.30, cx + r * 0.30, cy + r * 0.30],
              outline=c1, width=lw)
    for i in range(spokes):
        th = angle + i * (2 * math.pi / spokes)
        x1 = cx + math.cos(th) * r * 0.30
        y1 = cy + math.sin(th) * r * 0.30
        x2 = cx + math.cos(th) * r * 0.78
        y2 = cy + math.sin(th) * r * 0.78
        d.line([x1, y1, x2, y2], fill=c1, width=max(1, lw - 1))
        # rune tick at the outer ring
        tx = cx + math.cos(th) * r * 0.92
        ty = cy + math.sin(th) * r * 0.92
        d.ellipse([tx - r * 0.03, ty - r * 0.03, tx + r * 0.03, ty + r * 0.03],
                  fill=c2)
    # inner star
    for k in range(5):
        th = angle * 1.7 + k * (2 * math.pi / 5)
        x1 = cx + math.cos(th) * r * 0.30
        y1 = cy + math.sin(th) * r * 0.30
        th2 = th + 2 * (2 * math.pi / 5)
        x2 = cx + math.cos(th2) * r * 0.30
        y2 = cy + math.sin(th2) * r * 0.30
        d.line([x1, y1, x2, y2], fill=c2, width=max(1, lw - 1))


def draw_crystal(d, x, y, w, h, c1, c2, edge=(200, 240, 255)):
    """A faceted crystal shard, base at (x, y), height h."""
    pts = [(x, y - h), (x + w * 0.5, y - h * 0.28), (x + w * 0.32, y),
           (x - w * 0.32, y), (x - w * 0.5, y - h * 0.28)]
    d.polygon(pts, fill=c1 + (255,))
    d.polygon([(x, y - h), (x + w * 0.5, y - h * 0.28), (x + w * 0.32, y), (x, y)],
              fill=c2 + (255,))
    d.line([(x, y - h), (x + w * 0.5, y - h * 0.28), (x + w * 0.32, y)],
           fill=edge + (255,), width=3)
    d.line([(x, y - h), (x - w * 0.5, y - h * 0.28), (x - w * 0.32, y)],
           fill=edge + (200,), width=2)


# ------------------------------------------------------------------- shots
# Each shot: {"base": PIL 1200x2133, "stars": [...], "frame": fn(t)->Image}
BW, BH = 1200, 2133
# SHOT 5 - star bridge over a nebula sea
def _base5():
    return shot_base(
        [(0.0, "#02020f"), (0.5, "#1a0b4d"), (0.8, "#3d1157"), (1.0, "#0a061f")],
        [(250, 400, 420, "#7a5cff", 0.6), (900, 600, 460, "#ff4fc3", 0.55),
         (600, 1500, 700, "#00e5ff", 0.4), (150, 1700, 500, "#ff2e88", 0.4)],
        seed=55, nstars=300)


def _frame5(base, stars, t):
    frame = ken_burns(base, t, SHOT_DUR, 1.0, 1.06, -0.4, 0.0).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_stars(d, stars, t)
    # arc of light: the bridge, a glowing sine curve across the frame
    pts = []
    for x in range(0, W + 1, 12):
        y = H * 0.60 - math.sin(x / W * math.pi) * H * 0.20
        pts.append((x, y))
    paste_glow(frame, W * 0.5, H * 0.42, 700, (255, 79, 195), 0.30)
    paste_glow(frame, W * 0.5, H * 0.72, 800, (0, 229, 255), 0.30)
    d.line(pts, fill=(0, 229, 255, 220), width=9)
    d.line(pts, fill=(255, 255, 255, 180), width=3)
    for x in range(0, W + 1, 48):
        y = H * 0.60 - math.sin(x / W * math.pi) * H * 0.20
        paste_glow(frame, x, y, 90, (0, 229, 255), 0.6)
    # shooting stars (timed so one is visible at the shot's middle, t=3.75s)
    for k, (x0, y0, spd, delay) in enumerate([(0.15, 0.12, 1.0, 0.0),
                                              (0.55, 0.06, 0.8, 1.5),
                                              (0.75, 0.22, 1.2, 3.0)]):
        tt = (t - delay) % SHOT_DUR
        if 0 <= tt < 1.4:
            f = tt / 1.4
            x = W * x0 + f * 420 * spd
            y = H * y0 + f * 200 * spd
            a = int(255 * (1 - f))
            d.line([x, y, x - 90 * spd, y - 42 * spd],
                   fill=(255, 255, 255, a), width=3)
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 255, 255, a))
    # traveller crossing at the crown of the arc
    cx = W * 0.5 + math.sin(t * 0.5) * 14
    cy = H * 0.60 - math.sin(0.5 * math.pi) * H * 0.20
    paste_glow(frame, cx, cy - 130, 300, (255, 209, 102), 0.35)
    staff_top = draw_traveller(d, cx, cy + 10, 420, rim=(255, 209, 102),
                               staff=True)
    if staff_top:
        sx, sy = staff_top
        paste_glow(frame, sx, sy, 160, (255, 209, 102), 0.9)
        d.ellipse([sx - 11, sy - 11, sx + 11, sy + 11], fill=(255, 246, 220, 255))
    frame.alpha_composite(ov)
    return finish(frame)


# SHOT 6 - the star-fox under aurora
def _base6():
    def ground(d):
        d.rectangle([0, BH * 0.84, BW, BH], fill=(6, 10, 22, 255))
        for i in range(50):
            a = int(70 * (1 - i / 50))
            d.line([0, BH * 0.84 + i * 2, BW, BH * 0.84 + i * 2],
                   fill=(20, 255, 180, a), width=2)
    return shot_base(
        [(0.0, "#010a12"), (0.5, "#0b3a4a"), (0.75, "#0f5e52"), (1.0, "#04101f")],
        [(300, 350, 400, "#00ffc2", 0.5), (900, 500, 420, "#7a5cff", 0.5),
         (600, 1400, 600, "#0affc2", 0.3)],
        seed=66, ground=ground)


_FOX = [(0.30, 0.30), (0.34, 0.24), (0.38, 0.30), (0.42, 0.26), (0.46, 0.32),
        (0.50, 0.30), (0.56, 0.34), (0.62, 0.32), (0.68, 0.38), (0.72, 0.46),
        (0.66, 0.50), (0.58, 0.48), (0.50, 0.52), (0.44, 0.48), (0.38, 0.44),
        (0.34, 0.38)]


def _frame6(base, stars, t):
    frame = ken_burns(base, t, SHOT_DUR, 1.05, 1.0, 0.3, 0.0).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_stars(d, stars, t)
    # aurora bands: translucent wavy ribbons
    for band, col, ph in [(0.16, (0, 255, 194), 0.0), (0.24, (0, 180, 255), 1.3),
                          (0.32, (150, 255, 120), 2.6)]:
        pts_top, pts_bot = [], []
        for x in range(0, W + 1, 24):
            y = H * band + math.sin(x / W * 6.28 + ph + t * 0.4) * 26
            pts_top.append((x, y))
            pts_bot.append((x, y + 46))
        d.polygon(pts_top + pts_bot[::-1], fill=col + (46,))
    # constellation fox, glowing, slowly brightening
    glow = 0.65 + 0.35 * math.sin(t * 0.8)
    pts = [(x * W, y * H) for x, y in _FOX]
    paste_glow(frame, W * 0.51, H * 0.37, 700, (255, 209, 102), 0.35 * glow)
    d.line(pts, fill=(255, 230, 160, int(220 * glow)), width=3)
    for (x, y) in pts:
        r = 7
        paste_glow(frame, x, y, 46, (255, 220, 140), 0.8 * glow)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 246, 220, 255))
    # traveller reaching toward the fox, warm meeting glow between them
    paste_glow(frame, W * 0.5, H * 0.62, 260, (255, 209, 102), 0.5)
    draw_traveller(d, W * 0.44, H * 0.92, 480, rim=(255, 209, 102),
                   staff=False)
    frame.alpha_composite(ov)
    return finish(frame)


# SHOT 7 - sigil storm: the sky opens
def _base7():
    return shot_base(
        [(0.0, "#12021f"), (0.45, "#4d0a4d"), (0.75, "#8a1e5e"), (1.0, "#160a2e")],
        [(600, 500, 520, "#ff4fc3", 0.8), (250, 900, 400, "#ffd166", 0.5),
         (950, 1100, 460, "#7a5cff", 0.6), (600, 1700, 600, "#ff2e88", 0.45)],
        seed=77, nstars=220)


def _frame7(base, stars, t):
    frame = ken_burns(base, t, SHOT_DUR, 1.08, 1.0, 0.0, -0.3).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_stars(d, stars, t)
    cx, cy = W * 0.5, H * 0.36
    # huge mandala turning fast, storm energy spiralling
    pulse = 0.7 + 0.3 * math.sin(t * 2.4)
    paste_glow(frame, cx, cy, 1000, (255, 64, 200), 0.45 * pulse)
    paste_glow(frame, cx, cy, 600, (255, 209, 102), 0.35 * pulse)
    draw_sigil(d, cx, cy, 400, t * 0.5, alpha=int(255 * pulse))
    draw_sigil(d, cx, cy, 260, -t * 0.8, color=(255, 209, 102),
               color2=(255, 64, 200), alpha=int(230 * pulse), spokes=10)
    # spiral arms
    for k in range(3):
        pts = []
        for a in range(0, 300, 6):
            th = math.radians(a) + k * 2.09 + t * 0.6
            r = 60 + a * 1.1
            pts.append((cx + math.cos(th) * r, cy + math.sin(th) * r * 0.9))
        d.line(pts, fill=(255, 220, 150, 150), width=3)
    # lightning flicker
    if math.sin(t * 5.1) > 0.55:
        lx = W * (0.2 + 0.6 * ((t * 7) % 1.0))
        pts = [(lx, H * 0.05)]
        y = H * 0.05
        while y < H * 0.42:
            y += 46
            lx += random.Random(int(t * 10)).uniform(-40, 40)
            pts.append((lx, y))
        d.line(pts, fill=(255, 255, 255, 220), width=4)
    # traveller below, staff raised to the sky
    staff_top = draw_traveller(d, W * 0.5, H * 0.96, 560, rim=(255, 64, 200))
    if staff_top:
        sx, sy = staff_top
        paste_glow(frame, sx, sy, 300, (255, 64, 200), 0.8)
        d.ellipse([sx - 16, sy - 16, sx + 16, sy + 16], fill=(255, 220, 240, 255))
    frame.alpha_composite(ov)
    return finish(frame)


# SHOT 8 - bookend dawn: the traveller returns under a newborn star
def _base8():
    def ground(d):
        # chrome cliff: dark slab with a bright rim
        d.polygon([(0, BH), (0, BH * 0.88), (BW * 0.42, BH * 0.80),
                   (BW * 0.62, BH * 0.80), (BW, BH * 0.92), (BW, BH)],
                  fill=(14, 10, 30, 255))
        d.line([(0, BH * 0.88), (BW * 0.42, BH * 0.80), (BW * 0.62, BH * 0.80),
                (BW, BH * 0.92)], fill=(255, 209, 102, 220), width=4)
        for i in range(46):
            a = int(80 * (1 - i / 46))
            d.line([0, BH * 0.80 + i * 2, BW, BH * 0.80 + i * 2],
                   fill=(255, 170, 60, a), width=2)
    return shot_base(
        [(0.0, "#0a1030"), (0.42, "#5e2a6e"), (0.68, "#c65a7a"), (0.82, "#ff9a5c"),
         (1.0, "#2a1030")],
        [(600, 480, 520, "#ffd166", 0.9), (220, 300, 360, "#ff7ad9", 0.5),
         (950, 700, 420, "#7a5cff", 0.45)],
        seed=88, ground=ground)


def _frame8(base, stars, t):
    frame = ken_burns(base, t, SHOT_DUR, 1.0, 1.07, 0.0, 0.3).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_stars(d, stars, t)
    # the newborn star, rising and brightening
    sx, sy = W * 0.5, H * 0.30 - t * 6
    rise = 0.8 + 0.2 * min(1.0, t / 4.0)
    paste_glow(frame, sx, sy, 800, (255, 209, 102), 0.75 * rise)
    paste_glow(frame, sx, sy, 320, (255, 255, 240), 0.9)
    d.ellipse([sx - 62, sy - 62, sx + 62, sy + 62], fill=(255, 252, 230, 255))
    for k in range(8):  # rays
        th = k * math.pi / 4 + t * 0.05
        x2 = sx + math.cos(th) * 190
        y2 = sy + math.sin(th) * 190
        d.line([sx, sy, x2, y2], fill=(255, 240, 180, 200), width=5)
    # faint fox constellation, a callback in the dawn sky
    pts = [(x * W * 0.62 + W * 0.30, y * H * 0.55 + H * 0.06) for x, y in _FOX]
    d.line(pts, fill=(255, 230, 160, 110), width=2)
    for (x, y) in pts[::3]:
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 246, 220, 180))
    # traveller returns: same pose as shot 1, now facing the light
    staff_top = draw_traveller(d, W * 0.5, H * 0.86, 720, rim=(255, 209, 102))
    if staff_top:
        tx, ty = staff_top
        paste_glow(frame, tx, ty, 260, (255, 209, 102), 0.85)
        d.ellipse([tx - 14, ty - 14, tx + 14, ty + 14], fill=(255, 246, 220, 255))
        draw_sigil(d, tx, ty, 54, t * 0.5, color=(255, 209, 102),
                   color2=(255, 255, 255), alpha=230)
    frame.alpha_composite(ov)
    return finish(frame)


SHOTS = []


def shot_base(sky_stops, blobs, seed=0, nstars=260, ground=None):
    rng = random.Random(seed)
    arr = vgrad(BW, BH, sky_stops)
    for (cx, cy, r, col, peak) in blobs:
        add_blob(arr, cx, cy, r, hex2rgb(col), peak)
    img = arr_to_img(arr)
    if ground is not None:
        d = ImageDraw.Draw(img, "RGBA")
        ground(d)
    # bake the starfield into the base so it moves with the Ken Burns crop;
    # the frame functions add a small set of twinkling stars in frame space.
    d = ImageDraw.Draw(img, "RGBA")
    baked = make_stars(rng, nstars, BW, BH)
    for s in baked:
        r = s["r"]
        a = int(255 * s["base"])
        d.ellipse([s["x"] - r, s["y"] - r, s["x"] + r, s["y"] + r],
                  fill=(255, 255, 255, a))
    twinkles = make_stars(rng, 42, W, H)
    return img, twinkles


def _ground_plain(color):
    def g(d):
        d.rectangle([0, BH * 0.82, BW, BH], fill=hex2rgb(color) + (255,))
    return g


# SHOT 1 - opening grab: traveller before a huge violet nebula, staff sigil lit
def _base1():
    def ground(d):
        d.rectangle([0, BH * 0.80, BW, BH], fill=(10, 6, 26, 255))
        # reflective horizon band
        for i in range(60):
            a = int(90 * (1 - i / 60))
            d.line([0, BH * 0.80 + i * 2, BW, BH * 0.80 + i * 2],
                   fill=(255, 80, 200, a), width=2)
    return shot_base(
        [(0.0, "#070313"), (0.45, "#2a0a4d"), (0.72, "#7a1e6e"), (1.0, "#160a2e")],
        [(600, 620, 520, "#ff4fc3", 0.85), (240, 300, 380, "#00e5ff", 0.55),
         (980, 900, 420, "#7a5cff", 0.6), (600, 1750, 700, "#ff2e88", 0.5)],
        seed=11, ground=ground)


def _frame1(base, stars, t):
    frame = ken_burns(base, t, SHOT_DUR, 1.0, 1.07, 0.0, -0.4).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_stars(d, stars, t)
    # giant faint sigil in the sky
    pulse = 0.55 + 0.25 * math.sin(t * 0.9)
    paste_glow(frame, W * 0.5, H * 0.30, 700, (255, 79, 195), 0.35 * pulse)
    draw_sigil(d, W * 0.5, H * 0.30, 350, t * 0.12, alpha=int(150 * pulse))
    # traveller, large, centre, back to camera
    staff_top = draw_traveller(d, W * 0.5, H * 0.94, 760, rim=(0, 229, 255))
    # faint reflection on the dark plain
    d.polygon([(W * 0.5 - 130, H * 0.94), (W * 0.5 + 130, H * 0.94),
               (W * 0.5 + 70, H * 1.0), (W * 0.5 - 70, H * 1.0)],
              fill=(255, 80, 200, 40))
    if staff_top:
        sx, sy = staff_top
        paste_glow(frame, sx, sy, 260, (0, 229, 255), 0.85)
        paste_glow(frame, sx, sy, 90, (255, 255, 255), 0.9)
        d.ellipse([sx - 14, sy - 14, sx + 14, sy + 14], fill=(220, 255, 255, 255))
        draw_sigil(d, sx, sy, 52, -t * 0.5, alpha=220)
    frame.alpha_composite(ov)
    return finish(frame)


# SHOT 2 - crystal causeway under twin moons
def _base2():
    def ground(d):
        # causeway slabs receding to the horizon
        for i, (y0, wdt) in enumerate([(0.80, 0.62), (0.72, 0.40), (0.65, 0.26),
                                       (0.59, 0.16), (0.54, 0.10)]):
            y = BH * y0
            d.polygon([(BW / 2 - BW * wdt / 2, y), (BW / 2 + BW * wdt / 2, y),
                       (BW / 2 + BW * wdt / 2 - 40, y + 90),
                       (BW / 2 - BW * wdt / 2 + 40, y + 90)],
                      fill=(26 + i * 6, 20 + i * 8, 64 + i * 10, 255),
                      outline=(0, 229, 255, 120))
        d.rectangle([0, BH * 0.92, BW, BH], fill=(8, 6, 24, 255))
    return shot_base(
        [(0.0, "#020617"), (0.5, "#0b2a4a"), (0.78, "#155e6b"), (1.0, "#04101f")],
        [(300, 500, 420, "#00e5ff", 0.5), (900, 700, 380, "#ffd166", 0.45),
         (600, 1600, 600, "#0affc2", 0.35)],
        seed=22, ground=ground)


def _frame2(base, stars, t):
    frame = ken_burns(base, t, SHOT_DUR, 1.06, 1.0, 0.0, 0.5).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_stars(d, stars, t)
    # twin moons
    paste_glow(frame, W * 0.30, H * 0.16, 300, (255, 240, 200), 0.8)
    d.ellipse([W * 0.30 - 70, H * 0.16 - 70, W * 0.30 + 70, H * 0.16 + 70],
              fill=(255, 246, 220, 255))
    paste_glow(frame, W * 0.68, H * 0.11, 190, (0, 229, 255), 0.7)
    d.ellipse([W * 0.68 - 42, H * 0.11 - 42, W * 0.68 + 42, H * 0.11 + 42],
              fill=(190, 245, 255, 255))
    # crystal shards flanking the causeway
    draw_crystal(d, W * 0.10, H * 0.86, 130, 420, (30, 90, 120), (10, 220, 200))
    draw_crystal(d, W * 0.90, H * 0.88, 110, 340, (40, 60, 130), (120, 80, 255))
    draw_crystal(d, W * 0.82, H * 0.80, 70, 200, (30, 90, 120), (10, 220, 200))
    # traveller walking mid-causeway, small, rimmed in gold
    walk = math.sin(t * 2.2) * 10
    staff_top = draw_traveller(d, W * 0.5 + walk, H * 0.62, 340,
                               rim=(255, 209, 102), staff=True)
    if staff_top:
        sx, sy = staff_top
        paste_glow(frame, sx, sy, 120, (255, 209, 102), 0.85)
        d.ellipse([sx - 9, sy - 9, sx + 9, sy + 9], fill=(255, 246, 220, 255))
    paste_glow(frame, W * 0.5, H * 0.62, 240, (255, 209, 102), 0.30)
    frame.alpha_composite(ov)
    return finish(frame)


# SHOT 3 - close-up: sigil ignition
def _base3():
    return shot_base(
        [(0.0, "#0d0218"), (0.5, "#3d0a5e"), (0.8, "#12042a"), (1.0, "#05010d")],
        [(600, 700, 500, "#ff4fc3", 0.8), (250, 350, 300, "#00e5ff", 0.5),
         (950, 1400, 420, "#7a5cff", 0.55)],
        seed=33, nstars=200)


def _frame3(base, stars, t):
    frame = ken_burns(base, t, SHOT_DUR, 1.12, 1.0, 0.0, 0.0).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_stars(d, stars, t)
    cx, cy = W * 0.5, H * 0.42
    # the sigil ignites: grows and brightens over the shot
    grow = 0.75 + 0.25 * min(1.0, t / 3.0)
    pulse = 0.75 + 0.25 * math.sin(t * 2.0)
    paste_glow(frame, cx, cy, 900, (0, 229, 255), 0.5 * pulse)
    paste_glow(frame, cx, cy, 500, (255, 64, 200), 0.45 * pulse)
    draw_sigil(d, cx, cy, 380 * grow, t * 0.35, alpha=int(255 * pulse))
    draw_sigil(d, cx, cy, 230 * grow, -t * 0.55, color=(255, 209, 102),
               color2=(0, 229, 255), alpha=int(220 * pulse), spokes=8)
    # rising sparks, bigger and brighter
    rng = random.Random(99)
    for i in range(60):
        sx = rng.uniform(0, W)
        sy = H * 0.95 - ((t * 90 + i * 137) % (H * 0.9))
        a = int(230 * (0.4 + 0.6 * math.sin(t * 3 + i)))
        r = rng.uniform(2.0, 4.5)
        d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(140, 240, 255, a))
    # traveller's shoulders and staff entering from below
    d.polygon([(W * 0.5 - 260, H * 1.0), (W * 0.5 + 260, H * 1.0),
               (W * 0.5 + 150, H * 0.86), (W * 0.5 - 150, H * 0.86)],
              fill=(8, 6, 18, 255))
    d.line([W * 0.5, H * 1.0, W * 0.5, H * 0.72], fill=(20, 14, 34, 255), width=14)
    paste_glow(frame, W * 0.5, H * 0.72, 320, (0, 229, 255), 0.9)
    d.ellipse([W * 0.5 - 22, H * 0.72 - 22, W * 0.5 + 22, H * 0.72 + 22],
              fill=(220, 255, 255, 255))
    frame.alpha_composite(ov)
    return finish(frame)


# SHOT 4 - crystal cavern, chrome geometry
def _base4():
    def ground(d):
        d.rectangle([0, BH * 0.86, BW, BH], fill=(12, 6, 28, 255))
        # light shafts
        for x0, wd in [(180, 60), (520, 90), (880, 50)]:
            d.polygon([(x0, 0), (x0 + wd, 0), (x0 + wd + 160, BH * 0.86),
                       (x0 + 160, BH * 0.86)], fill=(120, 80, 255, 28))
    return shot_base(
        [(0.0, "#0a0318"), (0.55, "#2c0a4d"), (0.85, "#12042a"), (1.0, "#05010d")],
        [(300, 500, 400, "#b967ff", 0.6), (900, 900, 420, "#00e5ff", 0.45),
         (600, 1500, 500, "#ff4fc3", 0.35)],
        seed=44, nstars=120, ground=ground)


def _frame4(base, stars, t):
    frame = ken_burns(base, t, SHOT_DUR, 1.0, 1.08, 0.5, 0.0).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_stars(d, stars, t)
    # glowing crystal cluster, left
    paste_glow(frame, W * 0.24, H * 0.72, 520, (185, 103, 255), 0.55)
    draw_crystal(d, W * 0.16, H * 0.88, 150, 520, (90, 40, 160), (185, 103, 255))
    draw_crystal(d, W * 0.30, H * 0.88, 120, 380, (60, 30, 120), (140, 60, 220))
    draw_crystal(d, W * 0.07, H * 0.88, 90, 260, (90, 40, 160), (185, 103, 255))
    # floating chrome tetrahedron, right, slowly turning (scale wobble)
    cx, cy = W * 0.76, H * 0.34
    wob = 1.0 + 0.08 * math.sin(t * 1.4)
    paste_glow(frame, cx, cy, 420, (0, 229, 255), 0.5)
    pts = [(cx, cy - 190 * wob), (cx + 170, cy + 110), (cx - 170, cy + 110)]
    d.polygon([(cx, cy - 190 * wob), (cx, cy + 40), (cx + 170, cy + 110)],
              fill=(200, 220, 245, 170))
    d.polygon([(cx, cy - 190 * wob), (cx, cy + 40), (cx - 170, cy + 110)],
              fill=(100, 120, 165, 170))
    d.polygon([(cx, cy + 40), (cx + 170, cy + 110), (cx - 170, cy + 110)],
              fill=(150, 170, 210, 170))
    d.polygon(pts, outline=(235, 250, 255, 255), width=5)
    d.line([(cx, cy - 190 * wob), (cx, cy + 40)], fill=(255, 255, 255, 220), width=3)
    # traveller small, looking up at the geometry
    staff_top = draw_traveller(d, W * 0.52, H * 0.90, 300, rim=(185, 103, 255),
                               staff=True)
    if staff_top:
        sx, sy = staff_top
        paste_glow(frame, sx, sy, 120, (185, 103, 255), 0.85)
        d.ellipse([sx - 9, sy - 9, sx + 9, sy + 9], fill=(230, 210, 255, 255))
    frame.alpha_composite(ov)
    return finish(frame)


SHOTS = [
    ("shot1_opening", _base1, _frame1),
    ("shot2_causeway", _base2, _frame2),
    ("shot3_sigil", _base3, _frame3),
    ("shot4_cavern", _base4, _frame4),
    ("shot5_bridge", _base5, _frame5),
    ("shot6_starfox", _base6, _frame6),
    ("shot7_storm", _base7, _frame7),
    ("shot8_dawn", _base8, _frame8),
]


# ------------------------------------------------------------------ pipeline

def render_frames(out_dir, seconds=DUR, fps=FPS, scale=1.0, shots=None):
    """Render frames and pipe them to ffmpeg. Returns (video_path, n_frames)."""
    shots = shots if shots is not None else SHOTS
    w, h = int(W * scale), int(H * scale)
    n_frames = int(seconds * fps)
    shot_len = seconds / len(shots)
    video_path = os.path.join(out_dir, "video.mp4")
    audio_path = os.path.join(out_dir, "audio.wav")
    have_audio = os.path.exists(audio_path)

    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "pipe:0"]
    if have_audio:
        cmd += ["-i", audio_path, "-c:a", "aac", "-b:a", "160k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", video_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    prepared = []
    for name, mk_base, mk_frame in shots:
        base, stars = mk_base()
        prepared.append((name, base, stars, mk_frame))

    for fi in range(n_frames):
        t_global = fi / fps
        si = min(int(t_global / shot_len), len(prepared) - 1)
        name, base, stars, mk_frame = prepared[si]
        t_shot = t_global - si * shot_len
        frame = mk_frame(base, stars, t_shot)
        if scale != 1.0:
            frame = frame.resize((w, h), Image.LANCZOS)
        try:
            proc.stdin.write(frame.convert("RGB").tobytes())
        except BrokenPipeError:
            break
        if fi % 120 == 0:
            print(f"frame {fi}/{n_frames} ({name} t={t_shot:.2f}s)", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg exited {proc.returncode}")
    return video_path, n_frames


def synth_audio(out_path, seconds=DUR, sr=48000):
    """Original synth-pad soundtrack, synthesized from scratch with numpy:
    slow Cmaj7-Am7-Fmaj7-G6 pads, a pentatonic bell arpeggio, soft wind.
    Writes a 16-bit stereo WAV. No borrowed music."""
    import wave
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float64) / sr
    mix = np.zeros(n, dtype=np.float64)

    chords = [
        [130.81, 164.81, 196.00, 246.94],  # Cmaj7
        [110.00, 130.81, 164.81, 196.00],  # Am7
        [87.31, 110.00, 130.81, 164.81],   # Fmaj7
        [98.00, 123.47, 146.83, 164.81],   # G6
    ]
    seg = seconds / len(chords)
    for ci, freqs in enumerate(chords):
        start = int(ci * seg * sr)
        end = int(min((ci + 1) * seg, seconds) * sr)
        tt = t[start:end] - ci * seg
        env = np.ones(end - start)
        fade = int(2.0 * sr)
        env[:fade] = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
        env[-fade:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(fade) / fade)
        # gentle swell inside the chord
        env *= 0.85 + 0.15 * np.sin(2 * np.pi * tt / seg)
        for f in freqs:
            for det in (0.9985, 1.0015):
                mix[start:end] += 0.055 * np.sin(2 * np.pi * f * det * tt) * env
            mix[start:end] += 0.016 * np.sin(2 * np.pi * f * 2 * tt) * env

    # pentatonic bell arpeggio
    penta = [523.25, 587.33, 659.25, 783.99, 880.00, 1046.50, 1318.51, 1567.98]
    rng = random.Random(7)
    note = 3
    step = 0.8
    k = 0
    while k * step < seconds:
        note = max(0, min(len(penta) - 1, note + rng.choice([-2, -1, -1, 1, 1, 2])))
        f = penta[note]
        s0 = int(k * step * sr)
        ln = min(int(1.6 * sr), n - s0)
        tt = np.arange(ln, dtype=np.float64) / sr
        decay = np.exp(-tt / 1.1)
        mix[s0:s0 + ln] += 0.11 * (np.sin(2 * np.pi * f * tt)
                                   + 0.25 * np.sin(2 * np.pi * f * 3 * tt)) * decay
        k += 1

    # soft wind: a bed of low-frequency sines with random phases (1/f falloff)
    rng2 = np.random.RandomState(42)
    wind = np.zeros(n)
    for f in np.linspace(40, 420, 40):
        ph = rng2.uniform(0, 6.28)
        wind += (420.0 / f) * np.sin(2 * np.pi * f * t + ph)
    wind /= 40.0
    swell = 0.5 + 0.5 * np.sin(2 * np.pi * t / 23.0)
    mix += wind * 0.05 * swell

    # master fades + normalize
    fade_in = int(2.0 * sr)
    fade_out = int(3.0 * sr)
    mix[:fade_in] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(fade_in) / fade_in)
    mix[-fade_out:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(fade_out) / fade_out)
    peak = np.max(np.abs(mix))
    mix *= 0.72 / max(peak, 1e-9)
    pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
    stereo = np.stack([pcm, pcm], axis=1)
    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return out_path


def make_keyframes(work_dir):
    """Build keyframes.jpg with the kit's exact commands."""
    import shutil
    src = os.path.join(work_dir, "video.mp4")
    d = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", src], capture_output=True, text=True)
    dur = d.stdout.strip()
    for i in range(8):
        t = subprocess.run(
            ["awk", "-v", f"i={i}", "-v", f"d={dur}",
             "BEGIN { printf \"%.3f\", (i + 0.5) * d / 8 }"],
            capture_output=True, text=True).stdout.strip()
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", t, "-i", src,
             "-frames:v", "1", "-vf",
             "scale=248:441:force_original_aspect_ratio=decrease,"
             "pad=248:441:(ow-iw)/2:(oh-ih)/2:black",
             os.path.join(work_dir, f"still-{i}.png")], check=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i",
         os.path.join(work_dir, "still-%d.png"),
         "-vf", "tile=4x2:padding=4:color=black", "-frames:v", "1",
         "-q:v", "3", os.path.join(work_dir, "keyframes.jpg")], check=True)
    for i in range(8):
        os.remove(os.path.join(work_dir, f"still-{i}.png"))
    return os.path.join(work_dir, "keyframes.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--seconds", type=float, default=DUR)
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.seconds, args.fps, args.scale = 4.0, 12, 0.5
    os.makedirs(args.out, exist_ok=True)
    synth_audio(os.path.join(args.out, "audio.wav"), args.seconds)
    video_path, n = render_frames(args.out, args.seconds, args.fps, args.scale)
    print(f"rendered {n} frames -> {video_path}")
    kf = make_keyframes(args.out)
    size = os.path.getsize(kf)
    img = Image.open(kf)
    print(f"keyframes: {img.size} {size} bytes")
    print("DONE")


if __name__ == "__main__":
    main()
