"""Generate the fluid-simulation profile graphics: python assets/generate.py [name ...] [--preview]

Writes the hero and the four project panels (each with a phone layout) as looping
animated AVIF, plus a still frame of each for prefers-reduced-motion.
The contribution graphic is built separately by activity.py in CI.
"""
import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from fluid import (BAR_LABEL, BAR_RULE, BAR_VALUE, DISPLAY, MONO, Scene, compose, disc, hex_rgb, polygon_mask,
                   save_animation, simulate, soft_disc, text_mask)

HERE = Path(__file__).resolve().parent
OUT = HERE

INK = (234, 238, 244, 255)          # obstacles are drawn in near-white
INK_DIM = (150, 160, 178, 255)
COLORS = dict(ankilatro='#fe5f55', cloze='#3fc8ff', howse='#d9a441', scanair='#a6f05a')
DRONE_SPEED = 0.05       # lattice cells per step; the rotor wash is ~3x faster
PROJECTS = [('Ankilatro', 'ankilatro'), ('Cloze Rephraser', 'cloze'), ('HowseHowld', 'howse'), ('ScanAir', 'scanair')]

# Hero data bar. Edit these to taste, then regenerate.
TAGLINE = 'Computer Science co-op, University of Guelph'
FIELDS = [('building', 'ScanAir'), ('co-op', 'U of G IT help desk'), ('from', 'North Bay, Ontario')]
CONTACT = ['bbarke04@uoguelph.ca', 'linkedin.com/in/brandon-barker-108b61302']


# ================================================================ helpers
def rgba(hexcol, a=255):
    return tuple(int(c * 255 + 0.5) for c in hex_rgb(hexcol)) + (a,)


def rake(W, H, n, colors, x0=0, x1=6, thick=5, y_lo=0.0, y_hi=1.0, pattern=None):
    """Smoke-tunnel rake: n nozzles on the inlet, cycling through dye channels."""
    out = []
    for j in range(n):
        y = (y_lo + (j + 0.5) / n * (y_hi - y_lo)) * H
        m = np.zeros((H, W), np.float32)
        m[int(y - thick / 2):int(y + thick / 2 + 1), x0:x1] = 1
        ch = pattern[j % len(pattern)] if pattern else j % colors
        out.append((m, ch, 1.0))
    return out


def reynolds(u, length_px, scale, nu):
    return u * (length_px / scale) / nu


def caption(img, text, xy, size=13):
    d = ImageDraw.Draw(img)
    d.text(xy, text, font=MONO(size, 500), fill=(200, 208, 222, 150))


def field_columns(d, fields, x_right, y, col_w, label_size=13, value_size=18, align_right=True, colors=None):
    """Label/value pairs laid out in columns ending at x_right."""
    n = len(fields)
    for k, (label, value) in enumerate(fields):
        x = x_right - (n - k) * col_w if align_right else x_right + k * col_w
        d.line([(x, y - 4), (x, y + label_size + value_size + 16)], fill=BAR_RULE, width=1)
        d.text((x + 12, y), label.upper(), font=MONO(label_size, 500), fill=BAR_LABEL)
        col = colors.get(label) if colors else None
        if col:
            d.ellipse([x + 12, y + label_size + 15, x + 20, y + label_size + 23], fill=rgba(col)[:3])
            d.text((x + 26, y + label_size + 9), value, font=DISPLAY(value_size, 500), fill=BAR_VALUE)
        else:
            d.text((x + 12, y + label_size + 9), value, font=DISPLAY(value_size, 500), fill=BAR_VALUE)


def legend(d, x, y, size=15, gap=22, wrap=None):
    """Dye legend: one swatch per project."""
    cx, cy = x, y
    for name, key in PROJECTS:
        w = d.textlength(name, font=MONO(size, 500)) + 18
        if wrap and cx + w > wrap:
            cx, cy = x, cy + size + 12
        d.rounded_rectangle([cx, cy + 3, cx + 10, cy + size - 1], 2, fill=rgba(COLORS[key])[:3])
        d.text((cx + 17, cy), name, font=MONO(size, 500), fill=(200, 206, 216))
        cx += w + gap


# ================================================================ hero
HERO_STYLES = {
    # white smoke-wire streaklines, the name as a dark model with a lit edge
    'smoke': dict(smoke='#dfe6f0', gain=1.25, n=(30, 22), thick=3, fill=(9, 11, 16, 255), edge=INK),
    # one cold accent color, the name in white
    'ice': dict(smoke='#7fcfff', gain=1.4, n=(26, 18), thick=4, fill=INK, edge=None),
}
HERO_STYLE = 'smoke'


def hero(mobile=False, style=None):
    st = HERO_STYLES[style or HERO_STYLE]
    if mobile:
        W, H, BH, S = 640, 380, 170, 2
        f = DISPLAY(118, 700)
        lines = [('Brandon', (W * 0.58, H * 0.33)), ('Barker', (W * 0.58, H * 0.68))]
        n = st['n'][1]
    else:
        W, H, BH, S = 1280, 400, 140, 3
        f = DISPLAY(132, 700)
        lines = [('Brandon Barker', (W * 0.585, H * 0.5))]
        n = st['n'][0]
    solid = np.zeros((H, W), bool)
    overlay = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for text, c in lines:
        solid |= text_mask(W, H, text, f, c, stroke=2 if st['edge'] else 0) > 0.5
        od.text(c, text, font=f, fill=st['fill'], anchor='mm',
                stroke_width=2 if st['edge'] else 0, stroke_fill=st['edge'])
    letter_h = f.getbbox('B')[3] - f.getbbox('B')[1]
    u, nu = 0.09, 0.0035
    re = reynolds(u, letter_h, S, nu)
    caption(overlay, f'D2Q9 lattice Boltzmann  ·  Re {re:,.0f}', (16 if mobile else 20, 14), 12 if mobile else 13)
    sc = Scene(W, H, S, solid, rake(W, H, n, 1, thick=st['thick']), [st['smoke']], u_in=u, nu=nu,
               steps_per_frame=20 if not mobile else 14, warm_flow=3000, warm_dye=5000 if not mobile else 4000,
               gain=st['gain'], seed=4 + mobile)

    bar = Image.new('RGB', (W, BH), (0, 0, 0))
    d = ImageDraw.Draw(bar)
    if mobile:
        d.text((20, 20), TAGLINE, font=DISPLAY(22, 500), fill=BAR_VALUE)
        for k, line in enumerate(CONTACT):
            d.text((20, 56 + k * 20), line, font=MONO(13, 500), fill=BAR_LABEL)
        field_columns(d, FIELDS, 20, 110, 200, 11, 16, align_right=False)
    else:
        d.text((24, 30), TAGLINE, font=DISPLAY(27, 500), fill=BAR_VALUE)
        d.text((24, 84), '   ·   '.join(CONTACT), font=MONO(15, 500), fill=BAR_LABEL)
        field_columns(d, FIELDS, W - 24, 40, 186, 12, 18)
    alt = ('Brandon Barker, written in large letters inside a wind tunnel simulation. Fine streams of white smoke flow '
           'in from the left and roll up into vortices behind the letters.')
    return sc, overlay, bar, alt


# ================================================================ panels
# Balatro's card art is read from your own copy of the game (the .exe is a zip; extract it) and is
# never committed: only the finished animation is. Set BALATRO_SRC to the extracted folder.
BALATRO_SRC = Path(os.environ.get('BALATRO_SRC', Path.home() / 'Desktop' / 'Balatro SRC' / 'Balatro'))
CARD_W, CARD_H = 71, 95                       # one card on the 1x sheets
RANKS = '23456789TJQKA'
SUITS = 'HCDS'                                # rows of 8BitDeck.png


def balatro_sheet(name):
    path = BALATRO_SRC / 'resources' / 'textures' / '1x' / name
    if not path.exists():
        sys.exit(f'Balatro textures not found at {path}; extract Balatro.exe and set BALATRO_SRC')
    return Image.open(path).convert('RGBA')


def balatro_card(code, scale):
    """'AH' (ace of hearts), 'KS', ... or 'JOKER'. Upscaled with nearest neighbour to keep the pixels."""
    if code == 'JOKER':
        img = balatro_sheet('Jokers.png').crop((0, 0, CARD_W, CARD_H))
    else:
        x, y = RANKS.index(code[0]) * CARD_W, SUITS.index(code[1]) * CARD_H
        img = balatro_sheet('Enhancers.png').crop((CARD_W, 0, 2 * CARD_W, CARD_H))      # blank card front
        img.alpha_composite(balatro_sheet('8BitDeck.png').crop((x, y, x + CARD_W, y + CARD_H)))
    return img.resize((CARD_W * scale, CARD_H * scale), Image.NEAREST)


def balatro_chip(color, scale):
    col = {'red': 5, 'blue': 6}[color]
    img = balatro_sheet('Enhancers.png').crop((col * CARD_W, 4 * CARD_H, (col + 1) * CARD_W, 5 * CARD_H))
    img = img.crop(img.getbbox())
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def place(layer, solid, sprite, cx, cy):
    x, y = int(cx - sprite.width / 2), int(cy - sprite.height / 2)
    layer.paste(sprite, (x, y), sprite)
    full = Image.new('L', (solid.shape[1], solid.shape[0]), 0)
    full.paste(sprite.getchannel('A'), (x, y))
    return solid | (np.asarray(full) > 127)


def scanlines(W, H, step=3, alpha=26):
    img = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for y in range(0, H, step):
        d.line([(0, y), (W, y)], fill=(0, 0, 0, alpha))
    return img


def ankilatro(W, H, S, mobile):
    a, b = '#fe5f55', '#009dff'            # Balatro's mult red and chips blue
    k = 2
    solid = np.zeros((H, W), bool)
    layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    if mobile:
        items = [('JOKER', 0.25, 0.5), ('AH', 0.5, 0.5), ('chip:red', 0.74, 0.3), ('chip:blue', 0.82, 0.7)]
    else:
        items = [('JOKER', 0.3, 0.46), ('AH', 0.42, 0.54), ('KS', 0.54, 0.46),
                 ('chip:red', 0.68, 0.3), ('chip:blue', 0.73, 0.7), ('chip:red', 0.8, 0.5)]
    for code, fx, fy in items:
        sprite = balatro_chip(code[5:], k) if code.startswith('chip') else balatro_card(code, k)
        solid = place(layer, solid, sprite, W * fx, H * fy)
    overlay = Image.alpha_composite(layer, scanlines(W, H))
    sc = dict(solid=solid, sources=rake(W, H, 10 if mobile else 12, 2), colors=[a, b], u_in=0.08, nu=0.0045)
    return sc, overlay, CARD_H * k


def cloze(W, H, S, mobile):
    a, b = COLORS['cloze'], '#9b7bff'
    rng = np.random.default_rng(3)
    solid = np.zeros((H, W), bool)
    overlay = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    bh = 30 if not mobile else 24
    rows = [0.33, 0.67] if not mobile else [0.25, 0.5, 0.75]
    x_start, x_end = W * (0.2 if not mobile else 0.12), W * (0.72 if not mobile else 0.9)
    blank_row = 0
    for r, fy in enumerate(rows):
        x = x_start + (rng.uniform(0, 40) if r else 0)
        y = H * fy + (rng.uniform(-4, 4))
        k = 0
        while True:
            ww = rng.integers(36, 110)
            if x + ww > x_end:
                break
            if r == blank_row and k == 2:     # the cloze blank: two brackets the flow can pass between
                gap = 70
                for bx, flip in ((x, 1), (x + gap, -1)):
                    pts = [(bx, y - bh), (bx + 10 * flip, y - bh), (bx + 10 * flip, y - bh + 6), (bx + 5 * flip, y - bh + 6),
                           (bx + 5 * flip, y + bh - 6), (bx + 10 * flip, y + bh - 6), (bx + 10 * flip, y + bh), (bx, y + bh)]
                    solid |= polygon_mask(W, H, pts)
                    d.polygon(pts, fill=rgba(a))
                d.text((x + gap / 2, y + 1), '…', font=DISPLAY(22, 700), fill=rgba(a), anchor='mm')
                x += gap + 18
            else:
                box = [x, y - bh / 2, x + ww, y + bh / 2]
                img = Image.new('L', (W, H), 0)
                ImageDraw.Draw(img).rounded_rectangle(box, 5, fill=255)
                solid |= np.asarray(img) > 127
                d.rounded_rectangle(box, 5, fill=INK if k % 3 else INK_DIM)
                x += ww + rng.integers(14, 22)
            k += 1
    sc = dict(solid=solid, sources=rake(W, H, 11 if not mobile else 10, 2), colors=[a, b], u_in=0.09, nu=0.0025)
    return sc, overlay, bh


HOWSE = dict(green='#203f36', cream='#f4f1e8', gold='#c79535',
             cars=['#3f7a5f', '#6f8fd0', '#e0a93a', '#e0604a'])   # the four cars from HowseHowld's OG card
# The logo house from HowseHowld's favicon (viewBox 0 0 192 192), corners approximated.
LOGO_HOUSE = [(42, 75), (96, 34), (150, 75), (150, 149), (147, 155), (141, 159), (51, 159), (45, 155), (42, 149)]
LOGO_H = [(71, 71), (88, 71), (88, 91), (104, 91), (104, 71), (121, 71), (121, 126), (104, 126), (104, 105),
          (88, 105), (88, 126), (71, 126)]


def side_car(cx, ground, k):
    pts = [(0, -6), (0, -24), (22, -26), (38, -42), (84, -42), (104, -26), (122, -22), (122, -6)]
    return [(cx + x * k, ground + y * k) for x, y in pts]


def howse(W, H, S, mobile):
    gold, cream = HOWSE['gold'], HOWSE['cream']
    ground = H - 14
    solid = np.zeros((H, W), bool)
    solid[ground:] = True
    overlay = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    d.rectangle([0, ground, W, H], fill=(36, 40, 50, 255))
    sy = (0.66 if mobile else 0.74) * H / (159 - 34)
    hx = W * (0.1 if mobile else 0.22)

    def tf(pts):
        return [(hx + (x - 42) * sy, ground - (159 - y) * sy) for x, y in pts]

    house = tf(LOGO_HOUSE)
    solid |= polygon_mask(W, H, house)
    d.polygon(house, fill=rgba(cream))
    d.polygon(tf(LOGO_H), fill=rgba(HOWSE['green']))
    (gx, gy), = tf([(132, 132)])
    d.ellipse([gx - 11 * sy, gy - 11 * sy, gx + 11 * sy, gy + 11 * sy], fill=rgba(gold))
    # the driveway lineup
    k = 0.62 if mobile else 0.9
    x = hx + 108 * sy + (24 if mobile else 60)
    for col in HOWSE['cars']:
        car = side_car(x, ground, k)
        solid |= polygon_mask(W, H, car)
        d.polygon(car, fill=rgba(col))
        d.polygon([(x + 40 * k, ground - 39 * k), (x + 82 * k, ground - 39 * k), (x + 98 * k, ground - 27 * k),
                   (x + 28 * k, ground - 27 * k)], fill=(14, 22, 20, 200))
        for wx in (26, 96):
            c, r = x + wx * k, 11 * k
            d.ellipse([c - r, ground - 7 * k - r, c + r, ground - 7 * k + r], fill=(12, 14, 14, 255),
                      outline=rgba(cream), width=2)
            solid |= disc(W, H, c, ground - 7 * k, r) > 0
        x += 122 * k + (10 if mobile else 16)
    srcs = rake(W, H, 9 if mobile else 11, 2, y_lo=0.04, y_hi=0.96)
    sc = dict(solid=solid, sources=srcs, colors=[cream, gold], u_in=0.07, nu=0.004, walls='box', gain=1.5)
    return sc, overlay, (159 - 34) * sy


def terrain(W, H, x):
    return H - 20 - 26 * (0.6 + 0.5 * np.sin(x / W * 2 * math.pi * 1.0 + 0.8) + 0.35 * np.sin(x / W * 2 * math.pi * 2.3 + 2.1))


def scanair(W, H, S, mobile, frames, spf, warm):
    a, b = COLORS['scanair'], '#3fc8ff'
    xs = np.arange(W)
    ty = terrain(W, H, xs)
    solid = np.arange(H)[:, None] >= ty[None, :]
    agl = H * 0.45
    period = frames * spf
    span = W * 1.3

    def drone_at(step):
        ph = ((step - warm) % period) / period
        x = -W * 0.15 + span * ph
        return x, terrain(W, H, np.clip(x, 0, W - 1)) - agl

    rotors = (-30, 30) if not mobile else (-24, 24)
    ROTOR = 34 if not mobile else 26
    sx = 1 / S

    def force(step, flow, dye=None):
        x, y = drone_at(step)
        fy = np.zeros((flow.ny, flow.nx), np.float32)
        half = ROTOR / 2 * sx
        for r in rotors:
            cx, cy = (x + r) * sx, (y + 4) * sx
            x0, x1 = int(round(cx - half)), int(round(cx + half))
            y0 = int(round(cy))
            if x1 < 0 or x0 >= flow.nx:
                continue
            fy[max(y0, 0):y0 + 4, max(x0, 0):min(x1, flow.nx)] = 2.6e-3
        fy[flow.solid] = 0
        return (np.zeros_like(fy), fy)

    def sources_at(step):
        x, y = drone_at(step)
        return [(soft_disc(W, H, x + r, y + 8, 10), 0, 1.0) for r in rotors]

    # a thin layer of dust on the ground for the downwash to kick up
    Y = np.arange(H)[:, None]
    dust = ((Y >= ty[None, :] - 7) & (Y < ty[None, :] - 1)).astype(np.float32) * 0.55

    # flight path: constant height above terrain, with waypoints
    base = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(base)
    d.polygon([(0, H)] + [(int(x), float(ty[x])) for x in xs[::4]] + [(W - 1, float(ty[-1])), (W - 1, H)],
              fill=(30, 34, 42, 255))
    d.line([(int(x), float(ty[x])) for x in xs[::4]], fill=(90, 100, 118, 255), width=2)
    path = [(x, float(ty[x] - agl)) for x in xs[::6]]
    for i in range(0, len(path) - 1, 2):
        d.line([path[i], path[i + 1]], fill=(166, 240, 90, 110), width=2)
    wps = np.linspace(W * 0.06, W * 0.94, 7 if not mobile else 4)
    for wx in wps:
        wy = ty[int(wx)] - agl
        d.ellipse([wx - 5, wy - 5, wx + 5, wy + 5], outline=rgba(a), width=2)

    def overlay(step):
        img = base.copy()
        dd = ImageDraw.Draw(img)
        x, y = drone_at(step)
        # camera footprint flashes as the drone passes each waypoint
        for wx in wps:
            dist = abs(x - wx)
            if dist < 60:
                al = int(200 * (1 - dist / 60))
                gy = ty[int(np.clip(wx, 0, W - 1))]
                dd.polygon([(x - 3, y + 8), (x + 3, y + 8), (wx + 46, gy - 2), (wx - 46, gy - 2)],
                           fill=(166, 240, 90, al // 6), outline=(166, 240, 90, al))
        arm = rotors[1] + 4
        dd.rounded_rectangle([x - 16, y - 5, x + 16, y + 7], 4, fill=INK)
        dd.line([(x - arm, y - 2), (x + arm, y - 2)], fill=INK, width=4)
        for r in rotors:
            dd.line([(x + r - 16, y - 8), (x + r + 16, y - 8)], fill=INK, width=3)
            dd.line([(x + r, y - 8), (x + r, y - 2)], fill=INK, width=3)
        dd.ellipse([x - 4, y + 5, x + 4, y + 13], fill=rgba(a))
        return img

    sc = dict(solid=solid, sources=[(dust, 1, 1.0)], colors=[a, b], u_in=0.006, nu=0.002, walls='box',
              force=force, sources_at=sources_at, gain=2.0, decay=0.0015)
    return sc, overlay, ROTOR


PANELS = {
    'ankilatro': dict(
        scene=ankilatro, title='Ankilatro',
        fields=[('game', 'Balatro + Steamodded'), ('talks to', 'AnkiConnect'), ('lang', 'Lua')],
        alt='Ankilatro. Balatro cards (the Joker, the ace of hearts and the king of spades) and a few chips stand in '
            'a wind tunnel; red and blue smoke streams curl into vortices behind them.'),
    'cloze': dict(
        scene=cloze, title='Cloze Rephraser',
        fields=[('runs in', 'Anki 25.02+'), ('model', 'OpenRouter'), ('lang', 'Python')],
        alt='Cloze Rephraser. A sentence of word blocks with one bracketed blank stands in a flow; cyan and violet '
            'smoke is stirred into new shapes as it passes between the words.'),
    'howse': dict(
        scene=howse, title='HowseHowld',
        fields=[('type', 'Mobile PWA'), ('backend', 'Supabase'), ('lang', 'TypeScript')],
        alt='HowseHowld. Cream and gold smoke blows past the HowseHowld house logo and four cars lined up in the '
            'driveway.'),
    'scanair': dict(
        scene=scanair, title='ScanAir',
        fields=[('site', 'scanair.ca'), ('app', 'path.scanair.ca'), ('based in', 'Guelph, ON')],
        alt='ScanAir. A drone flies a terrain-following survey path over hills; its rotor downwash pushes green '
            'smoke into the ground, and a camera footprint flashes at each waypoint.'),
}


def panel(key, mobile=False):
    p = PANELS[key]
    W, H, BH, S = (640, 300, 120, 2) if mobile else (1280, 250, 84, 3)
    frames, fade = 120, 24
    spf = 18 if not mobile else 14
    warm = 3000 + 4000
    if key == 'scanair':
        frames = 160
        spf = round(W * 1.3 / S / DRONE_SPEED / frames)      # one pass of the drone per loop
        sc, overlay, length = p['scene'](W, H, S, mobile, frames, spf, warm)
    else:
        sc, overlay, length = p['scene'](W, H, S, mobile)
    re = reynolds(sc['u_in'] if key != 'scanair' else 0.15, length, S, sc['nu'])
    note = f'D2Q9 lattice Boltzmann  ·  Re {re:,.0f}'
    scene = Scene(W, H, S, sc.pop('solid'), sc.pop('sources'), sc.pop('colors'), steps_per_frame=spf,
                  warm_flow=3000, warm_dye=4000, frames=frames, fade=fade, **sc)
    if callable(overlay):
        draw = overlay

        def overlay(i, draw=draw):
            img = draw(warm + (i + 1) * scene.steps_per_frame)
            caption(img, note, (14, 10), 12)
            return img
    else:
        caption(overlay, note, (14, 10), 12)
    bar = Image.new('RGB', (W, BH), (0, 0, 0))
    d = ImageDraw.Draw(bar)
    col = COLORS[key]
    if mobile:
        d.rounded_rectangle([20, 22, 30, 50], 2, fill=rgba(col)[:3])
        d.text((40, 16), p['title'], font=DISPLAY(28, 600), fill=BAR_VALUE)
        field_columns(d, p['fields'], 20, 66, 200, 11, 15, align_right=False)
    else:
        d.rounded_rectangle([24, 30, 34, 56], 2, fill=rgba(col)[:3])
        d.text((46, 23), p['title'], font=DISPLAY(30, 600), fill=BAR_VALUE)
        field_columns(d, p['fields'], W - 24, 20, 220, 12, 17)
    return scene, overlay, bar, p['alt']


# ================================================================ main
def build(job):
    name, mobile, preview = job
    t = time.time()
    name, _, style = name.partition(':')        # e.g. hero:ice previews another hero style
    tag = name + (f'-{style}' if style else '') + ('-mobile' if mobile else '')
    log = lambda m: print(f'[{tag}] {m}', flush=True)
    scene, overlay, bar, _ = hero(mobile, style or None) if name == 'hero' else panel(name, mobile)
    if preview:
        scene.frames, scene.fade = 3, 0
        scene.steps_per_frame *= 20
    frames = simulate(scene, log)
    images = compose(frames, overlay, bar, bar.height)
    rel = 'hero' if name == 'hero' else f'projects/{name}'
    if preview:
        dst = HERE.parent.parent / 'preview'
        dst.mkdir(exist_ok=True)
        for i, im in enumerate(images):
            im.save(dst / f'{tag}_{i}.png')
        log(f'preview written ({time.time() - t:.0f}s)')
    else:
        save_animation(images, OUT / f'{rel}{"-mobile" if mobile else ""}.avif', scene.fps)
        log(f'done ({time.time() - t:.0f}s)')
    return tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*', default=['hero', *PANELS])
    ap.add_argument('--preview', action='store_true', help='write 3 PNG frames per graphic instead of WebP')
    ap.add_argument('--desktop-only', action='store_true')
    ap.add_argument('--jobs', type=int, default=6)
    args = ap.parse_args()
    jobs = [(n, m, args.preview) for n in args.names for m in ((False,) if args.desktop_only else (False, True))]
    with ProcessPoolExecutor(args.jobs) as ex:
        for tag in ex.map(build, jobs):
            pass


if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
    main()
