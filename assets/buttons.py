"""Animated contact buttons for the README: python assets/buttons.py

Each button is a small SVG: a dark pill with glowing smoke streaklines drifting
through it (CSS keyframes, which run inside <img>), an icon, and the label as
vector outlines (GitHub does not load fonts inside images).
"""
import math
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

HERE = Path(__file__).resolve().parent
W, H, R = 236, 56, 14

BUTTONS = [
    dict(name='email', label='Email me', accent='#dfe6f0', glow='#7fcfff', icon='mail'),
    dict(name='linkedin', label='LinkedIn', accent='#4da3ff', glow='#9fd0ff', icon='linkedin'),
]


def outline(text, size, x, baseline, weight=600):
    """Text as one SVG path, laid out with the font's advances (no kerning needed at this size)."""
    font = instantiateVariableFont(TTFont(HERE / 'fonts' / 'SpaceGrotesk.ttf'), {'wght': weight})
    gs, cmap, hmtx = font.getGlyphSet(), font.getBestCmap(), font['hmtx']
    k = size / font['head'].unitsPerEm
    pen = SVGPathPen(gs)
    for ch in text:
        name = cmap[ord(ch)]
        gs[name].draw(TransformPen(pen, (k, 0, 0, -k, x, baseline)))
        x += hmtx[name][0] * k
    return pen.getCommands(), x


def wave(y, amp, lam, width):
    """A sine streakline from -lam to width + lam, so shifting it by lam loops seamlessly."""
    pts = []
    x = -lam
    while x <= width + lam:
        pts.append(f'{x:.1f} {y + amp * math.sin(2 * math.pi * x / lam):.2f}')
        x += 4
    return 'M' + 'L'.join(pts)


def icon(kind, cx, cy, color):
    if kind == 'mail':
        return (f'<g fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round">'
                f'<rect x="{cx - 11}" y="{cy - 8}" width="22" height="16" rx="3"/>'
                f'<path d="M{cx - 10} {cy - 6}L{cx} {cy + 1}L{cx + 10} {cy - 6}"/></g>')
    # a rounded square with "in", drawn from the label font
    d, _ = outline('in', 15, cx - 7.2, cy + 5.6, 700)
    return (f'<rect x="{cx - 11}" y="{cy - 11}" width="22" height="22" rx="4" fill="{color}"/>'
            f'<path d="{d}" fill="#0b0e14"/>')


def button(b):
    lines, css = [], []
    rows = [(12, 2.2, 58, 6.0, 0.8), (20, 3.0, 74, 8.5, 0.55), (28, 2.4, 64, 7.0, 0.85),
            (36, 3.2, 80, 9.5, 0.55), (44, 2.6, 60, 6.5, 0.75)]
    for i, (y, amp, lam, dur, op) in enumerate(rows):
        lines.append(f'<path class="s{i}" d="{wave(y, amp, lam, W)}" stroke="{b["glow"] if i % 2 else b["accent"]}" '
                     f'stroke-width="1.8" fill="none" opacity="{op}"/>')
        css.append(f'.s{i}{{animation:flow{i} {dur}s linear infinite}}'
                   f'@keyframes flow{i}{{from{{transform:translateX(-{lam}px)}}to{{transform:translateX(0)}}}}')
    text, end = outline(b['label'], 19, 62, 35)
    css.append('.sheen{animation:sheen 4.8s ease-in-out infinite}'
               f'@keyframes sheen{{0%,55%{{transform:translateX(-{W}px)}}100%{{transform:translateX({W}px)}}}}')
    css.append('.edge{animation:pulse 3.6s ease-in-out infinite}'
               '@keyframes pulse{0%,100%{stroke-opacity:.35}50%{stroke-opacity:.9}}')
    css.append('@media (prefers-reduced-motion:reduce){*{animation:none!important}}')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{b["label"]}">
<title>{b["label"]}</title>
<style>{''.join(css)}</style>
<defs>
<clipPath id="pill"><rect width="{W}" height="{H}" rx="{R}"/></clipPath>
<linearGradient id="fade" x1="0" x2="1"><stop offset="0" stop-color="#0b0e14" stop-opacity=".96"/><stop offset=".42" stop-color="#0b0e14" stop-opacity=".6"/><stop offset="1" stop-color="#0b0e14" stop-opacity=".05"/></linearGradient>
<linearGradient id="shine" x1="0" x2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".5" stop-color="#fff" stop-opacity=".16"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>
</defs>
<g clip-path="url(#pill)">
<rect width="{W}" height="{H}" fill="#0b0e14"/>
{''.join(lines)}
<rect width="{W}" height="{H}" fill="url(#fade)"/>
<rect class="sheen" x="0" width="{W * 0.5:.0f}" height="{H}" fill="url(#shine)"/>
</g>
<rect class="edge" x=".75" y=".75" width="{W - 1.5}" height="{H - 1.5}" rx="{R - .75}" fill="none" stroke="{b["accent"]}" stroke-width="1.5"/>
{icon(b["icon"], 36, H / 2, b["accent"])}
<path d="{text}" fill="#eef1f6"/>
<path d="M{end + 12:.1f} {H / 2 - 5}l5 5l-5 5" fill="none" stroke="{b["accent"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
'''


if __name__ == '__main__':
    out = HERE / 'buttons'
    out.mkdir(exist_ok=True)
    for b in BUTTONS:
        svg = button(b)
        (out / f'{b["name"]}.svg').write_text(svg, encoding='utf-8')
        print(f'buttons/{b["name"]}.svg: {len(svg.encode()) / 1024:.1f} KB')
