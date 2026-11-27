"""Draw the contribution calendar as a convection tank: python assets/activity.py --out dist

Each week of the last year is a heater on the floor of the tank, as hot as that
week was busy. Buoyancy lifts the heat into plumes; the real day-by-day calendar
sits underneath, aligned with its heaters.

Needs GITHUB_TOKEN (and optionally GITHUB_USER). With --data file.json it reads a
saved calendar instead, which is also what it writes next to the images so CI can
skip redrawing when nothing changed.
"""
import argparse
import datetime as dt
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fluid import BAR_LABEL, BAR_RULE, BAR_VALUE, DISPLAY, MONO, Scene, compose, ramp, save_animation, simulate  # noqa: E402

HEAT = ['#2a1050', '#7a1f8a', '#d4366e', '#ff7a3d', '#ffd166', '#fff6d8']
EMPTY = (22, 26, 34)
QUERY = """query($login: String!) { user(login: $login) { contributionsCollection { contributionCalendar {
  totalContributions weeks { contributionDays { date contributionCount weekday } } } } } }"""


def fetch(user, token):
    body = json.dumps({'query': QUERY, 'variables': {'login': user}}).encode()
    req = urllib.request.Request('https://api.github.com/graphql', body,
                                 {'Authorization': f'bearer {token}', 'User-Agent': 'profile-activity'})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    cal = data['data']['user']['contributionsCollection']['contributionCalendar']
    weeks = []
    for w in cal['weeks']:
        days = [None] * 7
        for d in w['contributionDays']:
            days[d['weekday']] = [d['date'], d['contributionCount']]
        weeks.append(days)
    return {'user': user, 'total': cal['totalContributions'], 'weeks': weeks}


def stats(cal):
    days = [d for w in cal['weeks'] for d in w if d]
    counts = [c for _, c in days]
    longest = run = 0
    for c in counts:
        run = run + 1 if c else 0
        longest = max(longest, run)
    current = 0
    for c in reversed(counts[:-1] if counts and counts[-1] == 0 else counts):   # today may not have started yet
        if not c:
            break
        current += 1
    totals = [sum(d[1] for d in w if d) for w in cal['weeks']]
    k = int(np.argmax(totals))
    first = next(d for d in cal['weeks'][k] if d)[0]
    busiest = dt.date.fromisoformat(first).strftime('%b %-d' if os.name != 'nt' else '%b %#d')
    return dict(total=cal['total'], totals=totals, longest=longest, current=current,
                busiest=f'{totals[k]} · week of {busiest}', peak_day=max(counts) if counts else 0)


def build(cal, mobile=False):
    st = stats(cal)
    weeks = cal['weeks']
    n = len(weeks)
    if mobile:
        W, H, S, margin, cell, gap, BH = 640, 240, 2, 14, 8, 3, 150
    else:
        W, H, S, margin, cell, gap, BH = 1280, 230, 3, 24, 16, 6, 96
    col = (W - 2 * margin) / n
    floor = H - 10
    solid = np.zeros((H, W), bool)
    solid[floor:] = True

    peak = max(max(st['totals']), 1)
    sources, pads = [], []
    vent = np.zeros((H // S, W // S), np.float32)    # a small updraft over each heater, like a hot vent
    for i, t in enumerate(st['totals']):
        x0, x1 = margin + i * col + 1.5, margin + (i + 1) * col - 1.5
        heat = (t / peak) ** 0.6 if t else 0.0
        pads.append((x0, x1, heat))
        if heat:
            m = np.zeros((H, W), np.float32)
            xs = np.arange(int(x0), int(x1) + 1)
            across = np.sin(np.pi * (xs - x0 + 0.5) / (x1 - x0 + 1)).clip(0, 1) ** 0.25
            up = np.linspace(0.45, 1, 13)[:, None] ** 0.8        # fades out upward
            m[floor - 16:floor - 3, xs] = up * across[None, :]
            sources.append((m, 0, 0.3 + 0.7 * heat))
            vent[(floor - 24) // S:floor // S, int(x0 / S):int(x1 / S) + 1] = -1.5e-4 * (0.4 + 0.6 * heat)

    beta = 7e-5
    cache = {}

    def force(step, flow, dye):
        key = step // 7
        if key not in cache:
            cache.clear()
            t = dye.c[:, :, 0]
            tc = t.reshape(flow.ny, S, flow.nx, S).mean((1, 3))
            fy = (-beta * tc + vent[:flow.ny, :flow.nx]).astype(np.float32)
            fy[flow.solid] = 0
            cache[key] = (np.zeros_like(fy), fy)
        return cache[key]

    sc = Scene(W, H, S, solid, sources, ['#ffffff'], u_in=0.0, nu=0.003, walls='box', force=force, ramp=HEAT,
               gain=3.2, decay=0.004, steps_per_frame=30 if not mobile else 24, warm_flow=0, warm_dye=6000,
               frames=120, fade=24, shade=0.8, seed=1)

    overlay = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    d.rectangle([0, floor, W, H], fill=(26, 30, 38, 255))
    for x0, x1, heat in pads:
        c = tuple(int(v * 255) for v in ramp(HEAT, 0.25 + 0.75 * heat)) if heat else (44, 50, 62)
        d.rounded_rectangle([x0, floor - 2, x1, floor + 4], 2, fill=c + (255,))
    d.text((margin - 10 if not mobile else 10, 10), 'Convection tank  ·  one heater per week', font=MONO(12, 500),
           fill=(200, 208, 222, 150))

    # the calendar under the tank, then the data bar
    CH = 7 * cell + 6 * gap + 2 * 14 + 18
    under = Image.new('RGB', (W, CH + BH), (0, 0, 0))
    d = ImageDraw.Draw(under)
    peak_day = max(st['peak_day'], 1)
    last_month = None
    for i, w in enumerate(weeks):
        x = margin + i * col + (col - cell) / 2
        for k, day in enumerate(w):
            if not day:
                continue
            y = 14 + 18 + k * (cell + gap)
            c = day[1]
            fill = tuple(int(v * 255) for v in ramp(HEAT, 0.2 + 0.8 * (c / peak_day) ** 0.6)) if c else EMPTY
            d.rounded_rectangle([x, y, x + cell, y + cell], 2 if mobile else 3, fill=fill)
        first = next((dd for dd in w if dd), None)
        if first:
            month = first[0][:7]
            if month != last_month and i < n - 2:
                if last_month is not None:
                    label = dt.date.fromisoformat(first[0]).strftime('%b')
                    d.text((x, 10), label, font=MONO(11 if mobile else 12, 500), fill=BAR_LABEL)
                last_month = month
    y0 = CH
    d.line([(0, y0), (W, y0)], fill=BAR_RULE)
    days = lambda k: f'{k} day' + ('' if k == 1 else 's')
    fields = [('busiest week', st['busiest']), ('longest streak', days(st['longest'])),
              ('current streak', days(st['current']))]
    total = f"{st['total']:,} contributions in the last year"
    if mobile:
        d.text((20, y0 + 18), total, font=DISPLAY(22, 500), fill=BAR_VALUE)
        for k, (label, value) in enumerate(fields):
            x, y = 20 + (k % 2) * 300, y0 + 62 + (k // 2) * 44
            d.text((x, y), label.upper(), font=MONO(11, 500), fill=BAR_LABEL)
            d.text((x, y + 15), value, font=DISPLAY(15, 500), fill=BAR_VALUE)
    else:
        d.text((24, y0 + 30), total, font=DISPLAY(26, 500), fill=BAR_VALUE)
        cw = 200
        for k, (label, value) in enumerate(fields):
            x = W - 24 - (len(fields) - k) * cw
            d.line([(x, y0 + 24), (x, y0 + 72)], fill=BAR_RULE)
            d.text((x + 12, y0 + 28), label.upper(), font=MONO(12, 500), fill=BAR_LABEL)
            d.text((x + 12, y0 + 49), value, font=DISPLAY(17, 500), fill=BAR_VALUE)
    return sc, overlay, under


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='dist')
    ap.add_argument('--data', help='read the calendar from this JSON instead of the API')
    ap.add_argument('--preview', action='store_true')
    ap.add_argument('--fetch-only', action='store_true', help='just write activity.json')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.data:
        cal = json.loads(Path(args.data).read_text())
    else:
        cal = fetch(os.environ.get('GITHUB_USER', 'OneFourBrandon'), os.environ['GITHUB_TOKEN'])
    (out / 'activity.json').write_text(json.dumps(cal, separators=(',', ':')))
    if args.fetch_only:
        return
    for mobile in (False, True):
        name = 'activity-mobile' if mobile else 'activity'
        sc, overlay, under = build(cal, mobile)
        if args.preview:
            sc.frames, sc.fade, sc.steps_per_frame = 3, 0, sc.steps_per_frame * 20
        frames = simulate(sc, lambda m: print(f'[{name}] {m}', flush=True))
        images = compose(frames, overlay, under, under.height)
        if args.preview:
            for i, im in enumerate(images):
                im.save(out / f'{name}_{i}.png')
        else:
            save_animation(images, out / f'{name}.webp', sc.fps)


if __name__ == '__main__':
    main()
