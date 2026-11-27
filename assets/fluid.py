"""A small 2D CFD engine for the profile graphics.

Flow:   D2Q9 lattice Boltzmann (BGK) with a Smagorinsky eddy viscosity, so it
        stays stable at the high Reynolds numbers that make good vortices.
        Obstacles are bounce-back walls; a uniform inflow enters on the left.
Dye:    passive tracers on a finer grid, advected with MacCormack + a limiter so
        filaments stay sharp instead of smearing out.
Render: dark schlieren-style vorticity shading with luminous dye on top,
        written as a seamlessly looping animated WebP.

Everything is deterministic: same inputs, same bytes.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONTS = HERE / 'fonts'

# ------------------------------------------------------------------ lattice
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], np.float32)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], np.float32)
WT = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, np.float32)
UMAX = 0.22
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
LEFTWARD = [3, 6, 7]


def equilibrium(rho, ux, uy):
    cu = 3 * (CX[:, None, None] * ux + CY[:, None, None] * uy)
    usq = 1.5 * (ux * ux + uy * uy)
    return rho * WT[:, None, None] * (1 + cu + 0.5 * cu * cu - usq)


class Flow:
    """Channel flow, left to right, around a boolean `solid` mask (ny, nx)."""

    def __init__(self, solid, u_in=0.09, nu=0.004, cs=0.16, walls='periodic', seed=0):
        self.solid = solid.astype(bool)
        self.ny, self.nx = solid.shape
        self.u_in, self.cs, self.walls = u_in, cs, walls
        self.tau0 = 3 * nu + 0.5
        rng = np.random.default_rng(seed)
        ux = np.full(solid.shape, u_in, np.float32)
        uy = (0.01 * u_in * rng.standard_normal(solid.shape)).astype(np.float32)
        ux[self.solid] = uy[self.solid] = 0
        self.rho = np.ones(solid.shape, np.float32)
        self.ux, self.uy = ux, uy
        self.f = equilibrium(self.rho, ux, uy).astype(np.float32)
        self.f_in = equilibrium(np.ones((self.ny, 1), np.float32), np.full((self.ny, 1), u_in, np.float32),
                                np.zeros((self.ny, 1), np.float32))
        if walls == 'box':   # no-slip top and bottom rows
            self.solid[0] = self.solid[-1] = True
        inlet_u = np.where(self.solid[:, :1], 0, u_in).astype(np.float32)
        self.f_in = equilibrium(np.ones((self.ny, 1), np.float32), inlet_u, np.zeros((self.ny, 1), np.float32))

    def step(self, force=None):
        f = self.f
        rho = f.sum(0)
        ux = (f * CX[:, None, None]).sum(0) / rho
        uy = (f * CY[:, None, None]).sum(0) / rho
        if force is not None:            # Shan-Chen velocity shift
            ux = ux + self.tau0 * force[0] / rho
            uy = uy + self.tau0 * force[1] / rho
        sp = np.sqrt(ux * ux + uy * uy)
        lim = np.minimum(1, UMAX / np.maximum(sp, 1e-9))   # guard against rare spikes at sharp corners
        ux, uy = ux * lim, uy * lim
        feq = equilibrium(rho, ux, uy)
        neq = f - feq
        pxx = (neq * (CX * CX)[:, None, None]).sum(0)
        pyy = (neq * (CY * CY)[:, None, None]).sum(0)
        pxy = (neq * (CX * CY)[:, None, None]).sum(0)
        q = np.sqrt(pxx * pxx + pyy * pyy + 2 * pxy * pxy)
        tau = 0.5 * (self.tau0 + np.sqrt(self.tau0 ** 2 + 18 * self.cs ** 2 * q / rho))
        f = f - neq / tau
        f[:, :, :1] = self.f_in
        for i in range(1, 9):
            f[i] = np.roll(f[i], (int(CY[i]), int(CX[i])), axis=(0, 1))
        f[LEFTWARD, :, -1] = f[LEFTWARD, :, -2]
        s = self.solid
        f[:, s] = f[OPP][:, s]
        self.f = f
        ux[s] = uy[s] = 0
        self.rho, self.ux, self.uy = rho, ux, uy

    def vorticity(self):
        return (np.gradient(self.uy, axis=1) - np.gradient(self.ux, axis=0)).astype(np.float32)


# ------------------------------------------------------------------ dye
class Dye:
    """Up to four tracer channels on a grid `scale` times finer than the flow."""

    def __init__(self, flow, scale, channels):
        self.flow, self.s = flow, scale
        self.h, self.w = flow.ny * scale, flow.nx * scale
        self.c = np.zeros((self.h, self.w, channels), np.float32)
        self.X, self.Y = np.meshgrid(np.arange(self.w, dtype=np.float32), np.arange(self.h, dtype=np.float32))

    def velocity(self):
        size = (self.w, self.h)
        u = cv2.resize(self.flow.ux, size, interpolation=cv2.INTER_LINEAR) * self.s
        v = cv2.resize(self.flow.uy, size, interpolation=cv2.INTER_LINEAR) * self.s
        return u, v

    def advect(self, dt):
        u, v = self.velocity()
        X, Y, c = self.X, self.Y, self.c
        # RK2 back-trace
        mx, my = X - 0.5 * dt * u, Y - 0.5 * dt * v
        um = cv2.remap(u, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        vm = cv2.remap(v, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bx, by = X - dt * um, Y - dt * vm
        fwd = self._remap(c, bx, by)
        back = self._remap(fwd, X + dt * um, Y + dt * vm)
        out = fwd + 0.5 * (c - back)
        k = np.ones((3, 3), np.uint8)
        lo = self._remap(cv2.erode(c, k).reshape(c.shape), bx, by, cv2.INTER_NEAREST)
        hi = self._remap(cv2.dilate(c, k).reshape(c.shape), bx, by, cv2.INTER_NEAREST)
        self.c = np.clip(out, lo, hi)

    def _remap(self, img, mx, my, interp=cv2.INTER_LINEAR):
        out = cv2.remap(img, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out.reshape(img.shape)


# ------------------------------------------------------------------ scene
def hex_rgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255


@dataclass
class Scene:
    width: int                       # output pixels
    height: int                      # fluid area height in output pixels
    scale: int                       # output pixels per lattice cell
    solid: np.ndarray                # (height, width) bool, output resolution
    sources: list                    # [(mask (h,w) float, channel, amount)]
    colors: list                     # one hex per channel
    u_in: float = 0.09
    nu: float = 0.0035
    walls: str = 'periodic'
    force: Callable | None = None    # force(step, flow, dye) -> (fx, fy) or None
    sources_at: Callable | None = None   # sources_at(step) -> extra sources
    steps_per_frame: int = 14
    advect_every: int = 7
    warm_flow: int = 5000
    warm_dye: int = 5000
    frames: int = 120
    fade: int = 24
    fps: int = 20
    gain: float = 2.2
    decay: float = 0.0
    shade: float = 1.0
    seed: int = 0
    ramp: list | None = None         # color channel 0 through these stops instead of a flat color
    backdrop: np.ndarray | None = None   # (h, w, 3) float image under the fluid instead of flat black
    shade_color: str | None = None   # tint of the vorticity shading


def downsample(mask, s):
    h, w = mask.shape
    return mask[:h - h % s, :w - w % s].reshape(h // s, s, w // s, s).mean((1, 3)) > 0.5


def simulate(sc: Scene, log=print):
    """Run the scene and return a list of float RGB frames (h, w, 3) that loop."""
    flow = Flow(downsample(sc.solid, sc.scale), sc.u_in, sc.nu, walls=sc.walls, seed=sc.seed)
    dye = Dye(flow, sc.scale, len(sc.colors))
    solid_fine = cv2.resize(flow.solid.astype(np.uint8), (dye.w, dye.h), interpolation=cv2.INTER_NEAREST) > 0
    solid_fine |= sc.solid[:dye.h, :dye.w]
    step = 0

    def advance(n, with_dye):
        nonlocal step
        for _ in range(n):
            fxy = sc.force(step, flow, dye) if sc.force else None
            flow.step(fxy)
            step += 1
            if with_dye and step % sc.advect_every == 0:
                dye.advect(sc.advect_every)
                srcs = list(sc.sources) + (sc.sources_at(step) if sc.sources_at else [])
                for mask, ch, amt in srcs:
                    dye.c[:, :, ch] = np.maximum(dye.c[:, :, ch], mask[:dye.h, :dye.w] * amt)
                if sc.decay:
                    dye.c *= 1 - sc.decay
                dye.c[solid_fine] = 0
            if step % 250 == 0 and not np.isfinite(flow.f[0].sum()):
                raise RuntimeError(f'flow diverged at step {step}')

    advance(sc.warm_flow, False)
    log(f'  flow warm ({step} steps)')
    advance(sc.warm_dye, True)
    log(f'  dye warm ({step} steps)')
    raw = []
    total = sc.frames + sc.fade
    for i in range(total):
        advance(sc.steps_per_frame, True)
        raw.append(render(sc, flow, dye))
    log(f'  rendered {total} frames ({step} steps)')
    out = []
    for i in range(sc.frames):
        if i < sc.fade:   # crossfade the tail into the head so the loop is seamless
            a = (i + 0.5) / sc.fade
            a = a * a * (3 - 2 * a)
            out.append(raw[sc.frames + i] * (1 - a) + raw[i] * a)
        else:
            out.append(raw[i])
    return out


BG = hex_rgb('#05070b')
SHADE = hex_rgb('#8b97ad')


def render(sc, flow, dye):
    w = flow.vorticity() / (max(sc.u_in, 0.05) / 8)
    w = cv2.resize(w, (dye.w, dye.h), interpolation=cv2.INTER_CUBIC)
    sch = 0.16 * sc.shade * np.tanh(np.abs(w) * 0.6)[..., None]
    base = BG if sc.backdrop is None else sc.backdrop[:dye.h, :dye.w]
    rgb = base + (hex_rgb(sc.shade_color) if sc.shade_color else SHADE) * sch
    for k, col in enumerate(sc.colors):
        c = dye.c[:, :, k:k + 1]
        a = 1 - np.exp(-sc.gain * c)
        tint = ramp(sc.ramp, np.clip(c[..., 0], 0, 1)) if (k == 0 and sc.ramp) else hex_rgb(col)
        rgb = 1 - (1 - rgb) * (1 - tint * a)                    # screen blend: dye glows
    if rgb.shape[:2] != (sc.height, sc.width):                  # grid didn't divide evenly
        rgb = cv2.resize(rgb, (sc.width, sc.height), interpolation=cv2.INTER_LINEAR)
    return rgb


def ramp(stops, x):
    """Piecewise-linear color ramp over [0, 1]; x may be a scalar or an array."""
    cols = np.array([hex_rgb(h) for h in stops])
    pos = np.linspace(0, 1, len(cols))
    x = np.asarray(x, np.float32)
    return np.stack([np.interp(x, pos, cols[:, i]) for i in range(3)], -1).astype(np.float32)


# ------------------------------------------------------------------ type
def font(name, size, weight=None):
    f = ImageFont.truetype(str(FONTS / name), size)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


DISPLAY = lambda size, weight=700: font('SpaceGrotesk.ttf', size, weight)
MONO = lambda size, weight=400: font('JetBrainsMono.ttf', size, weight)


def text_mask(w, h, text, fnt, center, anchor='mm', stroke=0):
    img = Image.new('L', (w, h), 0)
    ImageDraw.Draw(img).text(center, text, font=fnt, fill=255, anchor=anchor, stroke_width=stroke, stroke_fill=255)
    return np.asarray(img, np.float32) / 255


def disc(w, h, cx, cy, r):
    Y, X = np.mgrid[:h, :w]
    return ((X - cx) ** 2 + (Y - cy) ** 2 <= r * r).astype(np.float32)


def soft_disc(w, h, cx, cy, r):
    Y, X = np.mgrid[:h, :w]
    d = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) / r
    return np.clip(1 - d, 0, 1).astype(np.float32) ** 0.6


def polygon_mask(w, h, pts):
    img = Image.new('L', (w, h), 0)
    ImageDraw.Draw(img).polygon([tuple(p) for p in pts], fill=255)
    return np.asarray(img) > 127


# ------------------------------------------------------------------ data bar
BAR_BG = (0, 0, 0)
BAR_RULE = (40, 44, 52)
BAR_LABEL = (128, 136, 150)
BAR_VALUE = (236, 239, 244)


def to_image(frame):
    return Image.fromarray(np.clip(frame * 255 + 0.5, 0, 255).astype(np.uint8), 'RGB')


def compose(frames, overlay=None, bar=None, bar_h=0):
    """Paint the per-frame overlay (obstacles, labels) and the static data bar."""
    out = []
    for i, fr in enumerate(frames):
        img = to_image(fr)
        if overlay is not None:
            ov = overlay(i) if callable(overlay) else overlay
            img.paste(ov, (0, 0), ov)
        if bar is not None:
            full = Image.new('RGB', (img.width, img.height + bar_h), BAR_BG)
            full.paste(img, (0, 0))
            full.paste(bar, (0, img.height))
            img = full
        out.append(img)
    return out


def save_animation(images, path, fps, quality=60):
    """Write a looping animation (AVIF or WebP, by extension) plus a still WebP for reduced motion."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    common = dict(save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0)
    if path.suffix == '.avif':
        images[0].save(path, quality=quality, speed=4, **common)
    else:
        images[0].save(path, quality=72, method=6, minimize_size=True, **common)
    still = path.with_name(path.stem + '-still.webp')
    images[len(images) // 3].save(still, quality=85, method=6)
    print(f'  {path.name}: {path.stat().st_size / 1024:.0f} KB, {still.name}: {still.stat().st_size / 1024:.0f} KB')
