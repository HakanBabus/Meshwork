"""Procedural HDR environments: softbox studios and a physically based Rayleigh/Mie sky with sun and clouds."""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..core.noise import fbm2d

W, H = 1536, 768

ENVIRONMENT_NAMES = ("studio", "studio_dark", "studio_white", "daylight", "overcast", "golden_hour", "evening", "night_stadium")

RGB = tuple[float, float, float]


@dataclass(frozen=True)
class Environment:
    """Equirectangular linear-RGB light, plus how the camera sees the backdrop and floor."""

    radiance: np.ndarray  # (H, W, 3) float32
    exposure: float = 1.0
    backdrop: tuple[RGB, RGB] | None = None  # (horizon, zenith); None shows the sky itself
    floor: RGB = (0.18, 0.18, 0.18)
    floor_roughness: float = 0.55
    bloom: float = 0.05


def _directions() -> np.ndarray:
    theta = (np.arange(H) + 0.5) / H * np.pi
    phi = (np.arange(W) + 0.5) / W * 2.0 * np.pi - np.pi
    st, ct = np.sin(theta)[:, None], np.cos(theta)[:, None]
    return np.stack([st * np.cos(phi)[None], np.repeat(ct, W, axis=1), st * np.sin(phi)[None]], axis=-1)


def _smooth(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _aim(az: float, el: float) -> np.ndarray:
    a, e = np.radians(az), np.radians(el)
    return np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])


def _softbox(d: np.ndarray, az: float, el: float, w: float, h: float, power: float, color: RGB = (1.0, 1.0, 1.0)) -> np.ndarray:
    """Rectangular light panel. Azimuth 0 is +Z and 90 is +X; all angles in degrees."""
    f = _aim(az, el)
    r = np.cross((0.0, 1.0, 0.0), f)
    r /= max(float(np.linalg.norm(r)), 1e-6)
    up = np.cross(f, r)
    z = d @ f
    x = np.abs(d @ r) / np.maximum(z, 1e-4) / np.tan(np.radians(w * 0.5))
    y = np.abs(d @ up) / np.maximum(z, 1e-4) / np.tan(np.radians(h * 0.5))
    mask = (z > 0) * (1.0 - _smooth(0.9, 1.0, x)) * (1.0 - _smooth(0.9, 1.0, y))
    hot_centre = 1.0 - 0.35 * np.clip(x * x + y * y, 0.0, 1.0)
    return (mask * hot_centre * power)[..., None] * np.asarray(color)


def _studio(base: float, panels: list[tuple], tint: RGB = (1.0, 1.0, 1.0)) -> np.ndarray:
    d = _directions()
    img = (base * (0.55 + 0.45 * _smooth(-0.6, 0.9, d[..., 1])))[..., None] * np.asarray(tint)
    for p in panels:
        img = img + _softbox(d, *p)
    return img.astype(np.float32)


def _sky(sun_el: float, sun_az: float, turbidity: float, clouds: float, sun_power: float = 1.0, seed: int = 3) -> np.ndarray:
    """Numerically integrated single-scattering atmosphere with a soft sun disc and fBm clouds."""
    d = _directions()
    sun = _aim(sun_az, sun_el)
    re, ra, hr, hm = 6.36e6, 6.42e6, 7994.0, 1200.0
    beta_r = np.array([5.8e-6, 13.5e-6, 33.1e-6])
    beta_m = 21e-6 * turbidity
    org = np.array([0.0, re + 200.0, 0.0])

    def exit_dist(o: np.ndarray, v: np.ndarray) -> np.ndarray:
        b = np.einsum("...i,...i->...", o, v)
        return -b + np.sqrt(np.maximum(b * b - np.einsum("...i,...i->...", o, o) + ra * ra, 0.0))

    def sun_depth(p: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
        ls = exit_dist(p, np.broadcast_to(sun, p.shape)) / steps
        q = p[:, None] + sun * (ls[:, None] * (np.arange(steps) + 0.5))[..., None]
        h = np.maximum(np.linalg.norm(q, axis=-1) - re, 0.0)
        return np.exp(-h / hr).sum(1) * ls, np.exp(-h / hm).sum(1) * ls

    view = d[::4, ::4].reshape(-1, 3).copy()
    view[:, 1] = np.maximum(view[:, 1], 0.012)
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    steps = 20
    seg = exit_dist(np.broadcast_to(org, view.shape), view) / steps
    od_r, od_m = np.zeros(len(view)), np.zeros(len(view))
    sum_r, sum_m = np.zeros((len(view), 3)), np.zeros((len(view), 3))
    for i in range(steps):
        p = org + view * (seg * (i + 0.5))[:, None]
        h = np.linalg.norm(p, axis=1) - re
        dr, dm = np.exp(-h / hr) * seg, np.exp(-h / hm) * seg
        od_r += dr
        od_m += dm
        lr, lm = sun_depth(p, 8)
        att = np.exp(-(beta_r * (od_r + lr)[:, None] + beta_m * 1.1 * (od_m + lm)[:, None]))
        sum_r += att * dr[:, None]
        sum_m += att * dm[:, None]
    mu, g = view @ sun, 0.76
    ph_r = 3.0 / (16.0 * np.pi) * (1.0 + mu * mu)
    ph_m = 3.0 / (8.0 * np.pi) * ((1 - g * g) * (1 + mu * mu)) / ((2 + g * g) * (1 + g * g - 2 * g * mu) ** 1.5)
    low = 20.0 * (sum_r * beta_r * ph_r[:, None] + sum_m * beta_m * ph_m[:, None])
    low = low.reshape(H // 4, W // 4, 3).astype(np.float32)
    img = np.stack([np.asarray(Image.fromarray(low[..., c]).resize((W, H), Image.BICUBIC)) for c in range(3)], axis=-1)
    img = np.maximum(img, 0.0).astype(np.float64) * np.array([1.0, 0.90 - 0.12 * max(1.0 - sun_el / 30.0, 0.0), 1.02])  # stands in for ozone absorption

    sr, sm = sun_depth(org[None], 32)
    sun_color = np.exp(-(beta_r * sr[0] + beta_m * 1.1 * sm[0]))

    # Single scattering turns dark and muddy near the horizon. Real air there is bright, sunlit haze.
    row = img[int(np.argmin(np.abs(d[:, 0, 1] - 0.20)))]
    warm = sun_color / sun_color.max()
    haze = 1.5 * (0.62 * row + 0.38 * row.max(axis=1, keepdims=True) * (0.35 + 0.65 * warm))
    near = np.exp(-np.maximum(d[..., 1], 0.0) / 0.085)[..., None]
    img = img * (1.0 - near) + haze[None] * near

    if clouds > 0.0:
        y = np.maximum(d[..., 1], 0.03) + 0.10
        n = fbm2d(d[..., 0] / y * 0.9 + 7.0, d[..., 2] / y * 0.9, octaves=6, seed=seed)
        n = (n - n.min()) / max(float(np.ptp(n)), 1e-6)
        cover = 0.85 * _smooth(0.62 - 0.30 * clouds, 0.92 - 0.18 * clouds, n) * _smooth(0.02, 0.22, d[..., 1])
        lit = sun_color * (0.9 + 1.6 * np.clip(d @ sun, 0, 1)[..., None] ** 6) + low.mean(axis=(0, 1)) * 1.1
        img = img * (1.0 - cover[..., None]) + lit * cover[..., None]

    disc = _smooth(np.cos(np.radians(1.25)), np.cos(np.radians(0.85)), d @ sun)
    img += disc[..., None] * sun_color * 9000.0 * sun_power

    below = _smooth(0.0, -0.05, d[..., 1])[..., None]
    ground = 0.55 * img[H // 2 - 6 : H // 2].mean(axis=(0, 1))  # haze, so low views never show a black void
    return (img * (1.0 - below) + ground * below).astype(np.float32)


@functools.lru_cache(maxsize=8)
def get_environment(name: str) -> Environment:
    """Return a named lighting setup (see `ENVIRONMENT_NAMES`)."""
    if name == "studio":
        img = _studio(
            0.30,
            [
                (-42.0, 46.0, 62.0, 52.0, 7.0, (1.0, 0.97, 0.93)),
                (68.0, 24.0, 26.0, 74.0, 3.2, (0.90, 0.95, 1.0)),
                (172.0, 38.0, 80.0, 22.0, 5.0),
                (0.0, 88.0, 70.0, 70.0, 2.2),
            ],
        )
        return Environment(img, 0.92, ((0.25, 0.26, 0.28), (0.09, 0.10, 0.115)), (0.20, 0.205, 0.215), 0.40)
    if name == "studio_dark":
        img = _studio(
            0.035,
            [
                (-58.0, 30.0, 30.0, 84.0, 9.0, (1.0, 0.95, 0.88)),
                (74.0, 22.0, 18.0, 88.0, 8.0, (0.78, 0.89, 1.0)),
                (168.0, 42.0, 96.0, 16.0, 11.0),
                (10.0, 84.0, 44.0, 44.0, 3.2),
            ],
            tint=(0.85, 0.93, 1.0),
        )
        return Environment(img, 1.25, ((0.020, 0.022, 0.028), (0.005, 0.006, 0.008)), (0.016, 0.017, 0.020), 0.34, 0.09)
    if name == "studio_white":
        img = _studio(1.05, [(-42.0, 46.0, 62.0, 52.0, 5.0), (70.0, 30.0, 40.0, 70.0, 2.4), (0.0, 88.0, 80.0, 80.0, 2.0)])
        return Environment(img, 0.72, ((1.25, 1.25, 1.26), (1.05, 1.06, 1.08)), (0.80, 0.80, 0.80), 0.60, 0.02)
    if name == "daylight":
        return Environment(_sky(47.0, 38.0, 0.8, 0.55), 0.60, None, (0.40, 0.385, 0.36), 0.85, 0.04)
    if name == "overcast":
        y = _directions()[..., 1:2]
        img = (0.55 + 1.35 * _smooth(-0.1, 1.0, y)) * np.array([0.93, 0.97, 1.03])
        return Environment(np.where(y < 0.0, 0.32, img).astype(np.float32), 0.72, None, (0.30, 0.30, 0.30), 0.75, 0.03)
    if name == "golden_hour":
        return Environment(_sky(9.0, 58.0, 1.5, 0.75, 1.5, seed=11), 0.95, None, (0.34, 0.31, 0.28), 0.80, 0.09)
    if name == "evening":  # blue dusk with a low warm fill, so the lamps in the scene do the work
        d = _directions()
        img = np.array([0.050, 0.062, 0.095]) * (0.6 + 0.9 * _smooth(-0.2, 0.9, d[..., 1]))[..., None]
        img = img + _softbox(d, 34.0, 40.0, 70.0, 50.0, 0.85, (1.0, 0.84, 0.66))
        img = img + _softbox(d, -60.0, 34.0, 40.0, 50.0, 0.40, (0.62, 0.76, 1.0))
        return Environment(img.astype(np.float32), 2.6, ((0.030, 0.034, 0.045), (0.010, 0.012, 0.018)), (0.055, 0.052, 0.052), 0.42, 0.10)
    if name == "night_stadium":
        d = _directions()
        glow = 0.45 + 1.2 * (1.0 - _smooth(-0.05, 0.55, np.abs(d[..., 1])))
        img = np.array([0.020, 0.032, 0.066]) * glow[..., None]
        for az in (35.0, -145.0):
            img = img + _softbox(d, az, 60.0, 34.0, 26.0, 8.0, (0.94, 0.97, 1.0))
        return Environment(img.astype(np.float32), 1.0, ((0.022, 0.032, 0.060), (0.004, 0.006, 0.016)), (0.045, 0.05, 0.06), 0.40, 0.13)
    raise ValueError(f"Unknown lighting '{name}'. Use one of: {', '.join(ENVIRONMENT_NAMES)}")
