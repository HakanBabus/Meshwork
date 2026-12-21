"""Procedural 2D PBR TextureCanvas for crisp markings, pitches, scoreboards, LED boards, and signage."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..core.noise import fbm2d
from .pbr import Material, mat_from_textures
from .procedural import height_to_normal


def _rgb255(c: Sequence[float] | tuple[int, int, int]) -> tuple[int, int, int]:
    if max(c) <= 1.0:
        return (int(np.clip(c[0] * 255, 0, 255)), int(np.clip(c[1] * 255, 0, 255)), int(np.clip(c[2] * 255, 0, 255)))
    return (int(c[0]), int(c[1]), int(c[2]))


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in ("arialbd.ttf", "consolab.ttf", "DejaVuSans-Bold.ttf", "arial.ttf", "consola.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


class TextureCanvas:
    """High-resolution 2D canvas using normalized [0..1] UV coordinates to paint razor-sharp PBR textures."""

    def __init__(self, width: int = 1024, height: int = 1024, bg: Sequence[float] = (0.2, 0.2, 0.2)) -> None:
        self.width = int(width)
        self.height = int(height)
        self.img = Image.new("RGB", (self.width, self.height), _rgb255(bg))
        self.draw = ImageDraw.Draw(self.img)

    def _px(self, u: float, v: float) -> tuple[int, int]:
        return (int(round(u * (self.width - 1))), int(round(v * (self.height - 1))))

    def rect(
        self,
        u0: float,
        v0: float,
        u1: float,
        v1: float,
        fill: Sequence[float] | None = None,
        outline: Sequence[float] | None = None,
        line_px: int = 2,
    ) -> TextureCanvas:
        x0, y0 = self._px(u0, v0)
        x1, y1 = self._px(u1, v1)
        self.draw.rectangle(
            [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
            fill=None if fill is None else _rgb255(fill),
            outline=None if outline is None else _rgb255(outline),
            width=max(int(line_px), 1),
        )
        return self

    def line(self, u0: float, v0: float, u1: float, v1: float, color: Sequence[float], width_px: int = 3) -> TextureCanvas:
        self.draw.line([self._px(u0, v0), self._px(u1, v1)], fill=_rgb255(color), width=max(int(width_px), 1))
        return self

    def ellipse(
        self,
        u0: float,
        v0: float,
        u1: float,
        v1: float,
        fill: Sequence[float] | None = None,
        outline: Sequence[float] | None = None,
        width_px: int = 3,
    ) -> TextureCanvas:
        x0, y0 = self._px(u0, v0)
        x1, y1 = self._px(u1, v1)
        self.draw.ellipse(
            [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
            fill=None if fill is None else _rgb255(fill),
            outline=None if outline is None else _rgb255(outline),
            width=max(int(width_px), 1),
        )
        return self

    def arc(
        self,
        u0: float,
        v0: float,
        u1: float,
        v1: float,
        start_deg: float,
        end_deg: float,
        color: Sequence[float],
        width_px: int = 3,
    ) -> TextureCanvas:
        x0, y0 = self._px(u0, v0)
        x1, y1 = self._px(u1, v1)
        self.draw.arc(
            [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
            start=start_deg,
            end=end_deg,
            fill=_rgb255(color),
            width=max(int(width_px), 1),
        )
        return self

    def text(
        self,
        u: float,
        v: float,
        text: str,
        color: Sequence[float] = (1.0, 1.0, 1.0),
        size_px: int = 32,
        anchor: str = "mm",
    ) -> TextureCanvas:
        font = _load_font(size_px)
        self.draw.text(self._px(u, v), text, fill=_rgb255(color), font=font, anchor=anchor)
        return self

    def add_micro_grain(self, strength: float = 0.05, freq: float = 24.0, seed: int = 17) -> TextureCanvas:
        arr = np.asarray(self.img, dtype=np.float64) / 255.0
        xs = np.linspace(0.0, freq, self.width, endpoint=False)
        ys = np.linspace(0.0, freq * (self.height / self.width), self.height, endpoint=False)
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        n = fbm2d(xx, yy, octaves=3, seed=seed) * float(strength)
        arr = np.clip(arr + n[..., None], 0.0, 1.0)
        self.img = Image.fromarray((arr * 255.0).astype(np.uint8), mode="RGB")
        self.draw = ImageDraw.Draw(self.img)
        return self

    def to_material(
        self,
        name: str,
        roughness: float = 0.72,
        metallic: float = 0.0,
        emissive: tuple[float, float, float] = (0.0, 0.0, 0.0),
        bump_strength: float = 0.0,
        double_sided: bool = False,
    ) -> Material:
        alb = np.asarray(self.img, dtype=np.uint8)
        nor = None
        if bump_strength > 1e-4:
            lum = (alb[..., 0].astype(np.float64) * 0.3 + alb[..., 1] * 0.59 + alb[..., 2] * 0.11) / 255.0
            nor = height_to_normal(lum, strength=bump_strength)
        return mat_from_textures(
            name=name,
            albedo_rgb=alb,
            normal_rgb=nor,
            metallic=metallic,
            roughness=roughness,
            emissive=emissive,
            double_sided=double_sided,
        )


def make_football_pitch_material(
    total_x: float = 124.0,
    total_z: float = 86.0,
    pitch_x: float = 105.0,
    pitch_z: float = 68.0,
    width_px: int = 2048,
    height_px: int = 1420,
) -> Material:
    """Paint a razor-sharp FIFA Law 1 regulation football pitch (105x68m) centered inside a synthetic turf apron!

    Maps directly onto `plane(total_x, total_z)` where U runs along X (`-total_x/2 .. +total_x/2`)
    and V runs along Z (`-total_z/2 .. +total_z/2`).
    """
    c = TextureCanvas(width_px, height_px, bg=(0.11, 0.31, 0.14))

    def to_u(wx: float) -> float:
        return (wx + total_x * 0.5) / total_x

    def to_v(wz: float) -> float:
        return (wz + total_z * 0.5) / total_z

    hx, hz = pitch_x * 0.5, pitch_z * 0.5

    # Outer dark emerald synthetic apron + subtle border track
    c.rect(to_u(-hx - 5.5), to_v(-hz - 4.5), to_u(hx + 5.5), to_v(hz + 4.5), fill=(0.13, 0.35, 0.16))

    # 18 alternating mowed grass stripes across the 105m playing surface
    n_stripes = 18
    stripe_w = pitch_x / n_stripes
    for i in range(n_stripes):
        x0 = -hx + i * stripe_w
        x1 = x0 + stripe_w
        col = (0.17, 0.48, 0.19) if (i % 2 == 0) else (0.21, 0.54, 0.22)
        c.rect(to_u(x0), to_v(-hz), to_u(x1), to_v(hz), fill=col)

    # Subtle natural turf blade texture variation before crisp chalk lines
    c.add_micro_grain(strength=0.032, freq=36.0, seed=105)

    # Crisp FIFA white chalk markings (12cm real width -> ~4-5px at 2048px)
    white = (0.96, 0.97, 0.96)
    lw = 5

    # Outer touchlines & goal lines
    c.rect(to_u(-hx), to_v(-hz), to_u(hx), to_v(hz), outline=white, line_px=lw)
    # Halfway line
    c.line(to_u(0.0), to_v(-hz), to_u(0.0), to_v(hz), color=white, width_px=lw)
    # Center circle (radius 9.15m) & center spot
    c.ellipse(to_u(-9.15), to_v(-9.15), to_u(9.15), to_v(9.15), outline=white, width_px=lw)
    c.ellipse(to_u(-0.45), to_v(-0.45), to_u(0.45), to_v(0.45), fill=white)

    # Both penalty areas (16.5m deep x 40.32m wide), goal areas (5.5m x 18.32m), penalty spots (11m), and penalty arcs (9.15m)
    for sign in (-1.0, 1.0):
        gx = sign * hx
        px_in = gx - sign * 16.5
        bx_in = gx - sign * 5.5
        spot_x = gx - sign * 11.0
        # 18-yard Penalty area
        c.rect(to_u(min(gx, px_in)), to_v(-20.16), to_u(max(gx, px_in)), to_v(20.16), outline=white, line_px=lw)
        # 6-yard Goal area
        c.rect(to_u(min(gx, bx_in)), to_v(-9.16), to_u(max(gx, bx_in)), to_v(9.16), outline=white, line_px=lw)
        # Penalty spot
        c.ellipse(to_u(spot_x - 0.36), to_v(-0.36), to_u(spot_x + 0.36), to_v(0.36), fill=white)
        # Penalty arc outside 16.5m box (angle cos = 5.5 / 9.15 -> ~53 deg)
        if sign < 0:
            c.arc(to_u(spot_x - 9.15), to_v(-9.15), to_u(spot_x + 9.15), to_v(9.15), -53.0, 53.0, color=white, width_px=lw)
        else:
            c.arc(to_u(spot_x - 9.15), to_v(-9.15), to_u(spot_x + 9.15), to_v(9.15), 127.0, 233.0, color=white, width_px=lw)

        # Corner arcs (1m radius, drawn slightly bold for aerial readability)
        cr = 1.25
        for sz in (-1.0, 1.0):
            cz = sz * hz
            if sign < 0 and sz < 0:
                a0, a1 = 0.0, 90.0
            elif sign < 0 and sz > 0:
                a0, a1 = 270.0, 360.0
            elif sign > 0 and sz < 0:
                a0, a1 = 90.0, 180.0
            else:
                a0, a1 = 180.0, 270.0
            c.arc(to_u(gx - cr), to_v(cz - cr), to_u(gx + cr), to_v(cz + cr), a0, a1, color=white, width_px=lw)

    return c.to_material("fifa_turf_pitch", roughness=0.86, metallic=0.0, bump_strength=1.4)


def make_scoreboard_material(
    home: str = "AETHER",
    away: str = "TITANS",
    score: str = "2 - 1",
    clock: str = "88:42",
    banner: str = "CHAMPIONS FINAL",
) -> Material:
    """Paint a crisp glowing HD stadium Jumbotron scoreboard texture."""
    c = TextureCanvas(1024, 512, bg=(0.04, 0.07, 0.14))
    # Header bar
    c.rect(0.0, 0.0, 1.0, 0.20, fill=(0.08, 0.22, 0.56))
    c.text(0.5, 0.10, banner, color=(0.95, 0.98, 1.0), size_px=42)
    # Team badges / score cards
    c.rect(0.04, 0.26, 0.34, 0.72, fill=(0.09, 0.18, 0.36), outline=(0.30, 0.65, 1.0), line_px=4)
    c.rect(0.66, 0.26, 0.96, 0.72, fill=(0.34, 0.09, 0.12), outline=(1.0, 0.38, 0.32), line_px=4)
    c.rect(0.37, 0.26, 0.63, 0.72, fill=(0.06, 0.09, 0.16), outline=(0.95, 0.80, 0.25), line_px=4)
    c.text(0.19, 0.49, home, color=(0.92, 0.97, 1.0), size_px=54)
    c.text(0.81, 0.49, away, color=(1.0, 0.93, 0.93), size_px=54)
    c.text(0.50, 0.49, score, color=(1.0, 0.90, 0.32), size_px=82)
    # Clock footer
    c.rect(0.36, 0.78, 0.64, 0.94, fill=(0.09, 0.42, 0.20))
    c.text(0.50, 0.86, clock, color=(0.96, 1.0, 0.96), size_px=42)
    return c.to_material("jumbotron_screen", roughness=0.22, metallic=0.05, emissive=(1.15, 1.15, 1.15))


def make_led_ribbon_material(
    text: str = "MESHWORK ARENA   •   AGENT-NATIVE 3D   •   CHAMPIONS CUP   •   ",
    bg: Sequence[float] = (0.04, 0.14, 0.44),
    accent: Sequence[float] = (0.0, 0.78, 1.0),
) -> Material:
    """Paint a bright glowing stadium perimeter LED advertising board texture."""
    c = TextureCanvas(1024, 128, bg=bg)
    c.rect(0.0, 0.0, 1.0, 0.12, fill=accent)
    c.rect(0.0, 0.88, 1.0, 1.0, fill=accent)
    c.text(0.5, 0.50, text, color=(0.98, 0.99, 1.0), size_px=44)
    return c.to_material("led_ad_ribbon", roughness=0.25, metallic=0.05, emissive=(0.95, 1.0, 1.15))
