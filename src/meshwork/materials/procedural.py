"""Fast vectorized procedural PBR texture synthesis (Albedo, Metallic-Roughness, Tangent Normal)."""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from PIL import Image

from ..core.noise import perlin2d, worley2d


def _grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float64)
    return np.meshgrid(t, t, indexing="xy")


def _tileable_fbm(u: np.ndarray, v: np.ndarray, freq: float, octaves: int = 4, seed: int = 0) -> np.ndarray:
    """Exact single-pass periodic 2D fBm (4x faster than 4-corner crossfade & 100% seamless!)."""
    base_f = max(int(round(freq)), 1)
    total = np.zeros_like(u, dtype=np.float64)
    amp = 1.0
    norm = 0.0
    f = base_f
    for i in range(octaves):
        total += amp * perlin2d(u * f, v * f, seed=seed + i * 1013, period=f)
        norm += amp
        amp *= 0.5
        f *= 2
    return total / max(norm, 1e-9)


def height_to_normal(height: np.ndarray, strength: float = 2.5) -> np.ndarray:
    """Convert [0, 1] heightfield to tangent-space RGB uint8 normal map via periodic Sobel filter."""
    h = np.asarray(height, dtype=np.float64)
    # Periodic Sobel, so normal maps tile without a seam. Smoothing across comes after the difference along.
    along_x = np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)
    along_y = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
    half = 0.5 * float(strength)
    dx = (along_x + 0.5 * (np.roll(along_x, -1, axis=0) + np.roll(along_x, 1, axis=0))) * half
    dy = (along_y + 0.5 * (np.roll(along_y, -1, axis=1) + np.roll(along_y, 1, axis=1))) * half
    nx = -dx
    ny = dy  # rows run down the picture, but green points up (OpenGL and glTF)
    nz = np.ones_like(h)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    rgb = np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _pack_mr(roughness: np.ndarray, metallic: np.ndarray) -> np.ndarray:
    """glTF 2.0 Metallic-Roughness texture packing: R=AO/unused(255), G=Roughness, B=Metallic."""
    r = np.full_like(roughness, 255.0)
    g = np.clip(roughness, 0.04, 1.0) * 255.0
    b = np.clip(metallic, 0.0, 1.0) * 255.0
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _to_u8_rgb(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def _streaks(u: np.ndarray, v: np.ndarray, across: int, along: int, seed: int) -> np.ndarray:
    """Noise stretched along `v`, seamless on both axes: periodic across, cross-faded along."""
    n0 = perlin2d(u * across, v * along, seed=seed, period=across)
    n1 = perlin2d(u * across, (v - 1.0) * along + across, seed=seed, period=across)
    return (n0 * (1.0 - v) + n1 * v) / np.sqrt((1.0 - v) ** 2 + v**2)


def _gen_wood(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    albedo, mr, height = _wood_layers(size, params)
    return albedo, mr, height_to_normal(height, strength=0.9)


def _wood_layers(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat-sawn timber: growth rings drifting along `v`, with fine fibres and open pores."""
    u, v = _grid(size)
    c1 = np.array(params.get("light", [0.64, 0.45, 0.27]), dtype=np.float64)
    c2 = np.array(params.get("dark", [0.38, 0.23, 0.12]), dtype=np.float64)
    rings = max(int(round(float(params.get("rings", 11.0)))), 1)
    rough = float(params.get("roughness", 0.56))
    seed = int(params.get("seed", 11))
    fine = int(params.get("fine", 1))  # larger for tiles that span several boards

    layers = ((3 * fine, 2, 0), (9, 3, 3), (90 * fine, 3 * fine, 19), (210 * fine, 7 * fine, 23), (260 * fine, 22 * fine, 29))
    with ThreadPoolExecutor(min(len(layers), os.cpu_count() or 1)) as pool:
        wide, narrow, coarse, thin, pore = pool.map(lambda k: _streaks(u, v, k[0], k[1], seed + k[2]), layers)
    drift = wide * 1.5 + narrow * 0.35
    phase = (u * rings + drift) % 1.0
    ring = np.where(phase < 0.82, (phase / 0.82) ** 2.2, 1.0 - (phase - 0.82) / 0.18)  # slow earlywood, abrupt latewood
    fibre = coarse * 0.6 + thin * 0.4
    pores = np.clip(pore * 3.0 - 0.95, 0.0, 1.0)
    tone = _tileable_fbm(u, v, freq=2.0, octaves=2, seed=seed + 31)

    dark = np.clip(0.62 * ring + 0.35 * fibre + 0.28 * tone + 0.12, 0.0, 1.0)
    albedo = (c1 * (1.0 - dark[..., None]) + c2 * dark[..., None]) * (1.0 - 0.45 * pores[..., None])
    r_map = np.clip(rough + 0.10 * dark + 0.22 * pores - 0.05, 0.2, 0.95)
    height = 0.5 - 0.20 * ring + 0.10 * fibre - 0.5 * pores
    if params.get("grain") == "x":
        albedo, r_map, height = albedo.swapaxes(0, 1), r_map.T, height.T
    return _to_u8_rgb(albedo), _pack_mr(r_map, np.zeros_like(r_map)), height


def _gen_forged_metal(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u, v = _grid(size)
    base = np.array(params.get("base", [0.24, 0.26, 0.29]), dtype=np.float64)
    highlight = np.array(params.get("highlight", [0.56, 0.59, 0.63]), dtype=np.float64)
    metallic = float(params.get("metallic", 0.92))
    rough = float(params.get("roughness", 0.34))
    hammered = float(params.get("hammered", 0.75))
    seed = int(params.get("seed", 23))

    f1, _ = worley2d(u * 12.0, v * 12.0, seed=seed, period=12)
    dimples = np.clip(f1 * 1.35, 0.0, 1.0)
    micro = _tileable_fbm(u, v, freq=9.0, octaves=4, seed=seed + 31) * 0.5 + 0.5
    scratches = _tileable_fbm(u * 1.5, v * 6.0, freq=6.0, octaves=2, seed=seed + 53) * 0.5 + 0.5

    patina = np.clip(dimples * 0.55 + micro * 0.35 + scratches * 0.10, 0.0, 1.0)
    albedo = base[None, None, :] * (1.0 - patina[..., None] * 0.65) + highlight[None, None, :] * (patina[..., None] * 0.65)
    r_map = np.clip(rough + (1.0 - patina) * 0.28, 0.12, 0.82)
    m_map = np.clip(metallic - (1.0 - patina) * 0.14, 0.5, 1.0)
    height = dimples * hammered + micro * 0.35
    return _to_u8_rgb(albedo), _pack_mr(r_map, m_map), height_to_normal(height, strength=3.0 * hammered + 0.8)


def _gen_brushed_metal(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u, v = _grid(size)
    base = np.array(params.get("base", [0.76, 0.78, 0.81]), dtype=np.float64)
    metallic = float(params.get("metallic", 0.94))
    rough = float(params.get("roughness", 0.24))
    seed = int(params.get("seed", 37))

    line = _streaks(v, u, 240, 3, seed) * 0.6 + _streaks(v, u, 110, 2, seed + 5) * 0.4
    smudge = _tileable_fbm(u, v, freq=3.0, octaves=3, seed=seed + 7)
    albedo = np.clip(base * (0.97 + 0.05 * line[..., None]), 0.0, 1.0)
    r_map = np.clip(rough + 0.10 * line + 0.05 * smudge, 0.04, 0.9)
    return _to_u8_rgb(albedo), _pack_mr(r_map, np.full_like(r_map, metallic)), height_to_normal(line, strength=0.10)


def _gen_carbon_fiber(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crisp 2x2 diagonal twill carbon fiber weave with authentic specular contrast."""
    u, v = _grid(size)
    dark = np.array(params.get("dark", [0.07, 0.08, 0.095]), dtype=np.float64)
    light = np.array(params.get("light", [0.22, 0.24, 0.27]), dtype=np.float64)
    cells = float(params.get("cells", 24.0))
    rough = float(params.get("roughness", 0.26))

    iu = np.floor(u * cells).astype(np.int32)
    iv = np.floor(v * cells).astype(np.int32)
    fu = (u * cells) - iu
    fv = (v * cells) - iv

    # 2x2 twill pattern: ((iu + iv) % 4) < 2 chooses warp vs weft
    warp = ((iu + iv) & 3) < 2
    profile_u = np.sin(fu * np.pi)
    profile_v = np.sin(fv * np.pi)
    weave_h = np.where(warp, profile_u * (0.7 + 0.3 * profile_v), profile_v * (0.7 + 0.3 * profile_u))
    tone = np.where(warp, 0.25 + 0.75 * profile_u, 0.10 + 0.45 * profile_v)

    albedo = dark[None, None, :] * (1.0 - tone[..., None]) + light[None, None, :] * tone[..., None]
    r_map = np.where(warp, rough, rough + 0.14)
    m_map = np.full_like(r_map, 0.18)
    return _to_u8_rgb(albedo), _pack_mr(r_map, m_map), height_to_normal(weave_h, strength=0.7)


def _gen_leather(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u, v = _grid(size)
    base = np.array(params.get("base", [0.18, 0.12, 0.09]), dtype=np.float64)
    seam_col = np.array(params.get("seam", [0.09, 0.06, 0.04]), dtype=np.float64)
    rough = float(params.get("roughness", 0.62))
    wrap_seams = bool(params.get("wrap_seams", False))
    seed = int(params.get("seed", 47))

    f1, edge = worley2d(u * 64.0, v * 64.0, seed=seed, period=64)
    pebble = np.clip(1.0 - f1 * 1.25, 0.0, 1.0)
    grain = _tileable_fbm(u, v, freq=8.0, octaves=3, seed=seed + 5) * 0.5 + 0.5

    height = pebble * 0.65 + grain * 0.35
    albedo = base[None, None, :] * (0.82 + 0.28 * height[..., None])
    r_map = np.clip(rough + (0.5 - pebble) * 0.18, 0.28, 0.92)

    if wrap_seams:
        # Diagonal overlapping athletic/tool leather wrap grooves
        phase = (u * 2.0 + v * 6.0) % 1.0
        groove = np.exp(-((phase - 0.05) / 0.035) ** 2)
        height = height * (1.0 - 0.65 * groove)
        albedo = albedo * (1.0 - 0.45 * groove[..., None]) + seam_col[None, None, :] * (0.45 * groove[..., None])
        r_map = np.clip(r_map + 0.18 * groove, 0.25, 0.95)

    m_map = np.zeros_like(r_map)
    return _to_u8_rgb(albedo), _pack_mr(r_map, m_map), height_to_normal(height, strength=1.1)


def _gen_masonry(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u, v = _grid(size)
    style = str(params.get("style", "stone"))
    stone = np.array(params.get("stone", [0.50, 0.48, 0.45]), dtype=np.float64)
    mortar = np.array(params.get("mortar", [0.28, 0.27, 0.25]), dtype=np.float64)
    cols = float(params.get("cols", 6.0))
    rows = float(params.get("rows", 12.0))
    rough = float(params.get("roughness", 0.84))
    seed = int(params.get("seed", 61))

    noise = _tileable_fbm(u, v, freq=8.0, octaves=4, seed=seed) * 0.5 + 0.5

    if style == "plaster":
        albedo = stone[None, None, :] * (0.88 + 0.20 * noise[..., None])
        r_map = np.clip(rough + (0.5 - noise) * 0.12, 0.5, 0.98)
        return _to_u8_rgb(albedo), _pack_mr(r_map, np.zeros_like(r_map)), height_to_normal(noise, strength=1.5)

    if style == "rock":
        f1, edge = worley2d(u * 6.0, v * 6.0, seed=seed, period=6)
        cracks = np.clip(edge * 4.5, 0.0, 1.0)
        fine = _tileable_fbm(u, v, freq=16.0, octaves=4, seed=seed + 19) * 0.5 + 0.5
        h_rock = np.clip(0.55 * noise + 0.25 * fine + 0.20 * (1.0 - np.clip(f1, 0.0, 1.0)), 0.0, 1.0) * (0.65 + 0.35 * cracks)
        albedo = mortar[None, None, :] * (1.0 - h_rock[..., None]) + stone[None, None, :] * (0.72 + 0.45 * h_rock[..., None])
        r_map = np.clip(rough + (0.5 - fine) * 0.16, 0.55, 0.98)
        return _to_u8_rgb(albedo), _pack_mr(r_map, np.zeros_like(r_map)), height_to_normal(h_rock, strength=3.4)

    if style == "cobble":
        f1, edge = worley2d(u * cols, v * rows, seed=seed, period=int(max(cols, rows)))
        is_mortar = edge < 0.08
        block_h = np.where(is_mortar, 0.15, 0.65 + 0.35 * np.clip(1.0 - f1, 0.0, 1.0)) * (0.85 + 0.25 * noise)
        albedo = np.where(is_mortar[..., None], mortar, stone * (0.78 + 0.38 * noise[..., None]))
        r_map = np.where(is_mortar, 0.95, np.clip(rough - 0.1 * noise, 0.4, 0.95))
        return _to_u8_rgb(albedo), _pack_mr(r_map, np.zeros_like(r_map)), height_to_normal(block_h, strength=3.2)

    # Running-bond brick, dressed stone, or overlapping roof shingles
    row_i = np.floor(v * rows).astype(np.int32)
    u_off = (u * cols + (row_i & 1) * 0.5)
    col_i = np.floor(u_off).astype(np.int32)
    fu = u_off - col_i
    fv = (v * rows) - row_i

    # Per-block deterministic tint variation (uint64-safe on Windows)
    cu = col_i.astype(np.uint64)
    ru = row_i.astype(np.uint64)
    su = np.uint64(int(seed) & 0xFFFFFFFF)
    bh = (
        ((cu * np.uint64(73856093)) ^ (ru * np.uint64(19349663)) ^ (su * np.uint64(83492791)))
        & np.uint64(0xFFFF)
    ).astype(np.float64) / 65535.0
    gap = 0.06 if style != "shingle" else 0.04
    in_joint = (fu < gap) | (fu > 1.0 - gap) | (fv < gap) | (fv > 1.0 - gap)

    if style == "shingle":
        # Sloped shingle overlap height
        h_tile = np.where(in_joint, 0.15, 0.35 + 0.65 * (1.0 - fv)) * (0.88 + 0.2 * noise)
    else:
        h_tile = np.where(in_joint, 0.12, 0.72 + 0.28 * noise)

    tint = (0.82 + 0.34 * bh)[..., None]
    albedo = np.where(in_joint[..., None], mortar, stone * tint * (0.86 + 0.26 * noise[..., None]))
    r_map = np.where(in_joint, 0.95, np.clip(rough + (0.5 - bh) * 0.12, 0.45, 0.96))
    return _to_u8_rgb(albedo), _pack_mr(r_map, np.zeros_like(r_map)), height_to_normal(h_tile, strength=3.0)


def _gen_bark(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u, v = _grid(size)
    base = np.array(params.get("base", [0.30, 0.21, 0.14]), dtype=np.float64)
    dark = np.array(params.get("dark", [0.13, 0.09, 0.06]), dtype=np.float64)
    seed = int(params.get("seed", 73))
    furrows = _tileable_fbm(u * 5.0, v * 0.8, freq=4.0, octaves=4, seed=seed) * 0.5 + 0.5
    fine = _tileable_fbm(u, v, freq=14.0, octaves=3, seed=seed + 13) * 0.5 + 0.5
    h = np.clip(0.72 * furrows + 0.28 * fine, 0.0, 1.0)
    albedo = dark[None, None, :] * (1.0 - h[..., None]) + base[None, None, :] * h[..., None]
    r_map = np.clip(0.88 - 0.12 * h, 0.65, 0.98)
    return _to_u8_rgb(albedo), _pack_mr(r_map, np.zeros_like(r_map)), height_to_normal(h, strength=3.5)


def _gen_foliage(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u, v = _grid(size)
    base = np.array(params.get("base", [0.14, 0.30, 0.13]), dtype=np.float64)
    tip = np.array(params.get("tip", [0.24, 0.44, 0.19]), dtype=np.float64)
    seed = int(params.get("seed", 89))
    mottle = _tileable_fbm(u, v, freq=10.0, octaves=4, seed=seed) * 0.5 + 0.5
    f1, _ = worley2d(u * 16.0, v * 16.0, seed=seed + 3, period=16)
    h = np.clip(0.6 * mottle + 0.4 * (1.0 - np.clip(f1, 0.0, 1.0)), 0.0, 1.0)
    albedo = base[None, None, :] * (1.0 - h[..., None]) + tip[None, None, :] * h[..., None]
    r_map = np.clip(0.76 - 0.15 * h, 0.45, 0.95)
    return _to_u8_rgb(albedo), _pack_mr(r_map, np.zeros_like(r_map)), height_to_normal(h, strength=2.2)


def _gen_terrain_detail(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Neutral albedo detail + rocky/grassy micro-normal map designed to multiply with terrain biome vertex colors."""
    u, v = _grid(size)
    seed = int(params.get("seed", 97))
    n1 = _tileable_fbm(u, v, freq=12.0, octaves=4, seed=seed) * 0.5 + 0.5
    n2 = _tileable_fbm(u, v, freq=28.0, octaves=3, seed=seed + 11) * 0.5 + 0.5
    h = 0.65 * n1 + 0.35 * n2
    # Near-white subtle micro-variation so vertex biome color stays vibrant & detailed
    albedo = np.repeat((0.86 + 0.24 * h)[..., None], 3, axis=-1)
    r_map = np.clip(0.84 + (0.5 - h) * 0.18, 0.55, 0.98)
    return _to_u8_rgb(albedo), _pack_mr(r_map, np.zeros_like(r_map)), height_to_normal(h, strength=2.2)


def _gen_fabric(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Woven or piled cloth. `threads` is the thread count across one tile."""
    u, v = _grid(size)
    base = np.array(params.get("base", [0.6, 0.55, 0.48]), dtype=np.float64)
    kind = str(params.get("kind", "linen"))
    seed = int(params.get("seed", 5))
    n = int(params.get("threads", 48))
    cloud = _tileable_fbm(u, v, freq=5.0, octaves=3, seed=seed)
    if kind in ("linen", "canvas"):
        slub = 0.0 if kind == "canvas" else 0.35
        over = np.where((np.floor(u * n) + np.floor(v * n)) % 2 == 0, 1.0, 0.0)
        warp = np.abs(np.sin(np.pi * u * n)) ** 0.7 * (1 + slub * _streaks(u, v, n, 5, seed + 1))
        weft = np.abs(np.sin(np.pi * v * n)) ** 0.7 * (1 + slub * _streaks(v, u, n, 5, seed + 2))
        height = 0.30 + 0.5 * np.where(over > 0, warp * (0.55 + 0.45 * np.abs(np.sin(np.pi * v * n))), weft * (0.55 + 0.45 * np.abs(np.sin(np.pi * u * n))))
        tone, strength, rough = 0.74 + 0.36 * height + 0.05 * cloud, 1.5, 0.92
    elif kind == "boucle":
        f1, _ = worley2d(u * n * 0.5, v * n * 0.5, seed=seed, period=max(n // 2, 1))
        curl = _tileable_fbm(u, v, freq=float(n), octaves=2, seed=seed + 4)
        height = np.clip(1.0 - f1 * 0.95 + 0.22 * curl, 0.0, 1.0)
        tone, strength, rough = 0.66 + 0.42 * height + 0.05 * cloud, 2.6, 0.97
    elif kind == "knit":
        m = max(n // 4, 2)
        a = (u * m) % 1.0 - 0.5
        stitch = (v * m * 1.6 + np.abs(a) * 1.3) % 1.0
        height = np.clip(np.cos(np.pi * (np.abs(a) * 2 - 0.5) * 0.95), 0, 1) ** 0.6 * (0.35 + 0.65 * np.sin(np.pi * stitch))
        tone, strength, rough = 0.62 + 0.46 * height + 0.04 * cloud, 2.6, 0.95
    elif kind == "velvet":
        nap = _tileable_fbm(u, v, freq=90.0, octaves=2, seed=seed + 3)
        height = 0.5 + 0.18 * nap
        tone, strength, rough = 0.92 + 0.30 * cloud + 0.06 * nap, 0.5, 0.72
    else:
        raise ValueError(f"Unknown fabric '{kind}'. Use linen, canvas, boucle, knit, or velvet.")
    albedo = np.clip(base * tone[..., None], 0.0, 1.0)
    return _to_u8_rgb(albedo), _pack_mr(np.full_like(u, rough), np.zeros_like(u)), height_to_normal(height, strength=strength)


def _gen_planks(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Floorboards along `v`: each board is cut from a different place in the timber, with staggered end joints."""
    boards = int(params.get("boards", 8))
    wood, mr, _ = _wood_layers(size, {**params, "rings": 34.0, "fine": 3})
    mean = wood.reshape(-1, 3).mean(axis=0)
    wood = np.minimum(mean * 1.12 + (wood - mean) * 0.6, 255.0)  # boards at room scale read calmer than a close-up of timber
    height = mr[..., 1].astype(np.float64) / 255.0
    rng = np.random.default_rng(int(params.get("seed", 11)))
    rough = float(params.get("roughness", 0.42))
    albedo = np.empty((size, size, 3))
    rmap, groove = np.empty((size, size)), np.zeros((size, size))
    edges = np.round(np.linspace(0, size, boards + 1)).astype(int)
    rows = np.arange(size)
    line = max(size // 700, 1)
    for k in range(boards):
        a, b = edges[k], edges[k + 1]
        first = int(rng.uniform(0, size / 2)) if boards > 1 else 0
        for top, length in ((first, size // 2), (first + size // 2, size - size // 2)):
            r = (top + np.arange(length)) % size
            du, dv = rng.integers(0, size, 2)
            tone = rng.uniform(0.80, 1.12) * np.array([1.0, rng.uniform(0.97, 1.02), rng.uniform(0.92, 1.03)])
            src = np.ix_((rows[r] + dv) % size, (np.arange(a, b) + du) % size)
            albedo[np.ix_(r, np.arange(a, b))] = wood[src] / 255.0 * tone
            rmap[np.ix_(r, np.arange(a, b))] = rough + 0.5 * (height[src] - height.mean())
            groove[np.ix_(r[:line], np.arange(a, b))] = 1.0
        groove[:, a : a + line] = 1.0
    albedo *= 1.0 - 0.62 * groove[..., None]
    rmap = np.clip(rmap + 0.35 * groove, 0.15, 0.95)
    return _to_u8_rgb(albedo), _pack_mr(rmap, np.zeros_like(rmap)), height_to_normal(0.5 - 0.35 * groove - 0.10 * height, strength=1.2)


def _gen_worn(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An old finish: ragged chips and scratches down to rust, bare metal, or wood, with faded and dirty patches."""
    u, v = _grid(size)
    color = np.array(params["color"], dtype=np.float64)
    kind, wear, seed = params["kind"], float(params["wear"]), int(params["seed"])
    rough = float(params["roughness"])

    def noise(freq: float, octaves: int, k: int) -> np.ndarray:
        return _tileable_fbm(u, v, freq, octaves, seed + k)

    def step(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
        t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    def top(x: np.ndarray, share: float) -> float:  # the level that the highest `share` of the surface exceeds
        return float(np.quantile(x[::4, ::4], 1.0 - min(max(share, 0.0), 0.98)))

    patches, fine = noise(3, 4, 1), noise(24, 4, 2)
    chips = 0.55 * patches + 0.75 * noise(9, 5, 3) + 0.22 * fine
    edge = top(chips, 0.30 * wear)
    bare = step(chips, edge, edge + 0.025) if kind != "varnished_wood" else step(chips, edge - 0.06, edge + 0.22)  # varnish wears thin, paint flakes
    halo = step(chips, edge - 0.10, edge + 0.01)
    # Thin scratches in two directions, each only along a part of its length
    cuts = np.zeros_like(u)
    for k, (a, b) in enumerate(((u, v), (v, u))):
        line = _streaks(a, b, 90, 3, seed + 40 + k)
        where = noise(5, 2, 50 + k)
        cuts = np.maximum(cuts, step(line, top(line, 0.02 + 0.03 * wear), top(line, 0.004)) * step(where, top(where, 0.45 * wear), top(where, 0.1 * wear)))
    faded = noise(4, 3, 7)[..., None]
    dirt = step(noise(5, 4, 9), 0.05, 0.45)[..., None] * (0.15 + 0.4 * wear)
    grain = np.zeros_like(u)

    if kind == "painted_steel":
        rust_mix = np.clip(0.5 + 1.3 * noise(18, 5, 11), 0, 1)[..., None]
        under = np.array([0.20, 0.10, 0.06]) * (1 - rust_mix) + np.array([0.47, 0.24, 0.10]) * rust_mix
        under_rough, under_metal = 0.86, 0.15
        light = np.array([0.52, 0.52, 0.50])
        stain, stain_at = np.array([0.42, 0.24, 0.12]), 0.55
    else:
        under, wood_mr, _ = _wood_layers(size, {"light": [0.66, 0.52, 0.36], "dark": [0.42, 0.30, 0.19], "rings": 11.0, "roughness": 0.78, "seed": seed, "grain": params["grain"]})
        under = np.asarray(under, dtype=np.float64)
        if under.max() > 1.5:
            under = under / 255.0
        grain = under @ np.array([0.3, 0.59, 0.11])
        grain = (grain - grain.mean()) / max(float(np.ptp(grain)), 1e-6)
        under_rough, under_metal = 0.80, 0.0
        light = np.array([0.74, 0.62, 0.46])
        stain, stain_at = np.array([0.20, 0.13, 0.08]), 0.25 if kind == "painted_wood" else 0.0
    coat = np.broadcast_to(color, (size, size, 3)) * (1.0 + 0.16 * faded)
    if kind == "varnished_wood":  # the finish is clear, so the grain shows through it
        coat = coat * (1.0 + 0.75 * np.clip(grain, -0.35, 0.5)[..., None])
    coat = coat * (1 - dirt) + coat * np.array([0.55, 0.50, 0.42]) * dirt
    ring = (halo * (1 - bare) * stain_at)[..., None]
    albedo = coat * (1 - ring) + stain * ring
    albedo = albedo * (1 - bare[..., None]) + under * bare[..., None]
    mark = (cuts * (1 - bare) * 0.7)[..., None]
    albedo = albedo * (1 - mark) + light * mark
    r_map = (rough + 0.12 * faded[..., 0] + 0.15 * dirt[..., 0]) * (1 - bare) + under_rough * bare
    height = 0.5 - 0.35 * bare + 0.05 * fine * bare - 0.15 * cuts + 0.08 * grain
    return _to_u8_rgb(albedo), _pack_mr(r_map, under_metal * bare), height_to_normal(height, strength=2.2)


_GENERATORS = {
    "worn": _gen_worn,
    "fabric": _gen_fabric,
    "planks": _gen_planks,
    "wood": _gen_wood,
    "forged_metal": _gen_forged_metal,
    "brushed_metal": _gen_brushed_metal,
    "carbon_fiber": _gen_carbon_fiber,
    "leather": _gen_leather,
    "masonry": _gen_masonry,
    "bark": _gen_bark,
    "foliage": _gen_foliage,
    "terrain_detail": _gen_terrain_detail,
}


@functools.lru_cache(maxsize=64)
def _generate_cached(kind: str, size: int, params_json: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    params = json.loads(params_json)
    gen = _GENERATORS.get(kind)
    if gen is None:
        raise ValueError(f"Unknown procedural material generator '{kind}'. Available: {', '.join(sorted(_GENERATORS))}")
    return gen(size, params)


def synthesize_pbr_maps(
    kind: str,
    params: dict[str, Any] | None = None,
    size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached (albedo_u8, metallic_roughness_u8, normal_u8) uint8 RGB arrays of shape (size, size, 3)."""
    p_json = json.dumps(params or {}, sort_keys=True)
    return _generate_cached(kind, int(size), p_json)


def warm_textures(materials: Iterable[Any]) -> None:
    """Make the textures of many materials at once. NumPy works outside the interpreter lock, so threads help."""
    jobs = {(m.procedural, int(m.texture_size), json.dumps(m.proc_params or {}, sort_keys=True)) for m in materials if m.procedural and m.custom_textures is None}
    if len(jobs) > 1:
        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            list(pool.map(lambda job: _generate_cached(*job), sorted(jobs)[:64]))


def arrays_to_pil(albedo: np.ndarray, mr: np.ndarray, normal: np.ndarray) -> tuple[Image.Image, Image.Image, Image.Image]:
    return (
        Image.fromarray(albedo, mode="RGB"),
        Image.fromarray(mr, mode="RGB"),
        Image.fromarray(normal, mode="RGB"),
    )
