"""Fast vectorized procedural PBR texture synthesis (Albedo, Metallic-Roughness, Tangent Normal)."""

from __future__ import annotations

import functools
import json
from typing import Any

import numpy as np
from PIL import Image

from ..core.noise import fbm2d, perlin2d, worley2d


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
    # Periodic roll gradients so normal maps tile with zero seam!
    dx = (
        np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)
        + 0.5 * (np.roll(np.roll(h, -1, axis=0), -1, axis=1) - np.roll(np.roll(h, -1, axis=0), 1, axis=1))
        + 0.5 * (np.roll(np.roll(h, 1, axis=0), -1, axis=1) - np.roll(np.roll(h, 1, axis=0), 1, axis=1))
    ) * 0.5 * float(strength)
    dy = (
        np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
        + 0.5 * (np.roll(np.roll(h, -1, axis=0), -1, axis=1) - np.roll(np.roll(h, 1, axis=0), -1, axis=1))
        + 0.5 * (np.roll(np.roll(h, -1, axis=0), 1, axis=1) - np.roll(np.roll(h, 1, axis=0), 1, axis=1))
    ) * 0.5 * float(strength)
    nx = -dx
    ny = -dy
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


def _gen_wood(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u, v = _grid(size)
    c1 = np.array(params.get("light", [0.64, 0.45, 0.27]), dtype=np.float64)
    c2 = np.array(params.get("dark", [0.38, 0.23, 0.12]), dtype=np.float64)
    rings = float(params.get("rings", 11.0))
    rough = float(params.get("roughness", 0.56))
    seed = int(params.get("seed", 11))

    warp = _tileable_fbm(u, v, freq=3.5, octaves=4, seed=seed) * 0.22
    fibers = _tileable_fbm(u * 4.0, v * 0.6, freq=8.0, octaves=3, seed=seed + 19) * 0.5 + 0.5
    ring_val = np.sin((u * rings + warp * rings) * 2.0 * np.pi) * 0.5 + 0.5
    ring_sharp = ring_val ** 0.65
    blend = np.clip(0.68 * ring_sharp + 0.32 * fibers, 0.0, 1.0)

    albedo = c2[None, None, :] * (1.0 - blend[..., None]) + c1[None, None, :] * blend[..., None]
    r_map = np.clip(rough + (0.5 - blend) * 0.16, 0.2, 0.95)
    m_map = np.zeros_like(r_map)
    height = 0.65 * fibers + 0.35 * ring_val
    return _to_u8_rgb(albedo), _pack_mr(r_map, m_map), height_to_normal(height, strength=1.8)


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

    streaks = _tileable_fbm(u * 0.5, v * 12.0, freq=5.0, octaves=3, seed=seed) * 0.5 + 0.5
    micro = _tileable_fbm(u, v, freq=12.0, octaves=2, seed=seed + 7) * 0.5 + 0.5
    albedo = np.clip(base[None, None, :] * (0.90 + 0.18 * streaks[..., None]), 0.0, 1.0)
    r_map = np.clip(rough + (0.5 - streaks) * 0.12, 0.08, 0.75)
    m_map = np.full_like(r_map, metallic)
    height = 0.75 * streaks + 0.25 * micro
    return _to_u8_rgb(albedo), _pack_mr(r_map, m_map), height_to_normal(height, strength=1.4)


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
    return _to_u8_rgb(albedo), _pack_mr(r_map, m_map), height_to_normal(weave_h, strength=2.6)


def _gen_leather(size: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u, v = _grid(size)
    base = np.array(params.get("base", [0.18, 0.12, 0.09]), dtype=np.float64)
    seam_col = np.array(params.get("seam", [0.09, 0.06, 0.04]), dtype=np.float64)
    rough = float(params.get("roughness", 0.62))
    wrap_seams = bool(params.get("wrap_seams", False))
    seed = int(params.get("seed", 47))

    f1, edge = worley2d(u * 28.0, v * 28.0, seed=seed, period=28)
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
    return _to_u8_rgb(albedo), _pack_mr(r_map, m_map), height_to_normal(height, strength=2.4)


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


_GENERATORS = {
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


def arrays_to_pil(albedo: np.ndarray, mr: np.ndarray, normal: np.ndarray) -> tuple[Image.Image, Image.Image, Image.Image]:
    return (
        Image.fromarray(albedo, mode="RGB"),
        Image.fromarray(mr, mode="RGB"),
        Image.fromarray(normal, mode="RGB"),
    )
