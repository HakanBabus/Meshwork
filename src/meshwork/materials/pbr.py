"""Rich PBR material definitions and concise one-line agent material presets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from .procedural import arrays_to_pil, synthesize_pbr_maps


def _check_color(name: str, color: Any) -> None:
    if not all(0.0 <= float(c) <= 1.0 for c in color):
        raise ValueError(f"Material '{name}': colours run from 0 to 1, got {tuple(color)}. Divide 0-255 values by 255.")


def _preset(table: dict[str, Any], kind: str, what: str) -> Any:
    if kind not in table:
        raise ValueError(f"Unknown {what} '{kind}'. Use one of: {', '.join(table)}.")
    return table[kind]


@dataclass
class Material:
    """Physically Based Rendering (glTF 2.0 Metallic-Roughness) material with optional procedural textures."""

    name: str
    base_color: tuple[float, float, float, float] = (0.78, 0.78, 0.78, 1.0)
    metallic: float = 0.0
    roughness: float = 0.5
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    alpha_mode: str = "OPAQUE"  # "OPAQUE" | "BLEND"
    double_sided: bool = False
    use_vertex_colors: bool = False
    procedural: str | None = None
    proc_params: dict[str, Any] = field(default_factory=dict)
    texture_size: int = 384
    normal_strength: float = 1.0
    uv_tiling: tuple[float, float] = (1.0, 1.0)
    custom_textures: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    transmission: float = 0.0  # 1.0 = clear glass (KHR_materials_transmission)
    ior: float = 1.5
    clearcoat: float = 0.0  # lacquer layer over the base (KHR_materials_clearcoat)
    clearcoat_roughness: float = 0.05
    emissive_strength: float = 1.0  # KHR_materials_emissive_strength

    def __post_init__(self) -> None:
        _check_color(self.name, self.base_color)

    def get_texture_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if self.custom_textures is not None:
            return self.custom_textures
        if self.procedural is None:
            return None
        return synthesize_pbr_maps(self.procedural, self.proc_params, size=self.texture_size)

    def get_pil_textures(self) -> tuple[Image.Image, Image.Image, Image.Image] | None:
        arrs = self.get_texture_arrays()
        if arrs is None:
            return None
        return arrays_to_pil(*arrs)


# ---------------------------------------------------------------------------
# Agent-Friendly High-Fidelity Material Presets (~3-5 tokens per material!)
# ---------------------------------------------------------------------------

def mat_solid(
    name: str = "solid",
    color: tuple[float, float, float] | tuple[float, float, float, float] = (0.75, 0.75, 0.75),
    metallic: float = 0.0,
    roughness: float = 0.5,
    alpha: float = 1.0,
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0),
    double_sided: bool = False,
) -> Material:
    rgba = (color[0], color[1], color[2], color[3]) if len(color) == 4 else (color[0], color[1], color[2], float(alpha))
    am = "BLEND" if rgba[3] < 0.99 else "OPAQUE"
    return Material(
        name=name,
        base_color=rgba,
        metallic=float(metallic),
        roughness=float(roughness),
        emissive=emissive,
        alpha_mode=am,
        double_sided=double_sided,
    )


WOODS = {  # light grain, dark grain, roughness
    "ash": ([0.72, 0.56, 0.36], [0.46, 0.31, 0.17], 0.54),
    "oak": ([0.62, 0.43, 0.25], [0.35, 0.21, 0.11], 0.58),
    "walnut": ([0.40, 0.26, 0.16], [0.20, 0.12, 0.07], 0.48),
    "pine": ([0.78, 0.62, 0.40], [0.56, 0.40, 0.22], 0.62),
    "dark_timber": ([0.29, 0.20, 0.13], [0.14, 0.09, 0.06], 0.72),
}


def mat_planks(species: str = "oak", board_width: float = 0.16, roughness: float = 0.42, seed: int = 11) -> Material:
    """Timber floorboards at real size, running along Z on a floor. One texture tile holds eight boards."""
    light, dark, _ = _preset(WOODS, species, "wood")
    return Material(
        name=f"planks_{species}",
        base_color=(1.0, 1.0, 1.0, 1.0),
        roughness=float(roughness),
        procedural="planks",
        texture_size=1536,
        proc_params={"light": light, "dark": dark, "boards": 8, "roughness": float(roughness), "seed": seed},
        uv_tiling=(1.0 / (8.0 * board_width), 0.4 / (8.0 * board_width)),  # boards ten times longer than wide
    )


def mat_fabric(
    kind: str = "linen",
    color: tuple[float, float, float] = (0.66, 0.60, 0.51),
    tiling: tuple[float, float] = (4.0, 4.0),
    seed: int = 5,
) -> Material:
    """Cloth with a real weave: `linen`, `canvas`, `boucle`, `knit`, or `velvet`. Tiling counts repeats per metre."""
    if kind not in ("linen", "canvas", "boucle", "knit", "velvet"):
        raise ValueError(f"Unknown fabric '{kind}'. Use linen, canvas, boucle, knit, or velvet.")
    _check_color(kind, color)
    return Material(
        name=f"{kind}_{'_'.join(str(round(c * 100)) for c in color)}",
        base_color=(1.0, 1.0, 1.0, 1.0),
        roughness=0.72 if kind == "velvet" else 0.93,
        procedural="fabric",
        texture_size=512,
        proc_params={"base": [float(c) for c in color], "kind": kind, "seed": seed},
        uv_tiling=tiling,
    )


def mat_wood(
    species: str = "ash",
    roughness: float | None = None,
    rings: float = 11.0,
    tiling: tuple[float, float] = (2.0, 2.0),
    seed: int = 11,
    grain: str = "y",
) -> Material:
    """Timber. The grain runs upright on standing faces and along Z on top; `grain="x"` turns it along X on both."""
    if grain not in ("x", "y"):
        raise ValueError(f"grain is 'x' or 'y', got '{grain}'.")
    light, dark, def_r = _preset(WOODS, species, "wood")
    r = def_r if roughness is None else float(roughness)
    return Material(
        name=f"wood_{species}" + ("_x" if grain == "x" else ""),
        base_color=(1.0, 1.0, 1.0, 1.0),
        metallic=0.0,
        roughness=r,
        procedural="wood",
        texture_size=768,
        proc_params={"light": light, "dark": dark, "rings": rings, "roughness": r, "seed": seed, **({"grain": "x"} if grain == "x" else {})},
        uv_tiling=tiling,
    )


def mat_forged_steel(
    name: str = "forged_steel",
    base: tuple[float, float, float] = (0.24, 0.26, 0.29),
    highlight: tuple[float, float, float] = (0.60, 0.63, 0.68),
    hammered: float = 0.8,
    roughness: float = 0.34,
    tiling: tuple[float, float] = (3.0, 3.0),
    seed: int = 23,
) -> Material:
    return Material(
        name=name,
        base_color=(1.0, 1.0, 1.0, 1.0),
        metallic=0.92,
        roughness=roughness,
        procedural="forged_metal",
        proc_params={
            "base": list(base),
            "highlight": list(highlight),
            "hammered": hammered,
            "roughness": roughness,
            "metallic": 0.92,
            "seed": seed,
        },
        uv_tiling=tiling,
    )


def mat_metal(
    kind: str = "steel",
    roughness: float | None = None,
    tiling: tuple[float, float] = (2.0, 2.0),
    seed: int = 37,
) -> Material:
    presets = {
        "steel": ([0.72, 0.75, 0.79], 0.94, 0.24),
        "iron": ([0.36, 0.37, 0.39], 0.88, 0.42),
        "titanium": ([0.62, 0.60, 0.58], 0.92, 0.28),
        "aluminum": ([0.84, 0.86, 0.88], 0.92, 0.22),
        "chrome": ([0.92, 0.93, 0.95], 0.98, 0.08),
        "gold": ([0.95, 0.76, 0.32], 0.96, 0.20),
        "brass": ([0.82, 0.65, 0.28], 0.92, 0.28),
        "copper": ([0.88, 0.52, 0.36], 0.94, 0.24),
    }
    base, met, def_r = _preset(presets, kind, "metal")
    r = def_r if roughness is None else float(roughness)
    return Material(
        name=f"metal_{kind}",
        base_color=(1.0, 1.0, 1.0, 1.0),
        metallic=met,
        roughness=r,
        procedural="brushed_metal",
        texture_size=768,
        proc_params={"base": base, "metallic": met, "roughness": r, "seed": seed},
        uv_tiling=tiling,
    )


def mat_carbon_fiber(
    name: str = "carbon_fiber",
    dark: tuple[float, float, float] = (0.06, 0.07, 0.085),
    light: tuple[float, float, float] = (0.20, 0.22, 0.26),
    cells: float = 24.0,
    roughness: float = 0.24,
    tiling: tuple[float, float] = (4.0, 4.0),
) -> Material:
    return Material(
        name=name,
        base_color=(1.0, 1.0, 1.0, 1.0),
        metallic=0.18,
        roughness=roughness,
        clearcoat=1.0,
        clearcoat_roughness=0.03,
        procedural="carbon_fiber",
        texture_size=768,
        proc_params={"dark": list(dark), "light": list(light), "cells": cells, "roughness": roughness},
        uv_tiling=tiling,
    )


def mat_leather(
    color: str | tuple[float, float, float] = "brown",
    wrap_seams: bool = True,
    roughness: float = 0.58,
    tiling: tuple[float, float] = (2.0, 2.0),
    seed: int = 47,
) -> Material:
    colors = {
        "brown": ([0.28, 0.16, 0.09], [0.12, 0.07, 0.04]),
        "tan": ([0.52, 0.34, 0.19], [0.28, 0.16, 0.08]),
        "black": ([0.11, 0.11, 0.12], [0.05, 0.05, 0.06]),
        "white": ([0.86, 0.85, 0.82], [0.62, 0.60, 0.57]),
        "navy": ([0.11, 0.16, 0.28], [0.05, 0.08, 0.15]),
    }
    if isinstance(color, str):
        base, seam = _preset(colors, color, "leather")
        name = f"leather_{color}"
    else:
        _check_color("leather", color)
        base = list(color)
        seam = [c * 0.45 for c in base]
        name = "leather_custom"
    return Material(
        name=name,
        base_color=(1.0, 1.0, 1.0, 1.0),
        metallic=0.0,
        roughness=roughness,
        procedural="leather",
        texture_size=768,
        proc_params={"base": base, "seam": seam, "wrap_seams": wrap_seams, "roughness": roughness, "seed": seed},
        uv_tiling=tiling,
    )


def mat_stone(
    kind: str = "granite",
    tiling: tuple[float, float] = (2.0, 2.0),
    seed: int = 61,
) -> Material:
    presets = {
        "granite": ("stone", [0.47, 0.46, 0.44], [0.27, 0.26, 0.24], 4, 8, 0.84),
        "rock": ("rock", [0.48, 0.47, 0.44], [0.24, 0.24, 0.23], 6, 6, 0.88),
        "cobble": ("cobble", [0.49, 0.47, 0.43], [0.25, 0.24, 0.21], 8, 8, 0.82),
        "brick": ("brick", [0.58, 0.27, 0.20], [0.68, 0.65, 0.60], 5, 10, 0.82),
        "slate_roof": ("shingle", [0.25, 0.28, 0.33], [0.13, 0.15, 0.18], 7, 12, 0.72),
        "terracotta_roof": ("shingle", [0.64, 0.29, 0.18], [0.34, 0.15, 0.09], 7, 12, 0.76),
        "plaster": ("plaster", [0.84, 0.80, 0.72], [0.65, 0.60, 0.54], 4, 4, 0.88),
    }
    style, st, mo, cols, rows, r = _preset(presets, kind, "stone")
    return Material(
        name=f"stone_{kind}",
        base_color=(1.0, 1.0, 1.0, 1.0),
        metallic=0.0,
        roughness=r,
        procedural="masonry",
        proc_params={"style": style, "stone": st, "mortar": mo, "cols": cols, "rows": rows, "roughness": r, "seed": seed},
        uv_tiling=tiling,
    )


def mat_bark(tiling: tuple[float, float] = (2.0, 2.0), seed: int = 73) -> Material:
    return Material(
        name="bark",
        base_color=(1.0, 1.0, 1.0, 1.0),
        metallic=0.0,
        roughness=0.88,
        procedural="bark",
        proc_params={"seed": seed},
        uv_tiling=tiling,
    )


def mat_foliage(kind: str = "pine", tiling: tuple[float, float] = (2.0, 2.0), seed: int = 89) -> Material:
    palettes = {
        "pine": ([0.11, 0.27, 0.12], [0.20, 0.40, 0.17]),
        "oak": ([0.18, 0.36, 0.13], [0.31, 0.52, 0.18]),
        "autumn": ([0.58, 0.26, 0.09], [0.80, 0.50, 0.14]),
    }
    base, tip = _preset(palettes, kind, "foliage")
    return Material(
        name=f"foliage_{kind}",
        base_color=(1.0, 1.0, 1.0, 1.0),
        metallic=0.0,
        roughness=0.72,
        procedural="foliage",
        proc_params={"base": base, "tip": tip, "seed": seed},
        uv_tiling=tiling,
    )


def mat_terrain_biome(tiling: tuple[float, float] = (14.0, 14.0), seed: int = 97) -> Material:
    """Terrain material combining biome vertex colors with tiled micro-detail & normal relief."""
    return Material(
        name="terrain_biome",
        base_color=(1.0, 1.0, 1.0, 1.0),
        metallic=0.0,
        roughness=0.86,
        use_vertex_colors=True,
        procedural="terrain_detail",
        proc_params={"seed": seed},
        uv_tiling=tiling,
    )


def mat_water(color: tuple[float, float, float] = (0.11, 0.36, 0.48), alpha: float = 0.78) -> Material:
    return Material(
        name="water",
        base_color=(color[0], color[1], color[2], float(alpha)),
        metallic=0.05,
        roughness=0.08,
        alpha_mode="BLEND",
        double_sided=True,
    )


def mat_paint(
    name: str = "paint",
    color: tuple[float, float, float] = (0.85, 0.16, 0.14),
    roughness: float = 0.22,
    metallic: float = 0.12,
) -> Material:
    """Automotive paint: a satin colour coat under a clear lacquer."""
    mat = mat_solid(name=name, color=color, metallic=metallic, roughness=max(float(roughness), 0.3))
    mat.clearcoat = 1.0
    mat.clearcoat_roughness = min(float(roughness) * 0.2, 0.3)
    return mat


def mat_worn(
    kind: str = "painted_steel",
    color: tuple[float, float, float] = (0.24, 0.37, 0.30),
    wear: float = 0.4,
    roughness: float = 0.5,
    tiling: tuple[float, float] = (1.0, 1.0),
    seed: int = 7,
    grain: str = "y",
) -> Material:
    """An old, used finish: `painted_steel` (chips down to rust), `painted_wood`, or `varnished_wood`. `wear` runs from 0 to 1."""
    if kind not in ("painted_steel", "painted_wood", "varnished_wood"):
        raise ValueError(f"Unknown worn finish '{kind}'. Use painted_steel, painted_wood, or varnished_wood.")
    _check_color(kind, color)
    if grain not in ("x", "y"):
        raise ValueError(f"grain is 'x' or 'y', got '{grain}'.")
    if not 0.0 <= wear <= 1.0:
        raise ValueError(f"wear runs from 0 (almost new) to 1 (ruined), got {wear}.")
    return Material(
        name=f"worn_{kind}_{'_'.join(str(round(c * 100)) for c in color)}_{round(wear * 100)}_{seed}{grain}",
        base_color=(1.0, 1.0, 1.0, 1.0),
        roughness=float(roughness),
        procedural="worn",
        texture_size=1024,
        proc_params={"kind": kind, "color": [float(c) for c in color], "wear": float(wear), "roughness": float(roughness), "seed": seed, "grain": grain},
        uv_tiling=tiling,
    )


def mat_rubber(color: tuple[float, float, float] = (0.10, 0.10, 0.11)) -> Material:
    return mat_solid(name="rubber", color=color, metallic=0.0, roughness=0.78)


def mat_string(color: tuple[float, float, float] = (0.88, 0.90, 0.38)) -> Material:
    """Synthetic gut / poly tennis string."""
    return mat_solid(name="string", color=color, metallic=0.04, roughness=0.32)


def mat_glass(
    color: tuple[float, float, float] = (0.94, 0.975, 0.97),
    alpha: float = 0.42,
    roughness: float = 0.02,
    ior: float = 1.5,
) -> Material:
    """Refractive glass. `alpha` only affects the raster preview; `photo` renders refract through closed solids."""
    mat = mat_solid(name="glass", color=color, metallic=0.0, roughness=roughness, alpha=alpha, double_sided=True)
    mat.transmission = 1.0
    mat.ior = float(ior)
    return mat


def mat_ceramic(color: tuple[float, float, float] = (0.86, 0.85, 0.82), roughness: float = 0.45, name: str = "ceramic") -> Material:
    """Glazed ceramic or gloss plastic: matte body under a sharp glaze."""
    mat = mat_solid(name=name, color=color, roughness=roughness)
    mat.clearcoat = 1.0
    mat.clearcoat_roughness = 0.04
    return mat


def mat_emissive(
    name: str = "emissive",
    color: tuple[float, float, float] = (1.0, 0.75, 0.30),
    strength: float = 1.0,
) -> Material:
    em = (color[0] * strength, color[1] * strength, color[2] * strength)
    return Material(name=name, base_color=(min(color[0], 1.0), min(color[1], 1.0), min(color[2], 1.0), 1.0), metallic=0.0, roughness=0.25, emissive=em)


def mat_from_textures(
    name: str,
    albedo_rgb: np.ndarray,
    mr_rgb: np.ndarray | None = None,
    normal_rgb: np.ndarray | None = None,
    metallic: float = 0.0,
    roughness: float = 0.65,
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0),
    tiling: tuple[float, float] = (1.0, 1.0),
    double_sided: bool = False,
) -> Material:
    """Create a PBR Material backed by custom high-res uint8 RGB arrays (e.g. from TextureCanvas)."""
    alb = np.ascontiguousarray(albedo_rgb, dtype=np.uint8)
    h, w, _ = alb.shape
    if mr_rgb is None:
        mr = np.zeros((h, w, 3), dtype=np.uint8)
        mr[..., 0] = 255
        mr[..., 1] = int(np.clip(roughness, 0.04, 1.0) * 255)
        mr[..., 2] = int(np.clip(metallic, 0.0, 1.0) * 255)
    else:
        mr = np.ascontiguousarray(mr_rgb, dtype=np.uint8)
    if normal_rgb is None:
        nor = np.zeros((h, w, 3), dtype=np.uint8)
        nor[..., 0] = 128
        nor[..., 1] = 128
        nor[..., 2] = 255
    else:
        nor = np.ascontiguousarray(normal_rgb, dtype=np.uint8)
    return Material(
        name=name,
        base_color=(1.0, 1.0, 1.0, 1.0),
        metallic=float(metallic),
        roughness=float(roughness),
        emissive=emissive,
        double_sided=double_sided,
        uv_tiling=tiling,
        custom_textures=(alb, mr, nor),
    )
