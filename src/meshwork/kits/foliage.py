"""Trees, bushes, grass, and rocks. Every leaf is a closed solid, so the results stay watertight."""

from __future__ import annotations

import math

import numpy as np

from ..core.curves import Curve3D
from ..core.mesh import MeshData
from ..core.profiles import Profile2D
from ..geometry.generators import sweep, tube_along_curve
from ..geometry.modifiers import displace
from ..geometry.primitives import sphere
from ..materials.pbr import Material, mat_bark, mat_stone

Pieces = list[tuple[str, MeshData, Material]]

# Shaded and sunlit leaf colours.
LEAF_COLORS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "summer": ((0.21, 0.33, 0.12), (0.56, 0.70, 0.25)),
    "autumn": ((0.52, 0.20, 0.08), (0.95, 0.60, 0.17)),
    "blossom": ((0.78, 0.45, 0.54), (1.00, 0.86, 0.90)),
    "pine": ((0.13, 0.25, 0.17), (0.36, 0.51, 0.29)),
    "grass": ((0.24, 0.36, 0.12), (0.60, 0.70, 0.29)),
}


def mat_leaves(name: str = "leaves") -> Material:
    """Leaf material that takes its colour from each leaf."""
    return Material(name=name, base_color=(1.0, 1.0, 1.0, 1.0), roughness=0.62, use_vertex_colors=True)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _leaves(base: np.ndarray, direction: np.ndarray, up: np.ndarray, length: np.ndarray, width: np.ndarray, light: np.ndarray, colors: str, rng: np.random.Generator) -> MeshData:
    """One folded leaf per row: a thin tetrahedron with the midrib below and the two edges above."""
    d = _unit(direction)
    side = _unit(np.cross(d, up) + 1e-9)
    n = np.cross(side, d)
    length, width = length[:, None], width[:, None]
    middle = base + d * length * 0.42 + n * width * 0.22
    tip = base + d * length - n * length * 0.08
    verts = np.stack([base, tip, middle - side * width * 0.5, middle + side * width * 0.5], axis=1)
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    a, b, c, e = verts[0]
    if np.dot(np.cross(b - a, c - a), e - a) > 0:  # face away from the fourth corner
        faces = faces[:, ::-1]
    dark, bright = (np.array(x) for x in LEAF_COLORS[colors])
    t = np.clip(light + rng.normal(0.0, 0.13, len(base)), 0.0, 1.0)[:, None]
    rgb = np.clip((dark + (bright - dark) * t) * rng.uniform(0.82, 1.18, (len(base), 1)), 0.0, 1.0)
    rgba = np.hstack([rgb, np.ones((len(base), 1))])
    index = (faces[None] + 4 * np.arange(len(base))[:, None, None]).reshape(-1, 3)
    return MeshData(verts.reshape(-1, 3), index, crease_angle=30.0, vertex_colors=np.repeat(rgba, 4, axis=0))


def _trunk(points: list, radius: float, taper: float, flare: float, seed: int) -> tuple[MeshData, Curve3D]:
    curve = Curve3D.catmull_rom(points, samples=18)
    mesh = sweep(Profile2D.circle(1.0, segments=12), curve, scale_fn=lambda t: radius * (1.0 - taper * t + flare * math.exp(-t / 0.08)), samples=18, crease_angle=60.0)
    return displace(mesh, strength=radius * 0.14, scale=3.0, kind="bark", seed=seed), curve


def procedural_pine_tree(
    height: float = 6.8,
    crown_radius: float = 1.85,
    seed: int = 42,
    m_bark: Material | None = None,
    m_foliage: Material | None = None,
    detail: float = 1.0,
) -> Pieces:
    """Spruce with drooping boughs and needle sprays. `detail` scales the triangle count (1.0 is about 36,000)."""
    rng = np.random.default_rng(int(seed))
    sx, sz = rng.uniform(-0.10, 0.10, 2)
    r_base = height * 0.026
    trunk, curve = _trunk([(0, 0, 0), (sx * 0.4, height * 0.28, sz * 0.4), (sx, height * 0.62, sz * 0.7), (sx * 0.5, height * 0.97, sz * 0.3)], r_base, 0.93, 0.7, seed)
    wood, rows = [trunk], []
    whorls = 15
    sprays = max(int(round(9 * math.sqrt(detail))), 3)
    needles = max(int(round(4 * math.sqrt(detail))), 1)
    for w in range(whorls):
        frac = w / (whorls - 1)
        origin = curve.point_at(0.13 + 0.80 * frac)
        reach = crown_radius * ((1.0 - 0.93 * frac) ** 0.85)
        count = 8 if frac < 0.5 else 6
        for b in range(count):
            ang = w * 0.75 + b * 2.0 * math.pi / count + rng.uniform(-0.2, 0.2)
            out = np.array([math.cos(ang), 0.0, math.sin(ang)])
            size = reach * rng.uniform(0.80, 1.14)
            drop = size * (0.42 - 0.62 * frac)  # low boughs hang, top boughs rise
            drop = min(drop, origin[1] - height * 0.035)  # keep the lowest boughs off the ground
            tip = origin + out * size - [0.0, drop, 0.0]
            bough = Curve3D.bezier([origin, origin + out * size * 0.5 - [0.0, drop * 0.25, 0.0], tip], samples=5)
            if detail >= 0.4:
                wood.append(tube_along_curve(bough, radius=max(r_base * 0.24 * (1 - 0.6 * frac), 0.008), radius_end=0.004, segments=4, samples=4))
            across = np.array([-out[2], 0.0, out[0]])
            for t in np.linspace(0.10, 1.0, sprays):
                p = bough.point_at(float(t))
                twig = size * 0.50 * (1.0 - 0.60 * t) + 0.10
                for s in (-1.0, 1.0):
                    for k in range(needles):
                        spread = rng.uniform(0.35, 1.15)
                        rows.append([*p, *(out * (1.25 - spread * 0.55) + across * s * spread + [0.0, rng.uniform(-0.50, 0.12) - 0.10 * k, 0.0]), twig * rng.uniform(0.7, 1.1), t])
            rows.append([*tip, *(out + [0.0, -0.15, 0.0]), size * 0.22 + 0.08, 1.0])
    top = curve.point_at(1.0)
    for k in range(14):
        a = k * 2.4
        rows.append([*(top - [0.0, 0.05 * k * height / 7, 0.0]), math.cos(a) * 0.55, 0.9, math.sin(a) * 0.55, crown_radius * 0.17, 0.9])
    rows.append([*(top - [0.0, 0.05, 0.0]), 0.0, 1.0, 0.02, height * 0.055, 1.0])
    r = np.array(rows)
    width = np.clip(r[:, 6] * 0.21, 0.025, 0.14) / max(detail, 0.25) ** 0.25
    needles_mesh = _leaves(r[:, :3], r[:, 3:6], np.tile([0.0, 1.0, 0.03], (len(r), 1)), r[:, 6], width, 0.10 + 0.75 * r[:, 7] ** 1.5, "pine", rng)
    return [("trunk", MeshData.combine(wood), m_bark or mat_bark(seed=seed)), ("foliage", needles_mesh, m_foliage or mat_leaves("needles"))]


def procedural_oak_tree(
    height: float = 7.2,
    canopy_radius: float = 2.9,
    seed: int = 77,
    m_bark: Material | None = None,
    m_foliage: Material | None = None,
    detail: float = 1.0,
    season: str = "summer",
) -> Pieces:
    """Broadleaf tree with forked limbs. `season` is `summer`, `autumn`, or `blossom`; `detail` 1.0 is about 24,000 triangles."""
    rng = np.random.default_rng(int(seed))
    r0 = height * 0.040
    trunk_h = height * 0.40
    trunk, curve = _trunk([(0, 0, 0), (0.12, trunk_h * 0.45, -0.08), (-0.05, trunk_h, 0.05), (0.02, height * 0.66, 0.0)], r0, 0.72, 0.8, seed)
    wood = [trunk]
    crown_y = height - canopy_radius * 0.78
    center = np.array([0.0, crown_y, 0.0])
    scale = np.array([canopy_radius, canopy_radius * 0.78, canopy_radius])
    tips, inner = [], []
    limbs = 7
    for i in range(limbs):
        ang = i * 2.0 * math.pi / limbs + rng.uniform(-0.25, 0.25)
        start = curve.point_at(float(rng.uniform(0.52, 0.80)))
        lift = rng.uniform(-0.25, 0.55)
        elbow = center + scale * [math.cos(ang) * 0.56, lift, math.sin(ang) * 0.56]
        limb = Curve3D.bezier([start, start + (elbow - start) * [0.55, 0.25, 0.55], elbow], samples=8)
        wood.append(tube_along_curve(limb, radius=r0 * 0.42, radius_end=r0 * 0.17, segments=7, samples=8))
        for _ in range(7):
            v = _unit(np.array([math.cos(ang), 0.0, math.sin(ang)]) * rng.uniform(0.4, 1.0) + rng.normal(0.0, 0.62, 3) + [0.0, 0.25, 0.0])
            v[1] = max(v[1], -0.42)
            tip = center + scale * v * rng.uniform(0.66, 0.90)
            fork = limb.point_at(float(rng.uniform(0.45, 1.0)))
            if detail >= 0.4:
                bend = (fork + tip) * 0.5 + rng.normal(0.0, 0.10, 3) * canopy_radius * 0.5
                wood.append(tube_along_curve(Curve3D.bezier([fork, bend, tip], samples=5), radius=r0 * 0.14, radius_end=r0 * 0.04, segments=5, samples=5))
            tips.append(tip)
            inner.append((fork + tip) * 0.5)
    for v in _unit(rng.normal(0.0, 1.0, (9, 3)) * [0.6, 0.0, 0.6] + [0.0, 1.0, 0.0]):
        tips.append(center + scale * v * 0.80)
    tips_a = np.array(tips + inner[::2])
    per = max(int(round(64 * detail)), 6)
    cluster = np.repeat(np.arange(len(tips_a)), per)
    offset = _unit(rng.normal(0.0, 1.0, (len(cluster), 3))) * (rng.uniform(0.0, 1.0, (len(cluster), 1)) ** 0.45)
    spread = canopy_radius * rng.uniform(0.17, 0.27, len(tips_a))
    p = tips_a[cluster] + offset * spread[cluster][:, None] * [1.15, 0.78, 1.15]
    rel = (p - center) / scale
    depth = np.linalg.norm(rel, axis=1)
    direction = _unit(rel) * 0.55 + offset * 0.8 + rng.normal(0.0, 0.40, p.shape) - [0.0, 0.22, 0.0]
    up = _unit(rel) * 0.9 + [0.0, 0.8, 0.0] + rng.normal(0.0, 0.25, p.shape)
    length = canopy_radius * 0.074 * rng.uniform(0.75, 1.25, len(p)) / math.sqrt(max(detail, 0.1))
    light = 0.10 + 0.42 * np.clip(depth - 0.35, 0.0, 0.7) / 0.7 + 0.26 * np.clip(rel[:, 1], -0.3, 1.0) + 0.16 * offset[:, 1]
    leaves = _leaves(p, direction, up, length, length * 0.56, light, season, rng)
    return [("trunk", MeshData.combine(wood), m_bark or mat_bark(seed=seed)), ("foliage", leaves, m_foliage or mat_leaves())]


def procedural_bush(radius: float = 0.6, seed: int = 5, season: str = "summer", detail: float = 1.0) -> Pieces:
    """Leafy shrub that sits on the ground."""
    rng = np.random.default_rng(int(seed))
    stems = []
    for i in range(7):
        a = i * 0.9 + rng.uniform(-0.2, 0.2)
        end = radius * np.array([math.cos(a) * 0.6, 0.75, math.sin(a) * 0.6])
        stems.append(tube_along_curve(Curve3D.bezier([(0, -0.02, 0), end * [0.3, 0.6, 0.3], end], samples=5), radius=radius * 0.030, radius_end=radius * 0.010, segments=5, samples=5))
    n = max(int(900 * detail), 40)
    v = _unit(rng.normal(0.0, 1.0, (n, 3)))
    v[:, 1] = np.abs(v[:, 1])
    lump = 1.0 + 0.16 * np.sin(v @ np.array([5.1, 3.7, 1.9]) + seed) + 0.12 * np.sin(v @ np.array([-3.3, 4.9, 6.1]))
    depth = rng.uniform(0.35, 1.0, n) ** 0.4
    p = v * (radius * 0.86 * depth * lump)[:, None] * [1.0, 0.95, 1.0] + [0.0, radius * 0.08, 0.0]
    length = radius * 0.19 * rng.uniform(0.7, 1.25, n) / math.sqrt(max(detail, 0.1))
    leaves = _leaves(p, v + rng.normal(0.0, 0.45, p.shape), v + [0.0, 0.7, 0.0], length, length * 0.55, 0.05 + 0.5 * depth ** 3 + 0.3 * v[:, 1], season, rng)
    return [("stems", MeshData.combine(stems), mat_bark(seed=seed)), ("foliage", leaves, mat_leaves())]


def grass_tuft(radius: float = 0.16, height: float = 0.32, blades: int = 40, seed: int = 9) -> Pieces:
    """Clump of grass blades. Scatter many copies with `add_instances` or `scatter_on_terrain`."""
    rng = np.random.default_rng(int(seed))
    a, r = rng.uniform(0, 2 * np.pi, blades), radius * np.sqrt(rng.uniform(0, 1, blades))
    out = np.stack([np.cos(a), np.zeros(blades), np.sin(a)], axis=1)
    direction = out * rng.uniform(0.1, 0.6, (blades, 1)) + [0.0, 1.0, 0.0] + rng.normal(0.0, 0.08, (blades, 3)) * [1, 0, 1]
    length = height * rng.uniform(0.55, 1.1, blades)
    mesh = _leaves(out * r[:, None] - [0.0, 0.01, 0.0], direction, out + rng.normal(0.0, 0.4, out.shape), length, height * 0.055 * rng.uniform(0.8, 1.3, blades), rng.uniform(0.15, 0.85, blades), "grass", rng)
    return [("blades", mesh, mat_leaves("grass"))]


def procedural_rock(size: float = 1.0, seed: int = 3, material: Material | None = None, detail: int = 3) -> Pieces:
    """Weathered boulder about `size` metres wide, with split faces. It rests on Y = 0."""
    rng = np.random.default_rng(int(seed))
    mesh = sphere(0.5, subdivisions=detail)
    v = mesh.vertices * [1.0, rng.uniform(0.62, 0.85), rng.uniform(0.75, 1.0)]
    for n in _unit(rng.normal(0.0, 1.0, (13, 3))):  # push everything past a random plane back onto it
        over = v @ n - rng.uniform(0.27, 0.40)
        v = v - np.maximum(over, 0.0)[:, None] * n * 0.97
    mesh = displace(MeshData(v, mesh.faces, crease_angle=32.0), strength=0.025, scale=3.5, kind="fbm", seed=seed)
    lo = mesh.vertices.min(axis=0)
    mesh.vertices = (mesh.vertices - [0.0, lo[1] + 0.04, 0.0]) * float(size)
    return [("rock", mesh.with_uv("box"), material or mat_stone("rock", tiling=(1.0, 1.0), seed=seed))]
