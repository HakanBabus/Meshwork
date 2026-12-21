"""Realistic multi-branch procedural trees & organic natural assets (no crude cones or flat pancakes!)."""

from __future__ import annotations

import math

import numpy as np

from ..core.curves import Curve3D
from ..core.mesh import MeshData
from ..core.profiles import Profile2D
from ..geometry.generators import sweep, tube_along_curve
from ..geometry.modifiers import displace
from ..geometry.primitives import cone, sphere
from ..materials.pbr import Material, mat_bark, mat_foliage


def procedural_pine_tree(
    height: float = 6.8,
    crown_radius: float = 1.85,
    seed: int = 42,
    m_bark: Material | None = None,
    m_foliage: Material | None = None,
) -> list[tuple[str, MeshData, Material]]:
    """High-detail multi-branch alpine spruce/pine tree: flared bark trunk, drooping wooden boughs, dense overlapping organic needle clusters!"""
    rng = np.random.default_rng(int(seed))
    mb = m_bark or mat_bark(seed=seed)
    mf = m_foliage or mat_foliage("pine", seed=seed + 7)

    # 1. Curved organic trunk with flared root buttress & natural taper
    sway_x = float(rng.uniform(-0.10, 0.10))
    sway_z = float(rng.uniform(-0.10, 0.10))
    trunk_curve = Curve3D.catmull_rom(
        [
            (0.0, 0.0, 0.0),
            (sway_x * 0.4, height * 0.28, sway_z * 0.4),
            (sway_x, height * 0.62, sway_z * 0.7),
            (sway_x * 0.5, height * 0.96, sway_z * 0.3),
        ],
        samples=18,
    )
    r_base = height * 0.044

    def trunk_scale(t: float) -> float:
        flare = 0.48 * math.exp(-t / 0.09)
        return r_base * (1.0 - 0.90 * t + flare)

    trunk_mesh = sweep(Profile2D.circle(1.0, segments=10), trunk_curve, scale_fn=trunk_scale, samples=18, crease_angle=60.0)
    trunk_mesh = displace(trunk_mesh, strength=r_base * 0.14, scale=3.2, kind="bark", seed=seed)

    # 2. 9 dense staggered drooping branch whorls + sculpted angled spruce bough fronds
    wood_parts = [trunk_mesh]
    foliage_parts: list[MeshData] = []
    n_whorls = 9
    for wi in range(n_whorls):
        t = 0.18 + (wi / max(n_whorls - 1, 1)) * 0.72
        origin = trunk_curve.point_at(t)
        frac_up = (t - 0.16) / 0.78
        whorl_r = crown_radius * ((1.0 - 0.84 * frac_up) ** 0.92)
        n_branches = 7 if wi < 4 else (6 if wi < 7 else 5)
        base_ang = wi * 0.68 + float(rng.uniform(0.0, 0.35))

        # Inner core needle tuft hugging the trunk so there are ZERO bare vertical gaps!
        core_r = max(whorl_r * 0.58, 0.26)
        core_tuft = sphere(core_r, subdivisions=1).scale(1.0, 0.78, 1.0)
        core_tuft = displace(core_tuft, strength=core_r * 0.26, scale=2.6, kind="fbm", seed=seed + wi * 11)
        foliage_parts.append(core_tuft.translate(*(origin + np.array([0.0, -0.08 * whorl_r, 0.0]))))

        for bi in range(n_branches):
            ang = base_ang + bi * (2.0 * math.pi / n_branches) + float(rng.uniform(-0.16, 0.16))
            ca, sa = math.cos(ang), math.sin(ang)
            b_len = whorl_r * float(rng.uniform(0.86, 1.12))
            droop = -0.32 * b_len * (1.0 - frac_up * 0.55)
            p_mid = origin + np.array([ca * b_len * 0.55, droop * 0.55, sa * b_len * 0.55])
            p_tip = origin + np.array([ca * b_len, droop, sa * b_len])
            b_curve = Curve3D.bezier([origin, p_mid, p_tip], samples=5)
            br_r = max(r_base * (0.28 - 0.18 * frac_up), 0.022)
            wood_parts.append(tube_along_curve(b_curve, radius=br_r, radius_end=br_r * 0.30, segments=5, samples=5))

            # Drooping angled needle frond tufts along branch
            for frac, sc_f in [(0.45, 0.84), (0.85, 0.68)]:
                bp = b_curve.point_at(frac)
                pad_r = max(b_len * 0.42 * sc_f, 0.24)
                # Angled teardrop needle bough (fuller vertical body, NOT a flat pancake!)
                pad = sphere(pad_r, subdivisions=1).scale(1.32, 0.72, 0.96)
                pad = displace(pad, strength=pad_r * 0.28, scale=2.8, kind="fbm", seed=seed + wi * 31 + bi * 7)
                pitch = 18.0 * (1.0 - frac_up * 0.5)
                pad = pad.rotate(0.0, -math.degrees(ang), -pitch)
                foliage_parts.append(pad.translate(*bp))

    # Feathered organic spruce leader apex (built from 4 progressively smaller sculpted needle tufts, NO crude party-hat cone!)
    for k, (ty, rr) in enumerate([(0.89, 0.36), (0.935, 0.27), (0.975, 0.18), (1.01, 0.11)]):
        ap = trunk_curve.point_at(min(ty, 1.0)) + np.array([0.0, max(0.0, ty - 1.0) * height, 0.0])
        tuft = sphere(rr * crown_radius * 0.72, subdivisions=1).scale(0.88, 1.45, 0.88)
        tuft = displace(tuft, strength=0.08, scale=3.8, kind="fbm", seed=seed + 150 + k * 13)
        foliage_parts.append(tuft.translate(*ap))

    return [
        ("trunk", MeshData.combine(wood_parts), mb),
        ("foliage", MeshData.combine(foliage_parts), mf),
    ]


def procedural_oak_tree(
    height: float = 7.2,
    canopy_radius: float = 2.9,
    seed: int = 77,
    m_bark: Material | None = None,
    m_foliage: Material | None = None,
) -> list[tuple[str, MeshData, Material]]:
    """Broadleaf deciduous oak tree: gnarled branching limbs + lush multi-cluster organic crown (~26 foliage lobes!)."""
    rng = np.random.default_rng(int(seed))
    mb = m_bark or mat_bark(seed=seed)
    mf = m_foliage or mat_foliage("oak", seed=seed + 13)

    trunk_h = height * 0.42
    trunk_curve = Curve3D.catmull_rom(
        [(0, 0, 0), (0.14, trunk_h * 0.45, -0.09), (-0.06, trunk_h, 0.06)],
        samples=14,
    )
    r0 = height * 0.056
    trunk = sweep(
        Profile2D.circle(1.0, segments=10),
        trunk_curve,
        scale_fn=lambda t: r0 * (1.0 - 0.36 * t + 0.50 * math.exp(-t / 0.12)),
        samples=14,
    )
    trunk = displace(trunk, strength=r0 * 0.14, scale=2.8, kind="bark", seed=seed)
    wood_parts = [trunk]
    foliage_parts: list[MeshData] = []
    fork = trunk_curve.point_at(0.92)

    for i in range(6):
        ang = i * (2.0 * math.pi / 6.0) + float(rng.uniform(-0.22, 0.22))
        ca, sa = math.cos(ang), math.sin(ang)
        reach = canopy_radius * float(rng.uniform(0.55, 0.85))
        rise = height * float(rng.uniform(0.24, 0.40))
        p_mid = fork + np.array([ca * reach * 0.55, rise * 0.58, sa * reach * 0.55])
        p_end = fork + np.array([ca * reach, rise, sa * reach])
        limb_c = Curve3D.bezier([fork, p_mid, p_end], samples=8)
        wood_parts.append(tube_along_curve(limb_c, radius=r0 * 0.46, radius_end=r0 * 0.14, segments=7, samples=8))

        # Secondary forked twigs + 4 varied organic foliage clusters per primary limb
        for k in range(4):
            off = np.array([rng.uniform(-0.75, 0.75), rng.uniform(-0.35, 0.65), rng.uniform(-0.75, 0.75)])
            anchor = limb_c.point_at(0.65 if k == 0 else 1.0) + off
            cr = canopy_radius * float(rng.uniform(0.30, 0.46))
            lobe = sphere(cr, subdivisions=1).scale(float(rng.uniform(0.95, 1.25)), float(rng.uniform(0.75, 1.05)), float(rng.uniform(0.95, 1.25)))
            lobe = displace(lobe, strength=cr * 0.28, scale=2.2, kind="fbm", seed=seed + i * 29 + k * 7)
            foliage_parts.append(lobe.translate(*anchor))

    # Rich domed central upper crown clusters
    for k in range(5):
        ang = k * (2.0 * math.pi / 5.0)
        off = np.array([math.cos(ang) * canopy_radius * 0.28, height * (0.76 + 0.05 * (k % 2)), math.sin(ang) * canopy_radius * 0.28])
        cr = canopy_radius * float(rng.uniform(0.38, 0.50))
        lobe = sphere(cr, subdivisions=1).scale(1.1, 0.86, 1.1)
        lobe = displace(lobe, strength=cr * 0.26, scale=2.1, kind="fbm", seed=seed + 300 + k * 11)
        foliage_parts.append(lobe.translate(*(np.array([fork[0], 0.0, fork[2]]) + off)))

    return [("trunk", MeshData.combine(wood_parts), mb), ("foliage", MeshData.combine(foliage_parts), mf)]
