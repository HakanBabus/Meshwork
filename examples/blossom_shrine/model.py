"""Blossom shrine: a hokora and a myojin torii under a cherry tree, on a floating game diorama tile.

Gate: 3.6 m kasagi, about 3.4 m tall, round pillars leaning inwards. Metres, Y up, front faces +Z.
"""

import math

import numpy as np

from meshwork import *

TOP = 0.90  # walking surface of the island


def ground(x, z):
    """Lawn height. The path stays level and the ground swells towards the back corners."""
    r = np.hypot(x, z)
    swell = 0.26 * np.clip((np.abs(x) - 1.3) / 2.2, 0, 1) ** 1.5 * np.clip((1.5 - z) / 4.0, 0, 1)
    bumps = 0.022 * np.sin(x * 3.1 + 1.0) * np.sin(z * 2.7) * np.clip(np.abs(x) - 0.8, 0, 1)
    return TOP + swell + bumps - 0.07 * np.clip((r - 3.3) / 0.45, 0, 1) ** 2


def island():
    """Round tile: mown top, rolled turf edge, and rough rock tapering below."""
    n, rings = 120, 30
    a = np.arange(n) * 2 * np.pi / n
    edge = 3.74 + 0.05 * np.sin(5 * a + 0.4) + 0.035 * np.sin(11 * a)
    rows, colors = [], []
    rng = np.random.default_rng(4)
    for i in range(1, rings + 1):
        r = edge * i / rings
        x, z = r * np.cos(a), r * np.sin(a)
        rows.append(np.stack([x, ground(x, z), z], 1))
        worn = np.clip(1.25 - np.abs(x) / 0.85, 0, 1) * np.clip((z + 0.6) / 0.8, 0, 1)
        shade = 0.5 + 0.5 * np.sin(x * 2.3 + z * 1.1) * np.sin(z * 2.9 - x) + rng.normal(0, 0.16, n)
        grass = np.array([0.30, 0.41, 0.15]) + shade[:, None] * np.array([0.09, 0.09, 0.05])
        colors.append(grass * (1 - 0.75 * worn[:, None]) + 0.75 * worn[:, None] * np.array([0.52, 0.43, 0.30]))
    for t, k, c in ((0.0, 1.012, (0.27, 0.36, 0.14)), (0.10, 1.004, (0.25, 0.27, 0.13)), (0.17, 0.975, (0.38, 0.27, 0.17)), (0.34, 0.965, (0.42, 0.31, 0.21)), (0.42, 0.93, (0.44, 0.41, 0.37)), (0.60, 0.90, (0.50, 0.47, 0.43)), (0.76, 0.84, (0.46, 0.43, 0.40)), (0.90, 0.76, (0.42, 0.39, 0.37))):
        rough = 1.0 + (rng.normal(0, 0.012, n) + 0.022 * np.sin(17 * a + t * 9) + 0.016 * np.sin(29 * a - t * 14)) * min(t * 4, 1)
        r = edge * k * rough
        x, z = r * np.cos(a), r * np.sin(a)
        rows.append(np.stack([x, (ground(x, z) - 0.02) * (1 - t) + (0.0 if t > 0.85 else 0.02 * np.sin(13 * a)) * t, z], 1))
        colors.append(np.tile(c, (n, 1)) * rng.uniform(0.86, 1.12, (n, 1)))
    rows[-1][:, 1] = 0.0
    v = np.vstack([[[0, float(ground(0, 0)), 0]], *rows, [[0, 0, 0]]])
    c = np.vstack([[colors[0][0]], *colors, [[0.3, 0.3, 0.3]]])
    i, j = np.arange(n), (np.arange(n) + 1) % n
    faces = [np.stack([0 * i, 1 + j, 1 + i], 1)]
    for k in range(len(rows) - 1):
        p, q = 1 + k * n, 1 + (k + 1) * n
        faces += [np.stack([p + i, p + j, q + j], 1), np.stack([p + i, q + j, q + i], 1)]
    p = 1 + (len(rows) - 1) * n
    faces.append(np.stack([p + i, p + j, 0 * i + len(v) - 1], 1))
    return MeshData(v, np.vstack(faces), crease_angle=50.0, vertex_colors=np.hstack([np.clip(c, 0, 1), np.ones((len(c), 1))]))


def upturned_beam(width, height, depth, rise, splay=0.0, bevel=0.018):
    """Beam along X whose ends sweep upwards, like a kasagi."""
    pts = [(x, rise * abs(2 * x / width) ** 2.6, 0.0) for x in np.linspace(-width / 2, width / 2, 25)]
    mesh = sweep(Profile2D.rect(height, depth, fillet=bevel, corner_segs=3), Curve3D.polyline(pts), samples=33)
    v = mesh.vertices.copy()
    v[:, 0] += np.sign(v[:, 0]) * splay * (v[:, 1] - np.interp(np.abs(v[:, 0]), np.linspace(0, width / 2, 9), rise * np.linspace(0, 1, 9) ** 2.6)) * (np.abs(v[:, 0]) > width * 0.47)
    return MeshData(v, mesh.faces, crease_angle=35.0)


def hip_ring(half_w, half_d, y, curl, n=12):
    """Rounded rectangle at one roof height, with lifted corners."""
    pts = []
    for sx, sz, along in ((1, 1, "x"), (1, -1, "z"), (-1, -1, "x"), (-1, 1, "z")):
        for t in np.linspace(-1, 1, n, endpoint=False):
            u = t if along == "x" else -t
            x, z = (half_w * u * sz, half_d * sz) if along == "x" else (half_w * sx, half_d * u * sx)
            pts.append((x, y + curl * abs(t) ** 3.2, z))
    return np.array(pts)


def curved_roof(half_w, half_d, height, ridge_w, thick, curl):
    """Concave hipped roof as one closed solid with a thick eave."""
    rows = [hip_ring(half_w * 0.90, half_d * 0.90, -thick * 0.80, curl * 0.9), hip_ring(half_w * 0.985, half_d * 0.985, -thick, curl), hip_ring(half_w, half_d, -thick * 0.45, curl), hip_ring(half_w * 0.985, half_d * 0.985, 0, curl)]
    for t in np.linspace(0.08, 1.0, 14):
        w = half_w * (1 - t) + ridge_w * t
        d = half_d * (1 - t) + 0.045 * t
        rows.append(hip_ring(w * 0.99, d * 0.99, height * (0.42 * t + 0.58 * t**2.3), curl * (1 - t) ** 2))
    n = len(rows[0])
    v = np.vstack([*rows, [[0, rows[0][:, 1].min() + 0.02, 0]], [[0, height, 0]]])
    i, j = np.arange(n), (np.arange(n) + 1) % n
    faces = [np.stack([0 * i + len(v) - 2, j, i], 1)]
    for k in range(len(rows) - 1):
        p, q = k * n, (k + 1) * n
        faces += [np.stack([p + i, p + j, q + j], 1), np.stack([p + i, q + j, q + i], 1)]
    p = (len(rows) - 1) * n
    faces.append(np.stack([p + i, p + j, 0 * i + len(v) - 1], 1))
    return MeshData(v, np.vstack(faces), crease_angle=38.0).fix_winding()


def hexagon(radius, height, bevel=0.012, top=1.0):
    return extrude(Profile2D.ngon(6, radius), height, bevel=bevel, scale_top=top)


def lantern():
    """Kasuga-type stone lantern, 1.6 m: base, shaft, platform, light chamber, cap, and jewel."""
    chamber = csg_subtract(
        hexagon(0.175, 0.27, bevel=0.008).translate(0, 0.98, 0),
        hexagon(0.140, 0.25, bevel=0.0).translate(0, 0.99, 0),
        *[box(0.105, 0.17, 0.5).rotate(0, k * 60 + 30, 0).translate(0, 1.115, 0) for k in range(3)],
    )
    shaft = revolve([(0, 0.20), (0.115, 0.20), (0.108, 0.26), (0.098, 0.48), (0.118, 0.50), (0.118, 0.545), (0.098, 0.565), (0.108, 0.80), (0.115, 0.86), (0, 0.86)], segments=28)
    cap = loft([(Profile2D.ngon(6, r), y) for r, y in ((0.20, 1.245), (0.325, 1.265), (0.330, 1.300), (0.235, 1.355), (0.150, 1.415), (0.085, 1.455))])
    jewel = revolve([(0, 1.45), (0.075, 1.45), (0.082, 1.475), (0.052, 1.495), (0.074, 1.525), (0.070, 1.560), (0.036, 1.592), (0.008, 1.615), (0, 1.618)], segments=24)
    stone = MeshData.combine([hexagon(0.27, 0.10), hexagon(0.215, 0.11, top=0.8).translate(0, 0.095, 0), shaft, hexagon(0.155, 0.075, bevel=0.0, top=1.4).translate(0, 0.855, 0), hexagon(0.222, 0.055).translate(0, 0.928, 0), chamber, cap, jewel])
    return stone, hexagon(0.128, 0.235, bevel=0.004).translate(0, 0.985, 0)


def rope(points, radius, turns):
    """Twisted straw rope that swells in the middle."""
    strand = Profile2D.circle(0.58, segments=9)
    star = strand.translate(0.50, 0).union(strand.translate(-0.25, 0.433)).union(strand.translate(-0.25, -0.433))
    return sweep(star, Curve3D.catmull_rom(points, samples=72), scale_fn=lambda t: radius * (0.55 + 0.45 * math.sin(math.pi * t)), twist_deg=360 * turns, samples=96, crease_angle=50)


def shide(size):
    """Folded zigzag paper streamer."""
    steps = [box(size * 0.62, size * 0.52, 0.004, bevel=0.001).translate(size * 0.30 * (k % 2 * 2 - 1) * 0.55, -size * (0.24 + 0.42 * k), 0.003 * (k % 2)) for k in range(4)]
    return MeshData.combine(steps)


def build() -> Scene:
    s = Scene("blossom_shrine")
    red = mat_paint("vermilion", (0.66, 0.165, 0.065), roughness=0.46, metallic=0.0)
    black = mat_paint("black_lacquer", (0.06, 0.055, 0.06), roughness=0.28, metallic=0.0)
    granite = mat_stone("rock", tiling=(1.6, 1.6), seed=12)
    wood = mat_wood("oak", tiling=(1.0, 1.0))
    dark = mat_wood("dark_timber", tiling=(1.2, 1.2))
    bark = mat_wood("walnut", roughness=0.85, tiling=(3.0, 3.0))
    brass = mat_metal("brass")
    straw = mat_solid("straw", (0.80, 0.67, 0.38), roughness=0.9)
    paper = mat_solid("paper", (0.95, 0.94, 0.90), roughness=0.8)
    glow = mat_emissive("lantern_light", (1.0, 0.62, 0.25), 2.2)

    s.add("island", island(), Material("turf", base_color=(1, 1, 1, 1), roughness=0.95, use_vertex_colors=True))

    # --- Torii ---
    z = 1.75
    g = float(ground(1.25, z))
    pillars, bases = [], []
    for sx in (-1, 1):
        pillars.append(revolve([(0, 0.16), (0.150, 0.16), (0.150, 0.20), (0.138, 1.6), (0.128, 3.0), (0, 3.0)], segments=36).rotate(0, 0, sx * 1.6).translate(sx * 1.27, g, z))
        bases.append(revolve([(0, -0.10), (0.255, -0.10), (0.262, 0.10), (0.240, 0.165), (0.190, 0.205), (0, 0.205)], segments=36).translate(sx * 1.268, g, z))
    s.add("torii_bases", MeshData.combine(bases), granite, allow_overlap_with={"island", "path_stones", "torii_pillars"})
    s.add("torii_pillars", MeshData.combine(pillars), red, allow_overlap_with={"torii_bases", "torii_nuki", "torii_shimaki", "torii_sleeves"})
    s.add("torii_sleeves", MeshData.combine([revolve([(0, 0.19), (0.166, 0.19), (0.166, 0.42), (0.156, 0.435), (0, 0.435)], segments=36).rotate(0, 0, sx * 1.6).translate(sx * 1.27, g, z) for sx in (-1, 1)]), black, allow_overlap_with={"torii_bases", "torii_pillars"})
    s.add("torii_nuki", box(3.02, 0.20, 0.105, bevel=0.012).translate(0, g + 2.42, z), red, allow_overlap_with={"torii_pillars", "torii_wedges", "torii_plaque"})
    s.add("torii_wedges", MeshData.combine([wedge(0.12, 0.055, 0.16, top_width=0.09).translate(sx * 1.205 + sx * k * 0.17, g + 2.545, z) for sx in (-1, 1) for k in (-1, 1)]), black, allow_overlap_with={"torii_nuki", "torii_pillars"})
    s.add("torii_shimaki", upturned_beam(3.24, 0.17, 0.25, 0.10).translate(0, g + 3.04, z), red, allow_overlap_with={"torii_pillars", "torii_kasagi", "torii_strut"})
    s.add("torii_kasagi", upturned_beam(3.60, 0.17, 0.36, 0.135, splay=0.25).translate(0, g + 3.205, z), black, allow_overlap_with={"torii_shimaki"})
    s.add("torii_strut", box(0.17, 0.50, 0.09, bevel=0.01).translate(0, g + 2.74, z), red, allow_overlap_with={"torii_nuki", "torii_shimaki", "torii_plaque"})
    c = TextureCanvas(384, 576, bg=(0.07, 0.06, 0.06))
    c.rect(0.05, 0.035, 0.95, 0.965, outline=(0.86, 0.66, 0.26), line_px=10)
    for k in range(5):  # five-petal blossom crest
        a = -math.pi / 2 + k * 2 * math.pi / 5
        u, v = 0.5 + 0.17 * math.cos(a), 0.5 + 0.113 * math.sin(a)
        c.ellipse(u - 0.115, v - 0.077, u + 0.115, v + 0.077, fill=(0.88, 0.69, 0.30))
    c.ellipse(0.43, 0.453, 0.57, 0.547, fill=(0.07, 0.06, 0.06))
    s.add("torii_plaque_frame", box(0.40, 0.56, 0.06, bevel=0.012).rotate(8, 0, 0).translate(0, g + 2.76, z + 0.125), brass, allow_overlap_with={"torii_strut", "torii_nuki", "torii_plaque", "torii_shimaki"})
    s.add("torii_plaque", decal_plate(0.34, 0.50, thickness=0.012, facing="+z").translate(0, 0, 0.033).rotate(8, 0, 0).translate(0, g + 2.76, z + 0.125), c.to_material("crest", roughness=0.35), allow_overlap_with={"torii_plaque_frame", "torii_strut", "torii_nuki"})
    s.add("shimenawa", rope([(-1.12, g + 2.28, z + 0.05), (-0.6, g + 2.10, z + 0.09), (0, g + 2.03, z + 0.10), (0.6, g + 2.10, z + 0.09), (1.12, g + 2.28, z + 0.05)], 0.062, 9), straw, allow_overlap_with={"torii_pillars", "shide", "torii_nuki"})
    s.add("shide", MeshData.combine([shide(0.17).rotate(0, r, 0).translate(x, g + 2.055 + 0.10 * (x / 0.6) ** 2, z + 0.10) for x, r in ((-0.66, 9), (-0.22, -6), (0.22, 7), (0.66, -10))]), paper, allow_overlap_with={"shimenawa"})

    # --- Path ---
    rng = np.random.default_rng(2)
    stones = []
    for k in range(9):
        cz = 3.15 - k * 0.44
        outline = [(math.cos(t) * (0.50 + rng.uniform(-0.07, 0.07)), math.sin(t) * (0.185 + rng.uniform(-0.02, 0.02))) for t in np.linspace(0, 2 * np.pi, 9, endpoint=False)]
        stones.append(extrude(Profile2D.polygon(outline, fillet=0.05), 0.12, bevel=0.018).rotate(0, float(rng.uniform(-7, 7)), 0).translate(float(rng.uniform(-0.06, 0.06)), TOP - 0.075, cz))
    s.add("path_stones", MeshData.combine(stones), granite, allow_overlap_with={"island", "shrine_steps"})

    # --- Shrine ---
    zs, y = -1.65, TOP - 0.10
    s.add("shrine_plinth", MeshData.combine([box(2.10, 0.42, 1.80, bevel=0.03).translate(0, y + 0.21, zs), box(1.92, 0.16, 1.62, bevel=0.022).translate(0, y + 0.49, zs)]), granite, allow_overlap_with={"island", "shrine_steps", "shrine_frame"})
    s.add("shrine_steps", MeshData.combine([box(1.0, 0.20 + 0.15 * k, 0.30, bevel=0.018).translate(0, y + (0.20 + 0.15 * k) / 2, zs + 1.42 - 0.26 * k) for k in range(3)]), granite, allow_overlap_with={"island", "path_stones", "shrine_plinth"})
    f = y + 0.57
    posts = [box(0.10, 1.12, 0.10, bevel=0.01).translate(sx * 0.58, f + 0.56, zs + sz * 0.46) for sx in (-1, 1) for sz in (-1, 1)]
    porch = [cylinder(0.05, 1.10, segments=24, bevel=0.006).translate(sx * 0.66, f + 0.55, zs + 0.74) for sx in (-1, 1)]
    beams = [box(1.50, 0.09, 0.10, bevel=0.01).translate(0, f + h, zs + dz) for h, dz in ((0.05, 0.46), (1.08, 0.46), (0.05, -0.46), (1.08, -0.46), (1.08, 0.74))]
    sides = [box(0.10, 0.09, 1.40, bevel=0.01).translate(sx * 0.58, f + h, zs + 0.10) for h in (0.05, 1.12) for sx in (-1, 1)]
    s.add("shrine_frame", MeshData.combine(posts + porch + beams + sides), red, allow_overlap_with={"shrine_plinth", "shrine_body", "shrine_doors", "shrine_roof", "shrine_fittings", "shrine_rafters", "shrine_deck", "shrine_rope"})
    s.add("shrine_deck", MeshData.combine([box(0.128, 0.05, 1.50, bevel=0.006).translate(-0.70 + k * 0.14, f + 0.115, zs + 0.05) for k in range(11)]), wood, allow_overlap_with={"shrine_frame", "shrine_body", "shrine_doors", "offering_box"})
    s.add("shrine_body", box(1.10, 1.02, 0.86, bevel=0.01).translate(0, f + 0.56, zs), mat_stone("plaster", tiling=(1.0, 1.0)), allow_overlap_with={"shrine_frame", "shrine_deck", "shrine_doors", "shrine_roof", "shrine_rafters"})
    doors = []
    for sx in (-1, 1):
        doors += [box(0.40, 0.055, 0.045, bevel=0.006).translate(sx * 0.215, f + h, zs + 0.462) for h in (0.20, 0.48, 0.95)]
        doors += [box(0.05, 0.80, 0.05, bevel=0.006).translate(sx * (0.215 + e * 0.185), f + 0.575, zs + 0.462) for e in (-1, 1)]
        doors.append(box(0.36, 0.26, 0.02, bevel=0.004).translate(sx * 0.215, f + 0.34, zs + 0.455))
        doors += [box(0.014, 0.44, 0.022, bevel=0.003).translate(sx * 0.215 + (k - 2) * 0.062, f + 0.715, zs + 0.462) for k in range(5)]
        doors += [box(0.34, 0.014, 0.022, bevel=0.003).translate(sx * 0.215, f + 0.57 + k * 0.095, zs + 0.462) for k in range(4)]
    s.add("shrine_doors", MeshData.combine(doors), dark, allow_overlap_with={"shrine_body", "shrine_frame", "shrine_fittings", "shrine_deck", "shrine_light"})
    s.add("shrine_light", box(0.80, 0.44, 0.012, bevel=0.002).translate(0, f + 0.715, zs + 0.436), mat_emissive("paper_light", (1.0, 0.72, 0.38), 0.8), allow_overlap_with={"shrine_doors", "shrine_body"})
    fittings = [box(0.10, 0.055, 0.008, bevel=0.002).translate(sx * (0.215 + e * 0.15), f + h, zs + 0.489) for sx in (-1, 1) for h in (0.20, 0.95) for e in (-1, 1)]
    fittings += [torus(0.032, 0.007, plane="xy", major_segs=24, minor_segs=8).translate(sx * 0.055, f + 0.46, zs + 0.498) for sx in (-1, 1)]
    fittings += [cylinder(0.056, 0.05, segments=24, bevel=0.006).translate(sx * 0.66, f + h, zs + 0.74) for sx in (-1, 1) for h in (0.045, 0.98)]
    s.add("shrine_fittings", MeshData.combine(fittings), brass, allow_overlap_with={"shrine_doors", "shrine_frame", "shrine_plinth"})
    s.add("shrine_rafters", MeshData.combine([box(0.042, 0.05, 1.98, bevel=0.005).translate(-0.93 + k * 0.143, f + 1.185, zs + 0.06) for k in range(14)]), wood, allow_overlap_with={"shrine_roof", "shrine_frame", "shrine_body"})
    ry = f + 1.28
    s.add("shrine_roof", curved_roof(1.22, 1.20, 0.68, 0.50, 0.10, 0.10).translate(0, ry, zs + 0.06), bark, allow_overlap_with={"shrine_rafters", "shrine_frame", "shrine_body", "shrine_ridge"})
    ridge = [box(1.22, 0.10, 0.16, bevel=0.012).translate(0, ry + 0.69, zs + 0.06), box(1.34, 0.045, 0.21, bevel=0.01).translate(0, ry + 0.755, zs + 0.06)]
    ridge += [cylinder(0.055, 0.30, segments=20, bevel=0.008).rotate(90, 0, 0).translate(x, ry + 0.815, zs + 0.06) for x in (-0.36, 0, 0.36)]
    for sx in (-1, 1):
        for tilt in (-1, 1):
            ridge.append(box(0.045, 0.62, 0.06, bevel=0.008).rotate(tilt * 38, 0, 0).translate(sx * 0.60, ry + 0.84, zs + 0.06))
    s.add("shrine_ridge", MeshData.combine(ridge), dark, allow_overlap_with={"shrine_roof", "shrine_caps"})
    s.add("shrine_caps", MeshData.combine([cylinder(0.060, 0.022, segments=24, bevel=0.005).rotate(90, 0, 0).translate(x, ry + 0.815, zs + 0.06 + e * 0.156) for x in (-0.36, 0, 0.36) for e in (-1, 1)]), brass, allow_overlap_with={"shrine_ridge"})
    s.add("shrine_rope", rope([(-0.62, f + 1.02, zs + 0.80), (0, f + 0.90, zs + 0.83), (0.62, f + 1.02, zs + 0.80)], 0.036, 6), straw, allow_overlap_with={"shrine_frame", "shrine_shide", "shrine_fittings"})
    s.add("shrine_shide", MeshData.combine([shide(0.095).translate(x, f + 0.915, zs + 0.825) for x in (-0.3, 0, 0.3)]), paper, allow_overlap_with={"shrine_rope"})
    slats = [box(0.46, 0.20, 0.20, bevel=0.010).translate(0, f + 0.24, zs + 0.64)] + [box(0.018, 0.022, 0.19, bevel=0.003).translate(-0.18 + k * 0.045, f + 0.345, zs + 0.64) for k in range(9)]
    s.add("offering_box", MeshData.combine(slats), dark, allow_overlap_with={"shrine_deck"})

    # --- Lanterns ---
    stone, light = lantern()
    for name, x, lz, r in (("l", -1.28, 0.42, 8), ("r", 1.28, 0.42, -14)):
        h = float(ground(x, lz)) - 0.03
        s.add(f"lantern_stone_{name}", stone.rotate(0, r, 0).translate(x, h, lz), granite, allow_overlap_with={"island", f"lantern_glow_{name}"})
        s.add(f"lantern_glow_{name}", light.rotate(0, r, 0).translate(x, h, lz), glow, allow_overlap_with={f"lantern_stone_{name}"})

    # --- Nature ---
    tx, tz = 2.05, -1.55
    for name, mesh, mat in procedural_oak_tree(height=5.35, canopy_radius=2.05, seed=5, season="blossom", detail=1.35):
        s.add(f"cherry_{name}", mesh.translate(tx, float(ground(tx, tz)) - 0.12, tz), mat, allow_overlap_with={"island", "cherry_trunk", "cherry_foliage", "shrine_roof", "shrine_ridge", "torii_kasagi"})

    def clear(x, z):
        return (abs(x) > 0.75 or z < -2.75) and not (abs(x) < 1.2 and -2.65 < z < -0.1) and math.hypot(abs(x) - 1.28, z - 0.42) > 0.34 and math.hypot(abs(x) - 1.27, z - 1.75) > 0.32 and math.hypot(x - tx, z - tz) > 0.38 and math.hypot(x, z) < 3.5

    spots = [(x, z) for x, z in rng.uniform(-3.5, 3.5, (700, 2)) if clear(x, z)]
    for k in range(3):
        s.add_instances(f"grass_{k}" if k else "grass", grass_tuft(radius=0.12, height=0.17 + 0.03 * k, blades=22, seed=k), [mat4_trs(pos=(x, float(ground(x, z)) - 0.012, z), rot=(0, float(rng.uniform(0, 360)), 0), scale=float(rng.uniform(0.7, 1.25))) for x, z in spots[k::3][:85]])
    for k, places in enumerate((((-2.55, -1.9, 0.95), (3.0, 0.55, 0.42), (-1.75, 2.75, 0.34)), ((-3.05, -1.05, 0.50), (2.62, 1.05, 0.30), (-2.0, -2.75, 0.45), (1.55, 2.95, 0.26)))):
        s.add_instances(f"rocks_{k}" if k else "rocks", procedural_rock(1.0, seed=3 + 5 * k, material=granite), [mat4_trs(pos=(x, float(ground(x, z)) - 0.10 * q, z), rot=(0, 71 * i + 20, 0), scale=q) for i, (x, z, q) in enumerate(places)])
    s.add_instances("bushes", procedural_bush(0.42, seed=6), [mat4_trs(pos=(x, float(ground(x, z)) - 0.02, z), rot=(0, 90 * i, 0), scale=q) for i, (x, z, q) in enumerate(((-2.35, -0.55, 1.0), (-1.62, -2.65, 1.1), (2.95, -0.35, 0.8), (-2.95, 0.65, 0.7)))])
    petal = MeshData(np.array([[0, 0, 0], [0.034, 0.004, 0], [0.018, 0.007, -0.012], [0.018, 0.007, 0.012]]), np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])).fix_winding()
    drops = np.array([p for p in rng.normal((1.2, -0.3), (1.45, 1.45), (1600, 2)) if math.hypot(*p) < 3.5 and not (abs(p[0]) < 1.12 and p[1] < -0.05)])
    taken = ((-1.268, 1.75, 0.27), (1.268, 1.75, 0.27), (-1.28, 0.42, 0.30), (1.28, 0.42, 0.30), (2.05, -1.55, 0.30))  # torii bases, lanterns, trunk
    drops = [p for p in drops if all(math.hypot(p[0] - x, p[1] - z) > r for x, z, r in taken)][:760]
    others = [n for n in s.parts if n not in ("island", "path_stones")]
    petal_y = [s.raycast((x, 9, z), (0, -1, 0), ignore=others)["point"][1] + 0.001 for x, z in drops]
    s.add_instances("petals", [("petal", petal, mat_solid("petal", (0.97, 0.76, 0.82), roughness=0.7))], [mat4_trs(pos=(x, h, z), rot=(0, float(rng.uniform(0, 360)), 0), scale=float(rng.uniform(1.3, 2.3))) for (x, z), h in zip(drops, petal_y)])
    return s
