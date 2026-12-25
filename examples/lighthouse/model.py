"""Masonry lighthouse on a rock islet, keeper's cottage and jetty. Metres, Y up, front +Z. Sea level is y = 1.1."""
import math
import numpy as np
from meshwork import *

PLAT = 4.0
TX = 1.0


def island():
    n, rings = 200, 60
    a = np.arange(n) * 2 * np.pi / n
    edge = 1 + 0.07 * np.sin(3 * a + 0.6) + 0.05 * np.sin(7 * a + 2) + 0.03 * np.sin(13 * a)
    rng = np.random.default_rng(3)
    rows, cols = [], []
    for i in range(1, rings + 1):
        q = i / rings
        x, z = 9.0 * edge * q * np.cos(a), 6.8 * edge * q * np.sin(a)
        f = np.clip((q - 0.62 - 0.07 * np.sin(5 * a + 1)) / 0.38, 0, 1)
        terr = f + 0.055 * np.sin(f * 19 + 2.2 * np.sin(4 * a)) * np.clip(f * 5, 0, 1) * np.clip((1 - f) * 5, 0, 1)
        ridg = np.abs(np.sin(9 * a + 3 * np.sin(q * 7))) * 0.55 + np.abs(np.sin(23 * a - q * 12)) * 0.28 + 0.2 * np.abs(np.sin(41 * a + q * 30))
        w = np.clip(f * 4, 0, 1) * np.clip((1 - f) * 4, 0, 1)
        y = PLAT * (1 - np.clip(terr, 0, 1) ** 1.25) + (ridg - 0.45) * 1.05 * w + 0.05 * np.sin(x * 3.1) * np.sin(z * 2.7) * (f <= 0) * np.clip((q - 0.3) * 5, 0, 1)
        if i == rings:
            y = np.full(n, 0.06)
        facet = (np.round((np.sin(x * 2.1 + z * 1.3) + np.sin(z * 2.9 - x * 1.7)) * 1.5) / 1.5) * 0.13 + rng.normal(0, 0.035, n)
        y = np.maximum(y + facet * w * (i < rings), 0.06)
        rows.append(np.stack([x, y, z], 1))
        g = np.clip(1 - f * 3.2, 0, 1)[:, None]
        nz = (0.5 + 0.5 * np.sin(x * 2.3 + z) * np.sin(z * 3 - x * 1.4))[:, None] + rng.normal(0, 0.10, (n, 1))
        rock = np.array([0.30, 0.285, 0.275]) * (0.75 + 0.5 * nz)
        rock = np.where(y[:, None] < 1.45, rock * np.array([0.48, 0.52, 0.45]), rock)
        cols.append(g * (np.array([0.23, 0.29, 0.13]) * (0.75 + 0.45 * nz)) + (1 - g) * rock)
    v = np.vstack([[[0, PLAT, 0]], *rows, [[0, 0, 0]]])
    c = np.vstack([[cols[0][0]], *cols, [[0.2, 0.2, 0.2]]])
    i, j = np.arange(n), (np.arange(n) + 1) % n
    faces = [np.stack([0 * i, 1 + j, 1 + i], 1)]
    for k in range(rings - 1):
        p, q = 1 + k * n, 1 + (k + 1) * n
        faces += [np.stack([p + i, p + j, q + j], 1), np.stack([p + i, q + j, q + i], 1)]
    p = 1 + (rings - 1) * n
    faces.append(np.stack([p + i, p + j, 0 * i + len(v) - 1], 1))
    return MeshData(v, np.vstack(faces), crease_angle=38.0, vertex_colors=np.hstack([np.clip(c, 0, 1), np.ones((len(c), 1))]))


def rad(y):
    """Tower radius at height above the plinth."""
    return 2.05 - 0.75 * (y / 11.0) ** 0.85


def band(y0, y1, over=0.0):
    pts = [(rad(y) + over, y) for y in np.linspace(y0, y1, 5)]
    return revolve([(0, y0), *pts, (0, y1)], segments=64)


def wall_box(w, h, d, y, ang, out=0.0, bevel=0.02):
    """Box set into the tower wall at height y, facing angle ang (0 = +Z)."""
    r = rad(y) + out
    a = math.radians(ang)
    return box(w, h, d, bevel=bevel).rotate(0, ang, 0).translate(r * math.sin(a), y, r * math.cos(a))


def build() -> Scene:
    s = Scene("lighthouse")
    names = []

    def A(name, mesh, mat, x=0.0, y=0.0, z=0.0):
        s.add(name, mesh.translate(x, y, z), mat, allow_overlap_with=set(names))
        names.append(name)

    white = mat_stone("plaster", tiling=(3, 3))
    red = mat_paint("signal_red", (0.62, 0.075, 0.05), roughness=0.5, metallic=0.0)
    iron = mat_paint("black_iron", (0.045, 0.05, 0.06), roughness=0.42, metallic=0.5)
    brass = mat_metal("brass")
    stone = mat_stone("granite", tiling=(2, 2))
    slate = mat_stone("slate_roof", tiling=(2, 2))
    brick = mat_stone("brick", tiling=(1.5, 1.5))
    plank = mat_wood("dark_timber", tiling=(1, 1))
    green = mat_paint("door_green", (0.06, 0.20, 0.17), roughness=0.45, metallic=0.0)
    trim = mat_paint("trim_cream", (0.78, 0.74, 0.64), roughness=0.55, metallic=0.0)
    warm = mat_emissive("window_glow", (1.0, 0.62, 0.26), 3.0)
    glass = mat_glass((0.86, 0.95, 0.96), alpha=0.22)
    lensg = mat_glass((0.80, 0.93, 0.90), alpha=0.5)
    lampm = mat_emissive("lamp", (1.0, 0.86, 0.55), 9.0)

    A("island", island(), Material("islet", base_color=(1, 1, 1, 1), roughness=0.92, use_vertex_colors=True))
    B = PLAT + 0.55
    A("plinth", revolve([(0, -0.9), (2.75, -0.9), (2.75, 0.22), (2.66, 0.30), (2.42, 0.32), (2.42, 0.52), (2.34, 0.60), (0, 0.60)], segments=64), stone, TX, PLAT, 0)
    ed = [0, 2.2, 4.4, 6.6, 8.8, 11.0]
    A("tower_white", MeshData.combine([band(ed[k], ed[k + 1]) for k in (0, 2, 4)]), white, TX, B, 0)
    A("tower_red", MeshData.combine([band(ed[k] + 0.001, ed[k + 1] - 0.001, 0.012) for k in (1, 3)]), red, TX, B, 0)
    A("string_courses", MeshData.combine([revolve([(rad(y) - 0.1, y - 0.06), (rad(y) + 0.06, y - 0.06), (rad(y) + 0.075, y), (rad(y) + 0.06, y + 0.06), (rad(y) - 0.1, y + 0.06), (rad(y) - 0.1, y - 0.06)], segments=64) for y in ed[1:5]]), trim, TX, B, 0)

    wins = [(3.3, 24), (5.6, -18), (7.9, 24), (3.3, 140), (7.9, 200), (5.6, 100)]
    A("tower_window_frames", MeshData.combine([csg_subtract(wall_box(0.78, 1.12, 0.34, y, a), wall_box(0.52, 0.84, 0.8, y, a, bevel=0)) for y, a in wins] + [wall_box(0.96, 0.10, 0.42, y - 0.60, a, 0.03) for y, a in wins]), trim, TX, B, 0)
    A("tower_windows", MeshData.combine([wall_box(0.56, 0.88, 0.10, y, a, -0.02, 0.005) for y, a in wins]), warm, TX, B, 0)
    A("tower_window_bars", MeshData.combine([wall_box(0.035, 0.86, 0.05, y, a, 0.05, 0.006) for y, a in wins] + [wall_box(0.54, 0.035, 0.05, y + dy, a, 0.05, 0.006) for y, a in wins for dy in (-0.15, 0.15)]), iron, TX, B, 0)
    A("tower_door_frame", csg_subtract(wall_box(1.35, 2.2, 0.5, 1.02, 0), wall_box(0.98, 1.92, 1.2, 0.90, 0, bevel=0)), stone, TX, B, 0)
    A("tower_door", MeshData.combine([box(0.158, 1.9, 0.10, bevel=0.012).translate(-0.41 + 0.164 * k, 0.94, rad(1) + 0.09) for k in range(6)]), green, TX, B, 0)
    A("tower_door_iron", MeshData.combine([box(0.80, 0.055, 0.03, bevel=0.008).translate(-0.05, y, rad(1) + 0.15) for y in (0.35, 1.5)] + [sphere(0.045).translate(0.34, 0.92, rad(1) + 0.18)]), brass, TX, B, 0)
    A("door_steps", MeshData.combine([box(1.9 - 0.12 * k, 0.21, 0.42, bevel=0.03).translate(0, 0.47 - 0.19 * k, 2.60 + 0.36 * k) for k in range(3)]), stone, TX, PLAT, 0)

    # gallery
    G = B + 11.0
    A("gallery_cornice", revolve([(0, -0.30), (1.34, -0.30), (1.48, -0.16), (1.52, -0.02), (1.85, 0.05), (1.85, 0.12), (0, 0.12)], segments=64), trim, TX, G, 0)
    A("gallery_deck", revolve([(0, 0.10), (2.30, 0.10), (2.34, 0.13), (2.34, 0.22), (2.30, 0.25), (0, 0.25)], segments=64), iron, TX, G, 0)
    br = sweep(Profile2D.rect(0.10, 0.13, fillet=0.02), Curve3D.bezier([(0, -0.95, 1.30), (0, -0.55, 1.36), (0, -0.05, 1.55), (0, 0.13, 2.22)]), samples=14)
    A("brackets", MeshData.combine([br.rotate(0, k * 22.5, 0) for k in range(16)]), iron, TX, G, 0)
    post = MeshData.combine([cylinder(0.028, 1.06, segments=12).translate(0, 0.53, 0), sphere(0.055, subdivisions=2).translate(0, 1.09, 0)])
    A("gallery_rail_posts", MeshData.combine([post.translate(0, 0.24, 2.22).rotate(0, k * 18, 0) for k in range(20)]), iron, TX, G, 0)
    A("gallery_rail", MeshData.combine([torus(2.22, r, major_segs=80, minor_segs=10).translate(0, 0.24 + y, 0) for y, r in ((1.02, 0.032), (0.68, 0.018), (0.36, 0.018))]), iron, TX, G, 0)

    # lantern room
    L = G + 0.25
    A("lantern_base", revolve([(0, -0.02), (1.32, -0.02), (1.32, 0.10), (1.26, 0.13), (1.26, 0.62), (1.33, 0.66), (1.33, 0.74), (0, 0.74)], segments=48), red, TX, L, 0)
    A("lantern_vents", MeshData.combine([tube(0.10, 0.065, 0.07, segments=20, bevel=0.01).rotate(90, 0, 0).translate(0, 0.38, 1.27).rotate(0, 15 + k * 30, 0) for k in range(12)]), brass, TX, L, 0)
    A("lantern_frame", MeshData.combine([box(0.06, 2.0, 0.08, bevel=0.012).translate(0, 1.72, 1.24).rotate(0, k * 30, 0) for k in range(12)] + [torus(1.235, 0.035, major_segs=60, minor_segs=8).translate(0, y, 0) for y in (0.76, 1.42, 2.06, 2.70)]), iron, TX, L, 0)
    A("lantern_glass", tube(1.225, 1.205, 1.94, segments=48, center=True).translate(0, 1.73, 0), glass, TX, L, 0)
    A("lens_pedestal", revolve([(0, 0.70), (0.52, 0.70), (0.52, 0.78), (0.30, 0.86), (0.26, 1.02), (0.44, 1.08), (0.44, 1.14), (0, 1.14)], segments=40), brass, TX, L, 0)
    rib = []
    for k in range(15):
        t = (k - 7) / 7
        r = 0.46 * math.sqrt(max(0.05, 1 - 0.62 * t * t))
        y = 1.72 + t * 0.50
        rib.append(revolve([(r - 0.05, y - 0.040), (r + 0.012, y - 0.040), (r + 0.045, y), (r + 0.012, y + 0.040), (r - 0.05, y + 0.040), (r - 0.05, y - 0.040)], segments=40))
    A("lens", MeshData.combine(rib), lensg, TX, L, 0)
    A("lens_cage", MeshData.combine([sweep(Profile2D.rect(0.028, 0.036, fillet=0.006), Curve3D.catmull_rom([(0, 1.13, 0.36), (0, 1.40, 0.50), (0, 1.72, 0.525), (0, 2.04, 0.50), (0, 2.30, 0.34)]), samples=16).rotate(0, k * 45, 0) for k in range(8)] + [revolve([(0, 2.24), (0.37, 2.24), (0.37, 2.31), (0.12, 2.40), (0, 2.42)], segments=32)]), brass, TX, L, 0)
    A("lens_lamp", MeshData.combine([capsule(0.13, 0.62).translate(0, 1.66, 0), cylinder(0.05, 0.4, segments=16).translate(0, 1.25, 0)]), lampm, TX, L, 0)
    A("dome_eave", revolve([(0, 2.70), (1.30, 2.70), (1.50, 2.74), (1.52, 2.80), (1.40, 2.86), (0, 2.86)], segments=48), iron, TX, L, 0)
    A("dome", revolve([(0, 2.84), (1.40, 2.84), (1.34, 3.02), (1.14, 3.28), (0.82, 3.50), (0.44, 3.65), (0.22, 3.70), (0, 3.70)], segments=48), red, TX, L, 0)
    A("dome_ribs", MeshData.combine([sweep(Profile2D.rect(0.045, 0.045, fillet=0.012), Curve3D.catmull_rom([(0, 2.86, 1.41), (0, 3.03, 1.35), (0, 3.29, 1.15), (0, 3.51, 0.83), (0, 3.67, 0.40)]), samples=18).rotate(0, k * 30, 0) for k in range(12)]), iron, TX, L, 0)
    A("dome_vent", MeshData.combine([revolve([(0, 3.66), (0.24, 3.66), (0.20, 3.86), (0.30, 3.90), (0.33, 4.05), (0.24, 4.22), (0.06, 4.31), (0, 4.31)], segments=32), cylinder(0.018, 1.0, segments=10).translate(0, 4.78, 0), sphere(0.045, subdivisions=2).translate(0, 5.27, 0)]), iron, TX, L, 0)

    # cottage
    cx, cz, W, D, H = -3.3, 0.1, 3.4, 3.0, 2.25
    A("cottage_foot", box(W + 0.22, 0.75, D + 0.22, bevel=0.03), stone, cx, PLAT + 0.05, cz)
    gab = extrude(Profile2D.polygon([(-D / 2, 0), (D / 2, 0), (D / 2, H), (0, H + 1.45), (-D / 2, H)]), W, bevel=0.015, center_y=True).rotate(0, 0, 90)
    gv = gab.vertices.copy()
    cw = MeshData(np.stack([gv[:, 0], np.where(True, gv[:, 2], 0), gv[:, 1]], 1), gab.faces, crease_angle=30).fix_winding()
    if cw.vertices[:, 1].min() < -0.5:
        cw = cw.rotate(90, 0, 0)
    cw = cw.ground(0.0)
    holes = [(-0.95, 1.2, 0.72, 0.9), (0.95, 1.2, 0.72, 0.9)]
    A("cottage_walls", cw, white, cx, PLAT + 0.38, cz)
    y0 = PLAT + 0.38
    zf = cz + D / 2
    A("cottage_window_frames", MeshData.combine([csg_subtract(box(w + 0.2, h + 0.2, 0.14, bevel=0.015), box(w, h, 0.5)).translate(x, y, 0.02) for x, y, w, h in holes] + [box(w + 0.34, 0.08, 0.24, bevel=0.015).translate(x, y - h / 2 - 0.13, 0.05) for x, y, w, h in holes]), trim, cx, y0, zf)
    A("cottage_windows", MeshData.combine([box(w + 0.03, h + 0.03, 0.05, bevel=0.004).translate(x, y, 0.012) for x, y, w, h in holes]), warm, cx, y0, zf)
    A("cottage_window_bars", MeshData.combine([box(0.035, h, 0.03, bevel=0.005).translate(x, y, 0.045) for x, y, w, h in holes] + [box(w, 0.035, 0.03, bevel=0.005).translate(x, y, 0.045) for x, y, w, h in holes]), trim, cx, y0, zf)
    A("cottage_shutters", MeshData.combine([MeshData.combine([box(0.30, h + 0.1, 0.045, bevel=0.008)] + [box(0.23, 0.05, 0.07, bevel=0.008).translate(0, -h / 2 + 0.1 + 0.1 * k, 0) for k in range(9)]).translate(x + sd * (w / 2 + 0.27), y, 0.035) for x, y, w, h in holes for sd in (-1, 1)]), green, cx, y0, zf)
    A("cottage_door", MeshData.combine([box(0.72, 1.62, 0.09, bevel=0.012).translate(0, 0.86, 0.02)] + [box(0.52, 0.56, 0.05, bevel=0.012).translate(0, y, 0.06) for y in (0.50, 1.22)]), green, cx, y0, zf)
    A("cottage_door_frame", csg_subtract(box(0.94, 1.82, 0.16, bevel=0.015).translate(0, 0.90, 0), box(0.72, 1.66, 0.6).translate(0, 0.84, 0)), trim, cx, y0, zf)
    sl = math.degrees(math.atan2(1.45, D / 2))
    ln = math.hypot(1.45, D / 2) + 0.42
    roof = []
    for sd in (-1, 1):
        for k in range(9):
            u = -0.38 + (ln + 0.0) * (k + 0.5) / 9
            m = box(W + 0.5, 0.055, ln / 9 + 0.09, bevel=0.012).rotate(sd * (sl - 2.5), 0, 0)
            roof.append(m.translate(0, H + u * math.sin(math.radians(sl)) + 0.05, sd * (D / 2 - u * math.cos(math.radians(sl)))))
    A("cottage_roof", MeshData.combine(roof), slate, cx, y0, cz)
    A("cottage_ridge", capsule(0.09, W + 0.55, segments=16).rotate(0, 0, 90), slate, cx, y0 + H + 1.50, cz)
    A("chimney", MeshData.combine([box(0.55, 1.5, 0.55, bevel=0.02), box(0.70, 0.12, 0.70, bevel=0.02).translate(0, 0.70, 0)]), brick, cx - 1.05, y0 + H + 1.35, cz - 0.35)
    A("chimney_pots", MeshData.combine([tube(0.11, 0.075, 0.36, segments=20, bevel=0.01).translate(dx, 0.90, 0) for dx in (-0.15, 0.15)]), mat_stone("terracotta_roof"), cx - 1.05, y0 + H + 1.35, cz - 0.35)

    # jetty along +X, steps up to the plateau
    jz, jy = 1.6, 2.0
    A("jetty_deck", MeshData.combine([box(0.225, 0.07, 1.9, bevel=0.012).translate(7.4 + 0.245 * k, jy + 0.012 * math.sin(k * 2.7), jz + 0.03 * math.sin(k * 5.1)) for k in range(27)]), plank)
    A("jetty_beams", MeshData.combine([box(6.9, 0.18, 0.16, bevel=0.02).translate(10.7, jy - 0.11, jz + dz) for dz in (-0.7, 0.7)]), plank)
    px = [(x, jz + dz) for x in (8.4, 10.4, 12.2, 13.9) for dz in (-0.98, 0.98)]
    A("jetty_posts", MeshData.combine([cylinder(0.13, 3.0, segments=20, bevel=0.03).translate(x, 1.5, z) for x, z in px]), plank)
    A("jetty_ropes", MeshData.combine([torus(0.145, 0.028, major_segs=24, minor_segs=8).translate(x, 2.62 + 0.05 * k, z) for x, z in px[-4:] for k in range(3)]), mat_solid("rope", (0.55, 0.45, 0.29), roughness=0.95))
    A("rock_steps", MeshData.combine([box(0.62, 1.1, 1.5, bevel=0.05).translate(7.45 - 0.42 * k, 1.47 + 0.36 * k, jz) for k in range(6)]), stone)
    A("jetty_lamp", MeshData.combine([cylinder(0.045, 2.0, segments=16).translate(0, 1.0, 0), revolve([(0, 2.42), (0.20, 2.36), (0.21, 2.32), (0, 2.30)], segments=24), cylinder(0.11, 0.05, segments=20, bevel=0.01).translate(0, 2.0, 0)] + [cylinder(0.012, 0.34, segments=8).translate(0.095 * math.cos(q), 2.17, 0.095 * math.sin(q)) for q in np.arange(4) * math.pi / 2]), iron, 13.3, 1.98, jz - 0.72)
    A("jetty_lamp_light", sphere(0.075, subdivisions=3).translate(0, 2.09, 0), warm, 13.3, 1.98, jz - 0.72)
    s.ground_all(0.0)
    return s
