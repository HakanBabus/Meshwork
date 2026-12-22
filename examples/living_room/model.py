"""Cozy modern living room (open diorama: back wall + left wall, front faces +Z).

Spec (metres, Y up). Typical furniture sizes from retailer guides (see brief.json):
  room    5.40 w x 2.85 h x 4.40 d, floor top at y = 0.05
  sofa    2.30 w x 0.96 d, seat top ~0.45, boucle, 3 seats, walnut legs
  table   oval coffee table 1.15 x 0.65 x 0.40 (below sofa seat), travertine + walnut
  rug     3.0 x 2.1, wool with diamond inlay
  chair   cognac leather lounge chair 0.86 w, angled to the sofa
  fire    plaster chimney breast 1.6 w x 0.40 d, inset firebox, walnut mantel
"""
import numpy as np
from meshwork import *

F = 0.05            # finished floor level
XL = -2.60          # left wall inner face
ZB = -2.10          # back wall inner face


def build() -> Scene:
    s = Scene("living_room_2")
    rng = np.random.default_rng(7)

    # ---------------- materials ----------------
    wall = mat_solid("wall_paint", (0.80, 0.74, 0.66), roughness=0.92)
    trim = mat_solid("trim_paint", (0.90, 0.87, 0.81), roughness=0.55)
    plaster = mat_solid("limewash", (0.86, 0.81, 0.72), roughness=0.85)
    walnut = mat_wood("walnut", roughness=0.45, tiling=(1, 2))
    oak = mat_wood("oak", roughness=0.5)
    floor = mat_planks("oak", board_width=0.16)
    boucle = mat_fabric("boucle", (0.86, 0.80, 0.70), tiling=(5, 5))
    terra = mat_fabric("velvet", (0.68, 0.30, 0.17))
    olive = mat_fabric("linen", (0.36, 0.40, 0.24))
    mustard = mat_fabric("knit", (0.80, 0.56, 0.18))
    cream = mat_fabric("linen", (0.93, 0.89, 0.80))
    wool = mat_fabric("boucle", (0.88, 0.83, 0.73), tiling=(9, 7))
    leather = mat_leather("tan", roughness=0.45)
    black = mat_solid("black_steel", (0.045, 0.043, 0.042), metallic=0.8, roughness=0.42)
    soot = mat_solid("soot", (0.03, 0.025, 0.022), roughness=0.95)
    brass = mat_metal("brass", roughness=0.28)
    travertine = mat_solid("travertine", (0.78, 0.68, 0.54), roughness=0.32)
    slate = mat_solid("hearth_stone", (0.17, 0.16, 0.15), roughness=0.38)
    ceramic = mat_paint("ceramic_white", (0.90, 0.87, 0.80), roughness=0.18)
    clay = mat_solid("terracotta_pot", (0.62, 0.31, 0.18), roughness=0.8)
    soil = mat_solid("soil", (0.10, 0.06, 0.04), roughness=1.0)
    leaf = mat_solid("leaf", (0.13, 0.30, 0.11), roughness=0.42)
    stem = mat_solid("stem", (0.27, 0.19, 0.10), roughness=0.85)
    bark = mat_bark()
    paper = mat_solid("paper", (0.92, 0.88, 0.76), roughness=0.9)
    glow = mat_emissive("bulb_glow", (1.0, 0.72, 0.40), 14.0)
    shade = mat_solid("lampshade", (0.95, 0.83, 0.62), roughness=0.9,
                      emissive=(0.55, 0.36, 0.17), double_sided=True)
    flame_o = mat_emissive("flame_orange", (1.0, 0.30, 0.03), 3.2)
    flame_y = mat_emissive("flame_yellow", (1.0, 0.68, 0.16), 5.5)
    ember = mat_emissive("ember", (1.0, 0.18, 0.02), 4.0)

    def add(name, mesh, mat, pos=(0, 0, 0), rot=(0, 0, 0)):
        s.add(name, mesh, mat, pos=pos, rot=rot)
        return name

    def place(mesh, pos, yaw=0.0):
        return mesh.rotate(0, yaw, 0).translate(*pos)

    def tube_path(pts, r, seg=14, n=48):
        return tube_along_curve(Curve3D.catmull_rom(pts, samples=n), radius=r, segments=seg)

    # ---------------- shell ----------------
    add("floor_slab", box(5.40, F, 4.40, bevel=0.006), floor, (0, F / 2, 0))
    add("wall_back", box(5.40, 2.80, 0.10, bevel=0.008), wall, (0, F + 1.40 - 0.001, -2.15))
    add("wall_left", box(0.10, 2.80, 4.30, bevel=0.008), wall, (-2.65, F + 1.40 - 0.001, 0.05))
    add("wall_skirt_back", box(5.29, 0.09, 0.018, bevel=0.004), trim, (0.055, F + 0.044, ZB + 0.008))
    add("wall_skirt_left", box(0.018, 0.09, 4.28, bevel=0.004), trim, (XL + 0.008, F + 0.044, 0.06))

    # walnut slat feature panel behind the sofa
    slats = [box(0.042, 2.70, 0.032, bevel=0.006).translate(-1.45 + i * 0.075, F + 1.35, ZB + 0.015)
             for i in range(32)]
    add("wall_slats", MeshData.combine(slats), walnut)

    # ---------------- window + curtains ----------------
    wx, wy, ww, wh = 1.87, 1.52, 1.06, 1.50
    c = TextureCanvas(512, 720, bg=(0.16, 0.22, 0.42))
    for i in range(36):
        t = i / 36
        c.rect(0, t, 1, t + 1 / 36 + 0.002,
               fill=(0.12 + 0.82 * t ** 2.2, 0.18 + 0.38 * t ** 1.8, 0.42 - 0.08 * t))
    for i in range(14):
        u = i / 13
        r = 0.07 + 0.04 * rng.random()
        c.ellipse(u - r, 0.80 - r * 0.7, u + r, 0.80 + r * 0.9, fill=(0.07, 0.10, 0.13))
    c.rect(0, 0.82, 1, 1, fill=(0.07, 0.10, 0.13))
    for u, v in [(0.18, 0.10), (0.63, 0.07), (0.84, 0.22), (0.39, 0.19), (0.52, 0.30)]:
        c.ellipse(u - 0.004, v - 0.003, u + 0.004, v + 0.003, fill=(1.0, 0.96, 0.85))
    dusk = c.to_material("dusk_sky", roughness=0.9, emissive=(0.22, 0.17, 0.2))
    add("window_view", decal_plate(ww, wh, thickness=0.004, facing="+z"), dusk, (wx, wy, ZB + 0.001))
    frame = []
    for dx in (-ww / 2, 0.0, ww / 2):
        frame.append(box(0.05 if dx else 0.03, wh + 0.05, 0.045, bevel=0.008).translate(wx + dx, wy, ZB + 0.022))
    for dy, t in ((-wh / 2, 0.05), (0.22, 0.026), (wh / 2, 0.05)):
        frame.append(box(ww + 0.05, t, 0.044, bevel=0.006).translate(wx, wy + dy, ZB + 0.0225))
    add("window_frame", MeshData.combine(frame), trim)
    add("window_sill", box(ww + 0.16, 0.035, 0.12, bevel=0.01), oak, (wx, wy - wh / 2 - 0.035, ZB + 0.058))
    add("window_rod", cylinder(0.012, 1.62, bevel=0.003).rotate(0, 0, 90), brass, (1.84, 2.45, -2.02))
    for k, x in enumerate((1.03, 2.65)):
        add(f"window_rod_finial_{k}", sphere(0.028), brass, (x, 2.45, -2.02))
        add(f"window_rod_bracket_{k}", box(0.022, 0.022, 0.085, bevel=0.004), brass,
            (x + (0.05 if k == 0 else -0.05), 2.45, -2.06))
    for k, x in enumerate((1.26, 2.45)):
        add(f"window_curtain_{k}", curtain(width=0.36, height=2.375, folds=5, depth=0.075, flare=1.12),
            cream, (x, 2.445, -2.015))

    # ---------------- framed art above sofa ----------------
    def art(name, x, y, w, h, variant):
        cv = TextureCanvas(512, int(512 * h / w), bg=(0.91, 0.86, 0.76))
        if variant == 0:
            cv.ellipse(0.22, 0.14, 0.78, 0.54, fill=(0.80, 0.40, 0.22))
            cv.rect(0.0, 0.56, 1.0, 1.0, fill=(0.33, 0.39, 0.27))
            cv.ellipse(-0.3, 0.62, 0.75, 1.25, fill=(0.17, 0.24, 0.22))
            cv.line(0.12, 0.56, 0.88, 0.56, (0.93, 0.78, 0.50), width_px=6)
        else:
            cv.ellipse(0.12, 0.45, 0.88, 1.05, fill=(0.78, 0.57, 0.26))
            cv.rect(0.0, 0.76, 1.0, 1.0, fill=(0.62, 0.29, 0.18))
            cv.ellipse(0.55, 0.12, 0.82, 0.32, fill=(0.20, 0.25, 0.30))
            cv.line(0.30, 0.10, 0.30, 0.74, (0.16, 0.15, 0.13), width_px=5)
            for i in range(5):
                v = 0.18 + i * 0.1
                cv.line(0.30, v + 0.07, 0.17, v, (0.16, 0.15, 0.13), width_px=4)
                cv.line(0.30, v + 0.07, 0.43, v, (0.16, 0.15, 0.13), width_px=4)
        cv.add_micro_grain(strength=0.04)
        z = ZB + 0.031   # front of slats
        add(f"{name}_print", decal_plate(w - 0.06, h - 0.06, thickness=0.006, facing="+z"),
            cv.to_material(f"{name}_canvas", roughness=0.75), (x, y, z + 0.008))
        fr = [box(w, 0.03, 0.035, bevel=0.005).translate(x, y + d * (h / 2 - 0.015), z + 0.0165) for d in (-1, 1)]
        fr += [box(0.03, h - 0.055, 0.034, bevel=0.005).translate(x + d * (w / 2 - 0.015), y, z + 0.016) for d in (-1, 1)]
        fr.append(box(w - 0.04, h - 0.04, 0.006, bevel=0.001).translate(x, y, z + 0.002))
        add(f"{name}_frame", MeshData.combine(fr), black if variant else brass)

    art("art_large", -0.34, 1.68, 0.70, 0.92, 0)
    art("art_small", 0.42, 1.60, 0.54, 0.72, 1)

    # ---------------- sofa ----------------
    sx, sz = -0.05, -1.475          # centre; spans z -1.955 .. -0.995
    for k, (dx, dz) in enumerate([(-1.05, -0.38), (1.05, -0.38), (-1.05, 0.38), (1.05, 0.38)]):
        add(f"sofa_leg_{k}", cylinder(0.022, 0.11, radius_top=0.034, bevel=0.005), walnut,
            (sx + dx, F + 0.054, sz + dz))
    add("sofa_base", box(2.30, 0.19, 0.94, bevel=0.05, bevel_segs=4), boucle, (sx, F + 0.20, sz))
    for side, d in (("l", -1), ("r", 1)):
        add(f"sofa_arm_{side}", box(0.22, 0.36, 0.95, bevel=0.095, bevel_segs=6), boucle,
            (sx + d * 1.045, F + 0.45, sz))
    add("sofa_back", box(1.90, 0.52, 0.20, bevel=0.08, bevel_segs=5), boucle, (sx, F + 0.53, sz - 0.37))
    for i in range(3):
        x = sx + (i - 1) * 0.625
        add(f"sofa_seat_{i}", cushion(0.615, 0.17, 0.74, radius=0.06, crown=0.025), boucle,
            (x, F + 0.375, sz + 0.10))
        add(f"sofa_backrest_{i}", cushion(0.61, 0.19, 0.44, radius=0.08, crown=0.035), boucle,
            (x, F + 0.67, sz - 0.19), rot=(78, 0, 0))
    for i, (x, m, ry, rz) in enumerate([(-0.76, terra, 20, 6), (-0.44, cream, 6, -9),
                                        (0.52, mustard, -8, 8), (0.79, olive, -22, -7)]):
        front = 0.02 if i in (1, 2) else -0.07
        add(f"sofa_pillow_{i}", pillow(0.45, 0.43, 0.15, seed=i + 1), m,
            (sx + x, F + 0.665, sz + front), rot=(-14, ry, rz))
    # knitted throw folded over the right arm
    ax = sx + 1.045
    path = [(ax - 0.33, F + 0.48, -1.20), (ax - 0.14, F + 0.56, -1.19), (ax - 0.08, F + 0.645, -1.19),
            (ax + 0.02, F + 0.652, -1.19), (ax + 0.11, F + 0.61, -1.19), (ax + 0.135, F + 0.46, -1.19),
            (ax + 0.14, F + 0.24, -1.19)]
    add("sofa_throw", drape(path, width=0.42, folds=4, fringe=0.05), mustard)

    # ---------------- rug ----------------
    rx, rz_, RT = -0.12, -0.02, F + 0.014
    add("rug_base", box(2.95, 0.015, 2.04, bevel=0.006), wool, (rx, F + 0.0065, rz_))
    inlay = mat_fabric("knit", (0.60, 0.33, 0.21), tiling=(3, 3))
    lines = []
    for dz in (-0.88, 0.88):
        lines.append(box(2.70, 0.006, 0.035, bevel=0.002).translate(rx, RT, rz_ + dz))
    for dx in (-1.33, 1.33):
        lines.append(box(0.035, 0.0058, 1.73, bevel=0.002).translate(rx + dx, RT, rz_))
    for i in range(-2, 3):
        cx = rx + i * 0.48
        for a, b in [((-0.22, 0), (0, 0.55)), ((0, 0.55), (0.22, 0)), ((0.22, 0), (0, -0.55)), ((0, -0.55), (-0.22, 0))]:
            dx, dz = b[0] - a[0], b[1] - a[1]
            lines.append(box(float(np.hypot(dx, dz)), 0.0055, 0.022, bevel=0.0015)
                         .rotate(0, float(-np.degrees(np.arctan2(dz, dx))), 0)
                         .translate(cx + (a[0] + b[0]) / 2, RT - 0.0002 * (i % 2), rz_ + (a[1] + b[1]) / 2))
    add("rug_inlay", MeshData.combine(lines), inlay)
    accents = []
    for i in range(-2, 3):
        cx_ = rx + i * 0.48
        accents.append(box(0.075, 0.0054, 0.075, bevel=0.0015).rotate(0, 45, 0).translate(cx_, RT, rz_))
        for dz in (-0.73, 0.73):
            accents.append(box(0.04, 0.0052, 0.04, bevel=0.0012).rotate(0, 45, 0).translate(cx_, RT, rz_ + dz))
    for i in range(-3, 3):
        cx_ = rx + (i + 0.5) * 0.48
        for dz in (-0.34, 0.34):
            accents.append(box(0.055, 0.0053, 0.055, bevel=0.0014).rotate(0, 45, 0).translate(cx_, RT, rz_ + dz))
    add("rug_accents", MeshData.combine(accents), mat_fabric("knit", (0.50, 0.47, 0.30), tiling=(2, 2)))
    fr = []
    for side in (-1, 1):
        for j in range(60):
            fr.append(box(0.07, 0.006, 0.008, bevel=0.002)
                      .translate(rx + side * (1.475 + 0.03), F + 0.003, rz_ - 0.99 + j * 0.0336))
    add("rug_fringe", MeshData.combine(fr), cream)

    # ---------------- coffee table ----------------
    tx, tz = -0.10, -0.28
    top_y = F + 0.40
    add("table_top", extrude(Profile2D.ellipse(0.575, 0.33), 0.042, bevel=0.012), travertine, (tx, top_y - 0.042, tz))
    add("table_apron", extrude(Profile2D.ellipse(0.50, 0.26), 0.03, bevel=0.006), walnut, (tx, top_y - 0.07, tz))
    for k, (dx, dz) in enumerate([(-0.36, -0.14), (0.36, -0.14), (-0.36, 0.14), (0.36, 0.14)]):
        add(f"table_leg_{k}", cylinder(0.026, 0.33, radius_top=0.040, bevel=0.006), walnut, (tx + dx, F + 0.178, tz + dz))
    add("table_shelf", extrude(Profile2D.ellipse(0.43, 0.19), 0.02, bevel=0.005), walnut, (tx, F + 0.13, tz))

    def book(name, pos, w, d, t, col, yaw=0.0):
        cover = mat_solid(f"cover_{name}", col, roughness=0.6)
        x, y, z = pos
        add(f"{name}_pages", place(box(w - 0.012, t - 0.006, d - 0.008, bevel=0.002), (x, y + t / 2, z), yaw), paper)
        cov = [box(w, 0.004, d, bevel=0.0012).translate(0, 0.002, 0),
               box(w, 0.004, d, bevel=0.0012).translate(0, t - 0.002, 0),
               box(0.006, t, d, bevel=0.0015).translate(-w / 2 + 0.003, t / 2, 0)]
        add(f"{name}_cover", place(MeshData.combine(cov), (x, y, z), yaw), cover)

    book("table_book_a", (tx - 0.28, top_y, tz - 0.02), 0.30, 0.22, 0.035, (0.18, 0.27, 0.33), 8)
    book("table_book_b", (tx - 0.28, top_y + 0.0345, tz - 0.02), 0.25, 0.19, 0.028, (0.66, 0.30, 0.18), -10)
    book("table_shelf_book", (tx + 0.08, F + 0.149, tz), 0.28, 0.21, 0.04, (0.55, 0.48, 0.30), -4)

    def mug(name, x, y, z, mat, yaw):
        body = revolve([(0.001, 0), (0.036, 0), (0.044, 0.012), (0.044, 0.095), (0.040, 0.097),
                        (0.036, 0.094), (0.036, 0.014), (0.001, 0.012)], segments=40)
        add(name, body.translate(x, y - 0.0005, z), mat)
        add(f"{name}_handle", place(torus(0.027, 0.007, plane="xy").translate(0.062, 0.052, 0), (x, y, z), yaw), mat)
        add(f"{name}_coffee", cylinder(0.0365, 0.008, bevel=0.001),
            mat_solid(f"{name}_brew", (0.20, 0.09, 0.03), roughness=0.15), (x, y + 0.076, z))

    mug("table_mug_a", tx + 0.02, top_y, tz + 0.15, ceramic, 25)
    mug("table_mug_b", tx + 0.20, top_y, tz + 0.08, clay, -150)
    # tray, candle and vase with dried stems
    add("table_tray", extrude(Profile2D.circle(0.135), 0.016, bevel=0.005), walnut, (tx + 0.31, top_y - 0.001, tz - 0.08))
    add("table_candle_jar", cylinder(0.042, 0.07, bevel=0.008), mat_solid("amber_jar", (0.60, 0.30, 0.08), metallic=0.3, roughness=0.15),
        (tx + 0.37, top_y + 0.0495, tz - 0.05))
    add("table_candle_wick", cylinder(0.002, 0.018, bevel=0.0005), soot, (tx + 0.37, top_y + 0.093, tz - 0.05))
    add("table_candle_flame", revolve([(0.0005, 0), (0.007, 0.009), (0.0045, 0.022), (0.0005, 0.036)], segments=20),
        flame_y, (tx + 0.37, top_y + 0.099, tz - 0.05))
    vx, vz = tx + 0.25, tz - 0.12
    add("table_vase", revolve([(0.001, 0), (0.035, 0), (0.062, 0.05), (0.05, 0.11), (0.022, 0.145), (0.03, 0.17),
                               (0.022, 0.17), (0.016, 0.145), (0.001, 0.13)], segments=40), ceramic, (vx, top_y + 0.014, vz))
    twigs, heads = [], []
    for i in range(9):
        a = i * 2.4
        r = 0.05 + 0.08 * rng.random()
        end = (vx + r * np.cos(a), top_y + 0.30 + 0.12 * rng.random(), vz + r * np.sin(a) * 0.6)
        twigs.append(tube_path([(vx, top_y + 0.13, vz), (vx + 0.25 * r * np.cos(a), top_y + 0.22, vz + 0.15 * r * np.sin(a)), end], 0.0022, 8, 16))
        heads.append(sphere(0.016, 2).scale(0.8, 1.7, 0.8).translate(*end))
    add("table_vase_stems", MeshData.combine(twigs), stem)
    add("table_vase_blooms", MeshData.combine(heads), mat_solid("pampas", (0.87, 0.73, 0.52), roughness=0.95))

    # ---------------- fireplace on left wall ----------------
    fz, depth = 0.0, 0.40
    face = XL + depth                                  # front face of chimney breast
    breast = box(depth, 2.80, 1.60, bevel=0.012).translate(XL + depth / 2 - 0.001, F + 1.399, fz)
    hole = box(0.50, 0.62, 0.90, bevel=0.01).translate(face, F + 0.53, fz)
    add("fire_breast", csg_subtract(breast, hole), plaster)
    hx = face - 0.25                                   # back of the firebox
    add("fire_liner_back", box(0.012, 0.615, 0.895, bevel=0.002), soot, (hx + 0.005, F + 0.53, fz))
    add("fire_liner_floor", box(0.245, 0.012, 0.895, bevel=0.002), soot, (hx + 0.125, F + 0.225, fz))
    for k, d in enumerate((-1, 1)):
        add(f"fire_liner_side_{k}", box(0.235, 0.615, 0.012, bevel=0.002), soot, (hx + 0.125, F + 0.53, fz + d * 0.445))
    add("fire_liner_top", box(0.235, 0.012, 0.88, bevel=0.002), soot, (hx + 0.125, F + 0.834, fz))
    surround = [box(0.022, 0.05, 1.00, bevel=0.005).translate(face + 0.008, F + 0.53 + d * 0.33, fz) for d in (-1, 1)]
    surround += [box(0.021, 0.62, 0.05, bevel=0.005).translate(face + 0.0075, F + 0.53, fz + d * 0.475) for d in (-1, 1)]
    add("fire_surround", MeshData.combine(surround), black)
    add("fire_hearth", box(0.36, 0.09, 1.80, bevel=0.015), slate, (face + 0.175, F + 0.044, fz))
    add("fire_mantel", box(0.24, 0.085, 1.74, bevel=0.012), walnut, (face + 0.115, F + 1.12, fz))
    gx = face - 0.11
    grate = [cylinder(0.008, 0.66, bevel=0.002).rotate(90, 0, 0).translate(gx + dx, F + 0.275, fz) for dx in (-0.08, 0.08)]
    grate += [box(0.19, 0.016, 0.016, bevel=0.003).translate(gx, F + 0.262, fz + dz) for dz in (-0.30, 0.0, 0.30)]
    grate += [box(0.018, 0.035, 0.018, bevel=0.003).translate(gx + dx, F + 0.245, fz + dz)
              for dx in (-0.08, 0.08) for dz in (-0.30, 0.30)]
    add("fire_grate", MeshData.combine(grate), black)
    for i, (dx, dy, yaw, ln) in enumerate([(-0.055, 0.325, 7, 0.56), (0.055, 0.322, -9, 0.60), (0.0, 0.405, 20, 0.48)]):
        add(f"fire_log_{i}", cylinder(0.048, ln, bevel=0.01).rotate(90, 0, 0).rotate(0, yaw, 0), bark, (gx + dx, F + dy, fz))
    fl_o, fl_y = [], []

    def tongue(x, z, hgt, rad, sway):
        curve = Curve3D.catmull_rom([(x, F + 0.34, z), (x, F + 0.34 + hgt * 0.35, z + sway),
                                     (x, F + 0.34 + hgt * 0.68, z - sway * 0.5),
                                     (x, F + 0.34 + hgt, z + sway * 0.8)], samples=24)
        return loft_along_curve(curve, [(0.0, Profile2D.ellipse(rad * 0.5, rad * 0.7)),
                                        (0.25, Profile2D.ellipse(rad * 0.6, rad)),
                                        (0.65, Profile2D.ellipse(rad * 0.3, rad * 0.5)),
                                        (1.0, Profile2D.ellipse(0.0015, 0.0015))], samples=24, resample_count=16)

    for i in range(7):
        z = float(fz - 0.21 + i * 0.07 + rng.uniform(-0.012, 0.012))
        hgt = float(0.11 + 0.17 * np.sin(np.pi * (i + 0.5) / 7) * rng.uniform(0.65, 1.15))
        sway = float(rng.uniform(0.018, 0.038) * (1 if i % 2 else -1))
        fl_o.append(tongue(gx - 0.02, z, hgt, 0.034, sway))
        fl_y.append(tongue(gx + 0.035, z + 0.02, hgt * 0.55, 0.019, -sway * 0.7))
    add("fire_flames_orange", MeshData.combine(fl_o), flame_o)
    add("fire_flames_yellow", MeshData.combine(fl_y), flame_y)
    add("fire_embers", MeshData.combine([sphere(0.022, 2).scale(1, 0.6, 1.2).translate(
        gx + float(rng.uniform(-0.08, 0.08)), F + 0.24, fz + float(rng.uniform(-0.28, 0.28))) for _ in range(24)]), ember)

    # round mirror and mantel styling
    my = F + 1.82
    add("art_mirror_glass", cylinder(0.40, 0.012, bevel=0.002, segments=72).rotate(0, 0, 90),
        mat_solid("mirror", (0.72, 0.74, 0.75), metallic=1.0, roughness=0.04), (face + 0.005, my, fz))
    add("art_mirror_ring", torus(0.41, 0.022, major_segs=96, plane="yz"), brass, (face + 0.018, my, fz))
    mtop = F + 1.1625
    add("fire_vase", revolve([(0.001, 0), (0.05, 0), (0.085, 0.09), (0.06, 0.19), (0.028, 0.23), (0.038, 0.27),
                              (0.028, 0.27), (0.02, 0.23), (0.001, 0.2)], segments=40), clay, (face + 0.12, mtop - 0.001, fz - 0.62))
    for i, (dz, h) in enumerate([(0.52, 0.22), (0.64, 0.15)]):
        add(f"fire_candlestick_{i}", revolve([(0.001, 0), (0.05, 0), (0.045, 0.012), (0.012, 0.03), (0.01, h - 0.02),
                                              (0.022, h), (0.001, h)], segments=32), brass, (face + 0.12, mtop - 0.001, fz + dz))
        add(f"fire_candle_{i}", cylinder(0.016, 0.13, bevel=0.004), ceramic, (face + 0.12, mtop + h + 0.063, fz + dz))
        add(f"fire_wick_flame_{i}", revolve([(0.0005, 0), (0.008, 0.012), (0.004, 0.028), (0.0005, 0.042)], segments=20),
            flame_y, (face + 0.12, mtop + h + 0.126, fz + dz))
    book("fire_mantel_book", (face + 0.12, mtop - 0.001, fz - 0.34), 0.17, 0.24, 0.035, (0.20, 0.30, 0.26), 3)

    # log basket beside the hearth
    bx, bz = XL + 0.34, 1.16
    add("fire_basket", revolve([(0.001, 0), (0.19, 0), (0.23, 0.33), (0.20, 0.33), (0.17, 0.03), (0.001, 0.03)], segments=40),
        mat_fabric("canvas", (0.55, 0.40, 0.24), tiling=(6, 3)), (bx, F - 0.001, bz))
    add("fire_basket_rim", torus(0.217, 0.020, major_segs=64), leather, (bx, F + 0.325, bz))
    for i, (dx, dz, tilt) in enumerate([(-0.07, -0.05, 6), (0.07, -0.03, -8), (0.0, 0.08, 4), (-0.01, -0.01, -3)]):
        add(f"fire_basket_log_{i}", cylinder(0.058, 0.44 + 0.02 * i, bevel=0.01).rotate(tilt, 0, tilt),
            bark, (bx + dx, F + 0.25 + 0.01 * i, bz + dz))

    # ---------------- floating shelves (left wall, near corner) ----------------
    def upright_books(prefix, z0, z1, y, seed):
        r = np.random.default_rng(seed)
        cols = [(0.62, 0.28, 0.17), (0.19, 0.27, 0.32), (0.82, 0.74, 0.58), (0.35, 0.40, 0.27), (0.73, 0.52, 0.20)]
        groups = [[] for _ in cols]
        z = z0
        while z < z1:
            t = float(r.uniform(0.026, 0.05))
            h = float(r.uniform(0.18, 0.27))
            d = float(r.uniform(0.14, 0.18))
            k = int(r.integers(len(cols)))
            groups[k].append(box(d, h, t, bevel=0.004).translate(XL + 0.01 + d / 2, y + h / 2 - 0.001, z + t / 2))
            z += t - 0.001
        for k, g in enumerate(groups):
            if g:
                add(f"{prefix}_books_{k}", MeshData.combine(g), mat_solid(f"spine_{k}", cols[k], roughness=0.55))

    for j, y in enumerate((F + 1.05, F + 1.50, F + 1.95)):
        add(f"shelf_board_{j}", box(0.24, 0.035, 0.90, bevel=0.007), walnut, (XL + 0.118, y, -1.34))
        add(f"shelf_board_front_{j}", box(0.24, 0.035, 0.90, bevel=0.007), walnut, (XL + 0.118, y, 1.45))
        top = y + 0.0175
        upright_books(f"shelf_{j}", -1.74 + 0.1 * j, -1.34 + 0.1 * j, top, 20 + j)
        upright_books(f"shelf_front_{j}", 1.06 + 0.22 * ((j + 1) % 2), 1.42 + 0.22 * ((j + 1) % 2), top, 30 + j)
        pz = -1.02 if j != 1 else -1.10
        add(f"shelf_pot_{j}", revolve([(0.001, 0), (0.05, 0), (0.07, 0.11), (0.058, 0.11), (0.045, 0.02), (0.001, 0.02)], segments=32),
            ceramic if j != 1 else clay, (XL + 0.12, top - 0.001, pz))
        add(f"shelf_pot_green_{j}", MeshData.combine([sphere(0.038, 2).translate(
            XL + 0.12 + 0.03 * np.cos(a), top + 0.11 + 0.015 * (a % 2), pz + 0.03 * np.sin(a)) for a in range(6)]), leaf)
        oz = 1.80 if (j + 1) % 2 == 0 else 1.17
        add(f"shelf_orb_{j}", sphere(0.062), ceramic if j == 1 else brass, (XL + 0.12, top + 0.061, oz))

    # ---------------- side table + table lamp ----------------
    lx, lz = -1.53, -1.55
    add("side_table_top", cylinder(0.23, 0.035, bevel=0.01, segments=64), walnut, (lx, F + 0.55, lz))
    add("side_table_stem", cylinder(0.028, 0.53, bevel=0.004), brass, (lx, F + 0.275, lz))
    add("side_table_foot", cylinder(0.17, 0.025, bevel=0.008, segments=48), black, (lx, F + 0.0115, lz))
    st = F + 0.5675
    add("lamp_table_base", revolve([(0.001, 0), (0.07, 0), (0.11, 0.08), (0.095, 0.17), (0.035, 0.23), (0.001, 0.23)], segments=48),
        ceramic, (lx, st - 0.001, lz))
    add("lamp_table_neck", cylinder(0.009, 0.14, bevel=0.002), brass, (lx, st + 0.29, lz))
    add("lamp_table_bulb", sphere(0.04), glow, (lx, st + 0.39, lz))
    add("lamp_table_shade", revolve([(0.17, 0), (0.115, 0.23), (0.108, 0.23), (0.163, 0), (0.17, 0)], segments=64),
        shade, (lx, st + 0.27, lz))
    spokes = [box(0.30, 0.004, 0.004, bevel=0.001).rotate(0, a, 0).translate(lx, st + 0.352, lz) for a in (0, 90)]
    add("lamp_table_spider", MeshData.combine(spokes), brass)

    # ---------------- arc floor lamp ----------------
    add("lamp_arc_base", cylinder(0.17, 0.07, bevel=0.018, segments=56), slate, (1.49, F + 0.034, -1.68))
    pts = [(1.49, F + 0.06, -1.68), (1.50, F + 0.9, -1.69), (1.46, F + 1.65, -1.66),
           (1.22, F + 2.02, -1.45), (0.86, F + 2.05, -1.14), (0.62, F + 1.87, -0.93)]
    add("lamp_arc_pole", tube_path(pts, 0.014, 16, 96), brass)
    ex, ey, ez = pts[-1]
    add("lamp_arc_shade", revolve([(0.018, 0.14), (0.11, 0.115), (0.175, 0), (0.163, 0), (0.10, 0.10), (0.018, 0.125), (0.018, 0.14)],
                                  segments=64), brass, (ex, ey - 0.135, ez))
    add("lamp_arc_socket", cylinder(0.022, 0.06, bevel=0.004), brass, (ex, ey - 0.035, ez))
    add("lamp_arc_bulb", sphere(0.045), glow, (ex, ey - 0.095, ez))

    # ---------------- lounge chair (built facing +Z, then turned) ----------------
    cx, cz, yaw = 1.82, 0.22, -68.0

    def chair(name, mesh, mat):
        add(name, place(mesh, (cx, 0, cz), yaw), mat)

    for k, (dx, dz) in enumerate([(-0.33, -0.30), (0.33, -0.30), (-0.33, 0.32), (0.33, 0.32)]):
        chair(f"chair_leg_{k}", tube_path([(dx * 1.12, F + 0.012, dz * 1.14), (dx * 0.94, F + 0.26, dz * 0.92)], 0.024, 14, 6), walnut)
    chair("chair_frame", box(0.78, 0.09, 0.74, bevel=0.03, bevel_segs=3).translate(0, F + 0.28, 0), walnut)
    chair("chair_seat", cushion(0.62, 0.15, 0.68, radius=0.06, crown=0.03).translate(0, F + 0.39, 0.035), leather)
    chair("chair_back", cushion(0.66, 0.15, 0.56, radius=0.07, crown=0.045).rotate(76, 0, 0).translate(0, F + 0.70, -0.31), leather)
    for side, d in (("l", -1), ("r", 1)):
        chair(f"chair_arm_{side}", box(0.10, 0.075, 0.70, bevel=0.033, bevel_segs=4).translate(d * 0.385, F + 0.575, 0.0), leather)
        for j, z in enumerate((-0.27, 0.27)):
            chair(f"chair_post_{side}{j}", cylinder(0.022, 0.25, bevel=0.004).translate(d * 0.37, F + 0.43, z), walnut)
    chair("chair_pillow", pillow(0.38, 0.36, 0.13, seed=9).rotate(-14, 0, 5).translate(0.02, F + 0.66, -0.15), cream)

    # knitted pouf
    add("pouf_body", revolve([(0.001, 0), (0.22, 0), (0.285, 0.07), (0.29, 0.20), (0.24, 0.29), (0.001, 0.31)], segments=56),
        mat_fabric("knit", (0.62, 0.31, 0.18), tiling=(7, 3)), (-1.33, F + 0.012, 0.62))
    add("pouf_seam", torus(0.291, 0.009, major_segs=72), terra, (-1.33, F + 0.147, 0.62))

    # ---------------- blanket basket, front right ----------------
    kx, kz = 2.20, 1.25
    add("basket_body", revolve([(0.001, 0), (0.20, 0), (0.25, 0.36), (0.22, 0.36), (0.18, 0.03), (0.001, 0.03)], segments=48),
        mat_fabric("canvas", (0.72, 0.58, 0.38), tiling=(8, 3)), (kx, F - 0.001, kz))
    add("basket_rim", torus(0.236, 0.022, major_segs=72), leather, (kx, F + 0.355, kz))
    add("basket_band", torus(0.217, 0.008, major_segs=72), leather, (kx, F + 0.14, kz))
    for i, (m, dx, dz, a) in enumerate([(olive, -0.075, 0.0, 12), (cream, 0.075, -0.01, -10), (terra, 0.0, 0.085, 4)]):
        roll = cylinder(0.072, 0.50, bevel=0.028, bevel_segs=4).rotate(a * 0.5, 0, a)
        at = (kx + dx, F + 0.29 + 0.02 * i, kz + dz)
        add(f"basket_roll_{i}", roll, m, at)
        coil = [(float((0.008 + 0.056 * u) * np.cos(u * 5.5 * np.pi)), 0.249,
                 float((0.008 + 0.056 * u) * np.sin(u * 5.5 * np.pi))) for u in np.linspace(0, 1, 40)]
        add(f"basket_roll_coil_{i}", tube_path(coil, 0.0055, 8, 120).rotate(a * 0.5, 0, a), m, at)
        band = torus(0.0725, 0.006, major_segs=48).translate(0, 0.17, 0).rotate(a * 0.5, 0, a)
        add(f"basket_roll_tie_{i}", band, leather, at)

    # ---------------- switch and sockets ----------------
    brass_dot = mat_metal("brass", roughness=0.35)
    add("wall_switch_plate", box(0.014, 0.12, 0.085, bevel=0.004), trim, (XL + 0.006, F + 1.15, 1.98))
    add("wall_switch_toggle", box(0.016, 0.03, 0.012, bevel=0.003), brass_dot, (XL + 0.019, F + 1.155, 1.98))
    add("wall_socket_plate", box(0.12, 0.085, 0.014, bevel=0.004), trim, (2.20, F + 0.30, ZB + 0.006))
    for k, dx in enumerate((-0.025, 0.025)):
        add(f"wall_socket_pin_{k}", cylinder(0.009, 0.006, bevel=0.0015).rotate(90, 0, 0), soot, (2.20 + dx, F + 0.30, ZB + 0.0145))
    cord = [(1.62, F + 0.03, -1.74), (1.78, F + 0.008, -1.90), (2.05, F + 0.008, -2.02),
            (2.175, F + 0.12, -2.07), (2.175, F + 0.30, -2.072)]
    add("lamp_arc_cord", tube_path(cord, 0.005, 8, 64), black)

    # ---------------- potted fiddle-leaf fig ----------------
    def plant(name, px, pz, height, pot_r, seed, n_leaves):
        r = np.random.default_rng(seed)
        ph = pot_r * 1.8
        add(f"{name}_pot", revolve([(0.001, 0), (pot_r * 0.72, 0), (pot_r, ph), (pot_r * 0.86, ph),
                                    (pot_r * 0.83, ph - 0.05), (0.001, ph - 0.05)], segments=48), clay, (px, F - 0.001, pz))
        add(f"{name}_pot_rim", torus(pot_r * 0.955, 0.016, major_segs=56), clay, (px, F + ph - 0.012, pz))
        add(f"{name}_soil", cylinder(pot_r * 0.85, 0.03, bevel=0.005), soil, (px, F + ph - 0.055, pz))
        trunk = [(px, F + ph - 0.05, pz), (px + 0.035, F + height * 0.55, pz - 0.015), (px, F + height * 0.93, pz + 0.01)]
        woods = [tube_along_curve(Curve3D.catmull_rom(trunk, samples=40), radius=0.022, radius_end=0.008, segments=12)]
        # violin-shaped blade, unit length along +X
        outline = [(0.0, 0.015), (0.16, 0.16), (0.34, 0.19), (0.50, 0.17), (0.70, 0.31), (0.88, 0.27), (1.0, 0.06),
                   (1.0, -0.06), (0.88, -0.27), (0.70, -0.31), (0.50, -0.17), (0.34, -0.19), (0.16, -0.16), (0.0, -0.015)]
        unit = Profile2D.polygon(outline, fillet=0.04)
        leaves = [[], []]
        y0 = F + ph + 0.20
        top = F + height * 0.93
        for i in range(n_leaves):
            t = i / (n_leaves - 1)
            y = y0 + t * (top - y0)
            a = i * 2.39996 + r.uniform(-0.25, 0.25)
            reach = 0.035 + 0.075 * np.sin(np.pi * (0.2 + 0.7 * t))
            frac = float(np.clip((y - trunk[0][1]) / (trunk[2][1] - trunk[0][1]), 0, 1))
            base = (px + 0.035 * np.sin(np.pi * frac), y - 0.03, pz)
            tip = (base[0] + reach * np.cos(a), y + 0.025, pz + reach * np.sin(a))
            woods.append(tube_path([base, tip], 0.0055, 8, 6))
            ln = float(0.23 * r.uniform(0.75, 1.15) * (1.0 - 0.3 * t ** 3))
            blade = extrude(unit, 0.008, bevel=0.0025).scale(ln, 0.6, ln)
            blade = deform_bend(blade, angle_deg=float(r.uniform(-40, -15)), along_axis="x", bend_toward="y")
            v = np.asarray(blade.vertices)
            root = v[v[:, 0] < v[:, 0].min() + 0.006].mean(axis=0)
            blade = blade.translate(*(-root))
            lift = float(r.uniform(-5, 35) + 35 * t ** 2)
            leaves[i % 2].append(blade.rotate(float(r.uniform(-35, 35)), 0, 0).rotate(0, 0, lift)
                                 .rotate(0, float(-np.degrees(a)), 0).translate(*tip))
        add(f"{name}_trunk", MeshData.combine(woods), stem)
        add(f"{name}_leaves_dark", MeshData.combine(leaves[0]), leaf)
        add(f"{name}_leaves_light", MeshData.combine(leaves[1]),
            mat_solid("leaf_light", (0.22, 0.42, 0.13), roughness=0.38))

    plant("plant_fig", -2.12, -1.70, 1.75, 0.20, 3, 72)

    # every part named with the same first word is one assembly; contacts inside it are intended
    names = [p for p in s.parts] if isinstance(s.parts, dict) else [p.name for p in s.parts]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a.split("_")[0] == b.split("_")[0]:
                s.allow_overlap(a, b)
    return s
