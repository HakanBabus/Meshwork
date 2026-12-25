"""Small wooden fishing boat, bow towards +Z. Waterline is y = 0.62."""
import math
import numpy as np
from meshwork import *

LEN = 7.4


def half(t):
    """Half beam at the sheer, t = 0 stern to 1 bow."""
    return 1.26 * (0.80 + 0.20 * min(1, t / 0.35)) * (1 - max(0, (t - 0.45) / 0.55) ** 2.3) + 0.03


def sheer(t):
    return 1.42 + 0.16 * (1 - t) ** 2 + 0.72 * t ** 2.6


def keel(t):
    return 0.02 + 0.10 * (1 - t) ** 3 + 0.95 * max(0, (t - 0.72) / 0.28) ** 2.2


def hull(top=0.0, inset=0.0, low=None, y0=0.0, y1=1.0, stations=44, out=0.0):
    """Closed hull skin between two height fractions of the section."""
    rows = []
    m = 15
    for t in np.linspace(0.0, 1.0, stations):
        b, sh, k = half(t) - inset, sheer(t) + top, keel(t) + inset
        b = max(b, 0.012)
        side = []
        for u in np.linspace(y0, y1, m):
            fl = 0.42 + 0.58 * t
            w = b * (1 - (1 - u) ** (2.9 - 1.3 * t)) ** (0.62 + 0.25 * t) if u < 1 else b
            lap = 0.012 * ((u * 9) % 1.0) * (inset == 0)
            y = k + (sh - k) * u
            side.append((w + out + lap * (u < 1), max(y, low) if low is not None else y))
        z = -LEN / 2 + LEN * t + 0.45 * t ** 4 * 0.5
        rake = lambda y: 0.22 * t ** 6 * (y - 1.0)
        ring = [(-w, y, z + rake(y)) for w, y in side[::-1]] + [(w, y, z + rake(y)) for w, y in side]
        rows.append(ring)
    n = len(rows[0])
    v = np.array([p for r in rows for p in r])
    c0, c1 = v[:n].mean(0), v[-n:].mean(0)
    v = np.vstack([v, [c0], [c1]])
    i, j = np.arange(n), (np.arange(n) + 1) % n
    f = [np.stack([0 * i + len(v) - 2, i, j], 1), np.stack([0 * i + len(v) - 1, (len(rows) - 1) * n + j, (len(rows) - 1) * n + i], 1)]
    for a in range(len(rows) - 1):
        p, q = a * n, (a + 1) * n
        f += [np.stack([p + i, q + j, p + j], 1), np.stack([p + i, q + i, q + j], 1)]
    return MeshData(v, np.vstack(f), crease_angle=32.0).fix_winding()


def rail(off, dy, prof, t1=0.985):
    pts = lambda sd: [(sd * (half(t) + off + (0.06 * t ** 5 if dy < 0 else 0)), sheer(t) + dy, -LEN / 2 + LEN * t + 0.225 * t ** 4) for t in np.linspace(0.0, t1, 26)]
    return MeshData.combine([sweep(prof, Curve3D.catmull_rom(pts(sd), samples=40), up=(0, 1, 0)) for sd in (-1, 1)])


def build() -> Scene:
    s = Scene("fishing_boat")
    names = []

    def A(name, mesh, mat, x=0.0, y=0.0, z=0.0):
        s.add(name, mesh.translate(x, y, z), mat, allow_overlap_with=set(names))
        names.append(name)

    blue = mat_paint("hull_blue", (0.035, 0.17, 0.30), roughness=0.45, metallic=0.0)
    redp = mat_paint("antifouling", (0.45, 0.07, 0.045), roughness=0.7, metallic=0.0)
    cream = mat_paint("cream", (0.80, 0.74, 0.60), roughness=0.5, metallic=0.0)
    orange = mat_paint("roof_orange", (0.72, 0.24, 0.05), roughness=0.5, metallic=0.0)
    wood = mat_wood("oak", tiling=(1, 1))
    dark = mat_wood("dark_timber", tiling=(1, 1))
    brass = mat_metal("brass")
    steel = mat_metal("steel")
    rubber = mat_rubber()
    warm = mat_emissive("cabin_glow", (1.0, 0.66, 0.30), 3.0)
    rope = mat_solid("rope", (0.60, 0.49, 0.31), roughness=0.95)

    full = hull()
    inner = csg_intersect(hull(top=0.6, inset=0.085), box(4, 2.0, 12).translate(0, 1.05 + 1.0, 6 - LEN / 2 + 0.11))
    shell_ = csg_subtract(full, inner)
    A("hull", csg_intersect(shell_, box(4, 4, 12).translate(0, 0.60 + 2.0, 0)), blue)
    A("hull_bottom", csg_intersect(shell_, box(4, 4, 12).translate(0, 0.601 - 2.0, 0)), redp)
    A("deck", MeshData.combine([csg_intersect(box(0.155, 0.05, 7.2, bevel=0.006).translate(-1.2 + 0.16 * k, 1.062, 0), hull(top=0.6, inset=0.07)) for k in range(1, 15)]), wood)
    A("gunwale", rail(-0.03, 0.02, Profile2D.rect(0.17, 0.06, fillet=0.015)), wood)
    A("rub_rail", rail(0.035, -0.20, Profile2D.rect(0.075, 0.095, fillet=0.02)), cream)
    A("stem_post", sweep(Profile2D.rect(0.10, 0.14, fillet=0.02), Curve3D.catmull_rom([(0, 0.36, 3.12), (0, 0.62, 3.52), (0, 1.0, 3.88), (0, 1.6, 4.05), (0, 2.42, 4.22)]), samples=20), dark)
    A("transom_cap", box(2.05, 0.07, 0.17, bevel=0.015), wood, 0, 1.60, -LEN / 2 + 0.05)
    A("frames", MeshData.combine([box(0.06, 0.40 + 0.25 * t ** 2, 0.07, bevel=0.01).translate(sd * (half(t) - 0.10), 1.27 + 0.18 * t ** 2, -LEN / 2 + LEN * t + 0.2 * t ** 4) for t in (0.1, 0.22, 0.34, 0.46, 0.55) for sd in (-1, 1)]), wood)

    # wheelhouse
    wz, wy = -1.35, 1.06
    body = box(1.36, 1.98, 1.45, bevel=0.03).translate(0, 0.99, 0)
    cuts = [box(0.50, 0.58, 3).translate(sx * 0.32, 1.42, 0) for sx in (-1, 1)] + [box(3, 0.58, 0.86).translate(0, 1.42, 0.08)] + [box(1.20, 1.80, 1.29).translate(0, 1.0, 0)]
    A("wheelhouse", csg_subtract(body, *cuts), cream, 0, wy, wz)
    A("wheelhouse_glow", box(1.0, 0.66, 1.08, bevel=0.02), warm, 0, wy + 1.42, wz)
    A("wheelhouse_glow_stand", box(0.9, 1.15, 0.9, bevel=0.02), dark, 0, wy + 0.57, wz)
    fr = [csg_subtract(box(0.60, 0.68, 0.05, bevel=0.01), box(0.48, 0.56, 0.3)).translate(sx * 0.32, 1.42, sz * 0.73) for sx in (-1, 1) for sz in (-1, 1)]
    fr += [csg_subtract(box(0.05, 0.68, 0.96, bevel=0.01), box(0.3, 0.56, 0.84)).translate(sx * 0.685, 1.42, 0.08) for sx in (-1, 1)] + [box(0.03, 0.58, 0.04, bevel=0.005).translate(sx * 0.685, 1.42, 0.08) for sx in (-1, 1)]
    A("wheelhouse_frames", MeshData.combine(fr), wood, 0, wy, wz)
    A("wheelhouse_panels", MeshData.combine([box(0.03, 0.055, 1.42, bevel=0.008).translate(sx * 0.69, y, 0) for sx in (-1, 1) for y in (0.10, 0.36, 0.62, 0.88)] + [box(1.32, 0.055, 0.03, bevel=0.008).translate(0, y, 0.735) for y in (0.10, 0.36, 0.62, 0.88)]), orange, 0, wy, wz)
    A("wheelhouse_roof", MeshData.combine([sweep(Profile2D.rect(0.07, 1.85, fillet=0.02), Curve3D.arc(3.2, 75, 105, plane="xy", center=(0, -1.10, 0.06)), samples=20)]) if False else MeshData.combine([box(1.66, 0.07, 1.86, bevel=0.025).translate(0, 2.00, 0.10), box(1.42, 0.06, 1.62, bevel=0.025).translate(0, 2.06, 0.10)]), orange, 0, wy, wz)
    A("roof_rail", MeshData.combine([tube_along_curve(Curve3D.polyline([(sx * 0.62, 2.20, -0.6), (sx * 0.62, 2.20, 0.8)]), radius=0.016) for sx in (-1, 1)] + [cylinder(0.014, 0.16, segments=10).translate(sx * 0.62, 2.13, z) for sx in (-1, 1) for z in (-0.55, 0.1, 0.75)]), brass, 0, wy, wz)
    A("exhaust", MeshData.combine([cylinder(0.055, 0.9, segments=20).translate(0, 0.45, 0), tube(0.085, 0.06, 0.16, segments=20, bevel=0.01).translate(0, 0.86, 0)]), steel, 0.42, wy + 2.05, wz - 0.45)
    ring = torus(0.24, 0.055, major_segs=36, minor_segs=14, plane="yz")
    A("life_ring", ring, orange, 0.72, wy + 0.62, wz - 0.42)
    A("life_ring_bands", MeshData.combine([box(0.125, 0.07, 0.13, bevel=0.012).translate(0, 0.24, 0).rotate(k * 90, 0, 0) for k in range(4)]), cream, 0.72, wy + 0.62, wz - 0.42)

    # mast, boom, rigging
    mz = -0.15
    A("mast", MeshData.combine([cylinder(0.065, 4.05, radius_top=0.04, segments=20).translate(0, 2.02, 0), sphere(0.06, subdivisions=2).translate(0, 4.07, 0)]), wood, 0, 1.05, mz)
    A("boom", tube_along_curve(Curve3D.line((0, 2.0, mz), (0, 3.35, 2.45)), radius=0.042), wood)
    bow, st = (0, 2.40, 3.95), (0, 1.64, -3.62)
    top = (0, 5.02, mz)
    A("rigging", MeshData.combine([tube_along_curve(Curve3D.line(a, b), radius=0.010, segments=8) for a, b in ((top, bow), ((0, 5.0, mz - 0.01), st), ((0, 4.86, mz), (0, 3.35, 2.45)), ((0, 3.33, 2.43), (0, 2.45, 2.43)), ((0.02, 4.94, mz), (1.18, 1.52, -0.45)), ((-0.02, 4.90, mz), (-1.18, 1.52, -0.47)))]), steel)
    A("lantern", MeshData.combine([revolve([(0, 0.27), (0.115, 0.23), (0.12, 0.20), (0, 0.20)], segments=24), cylinder(0.10, 0.04, segments=24, bevel=0.01)] + [cylinder(0.010, 0.22, segments=8).translate(0.085 * math.cos(q), 0.10, 0.085 * math.sin(q)) for q in np.arange(4) * math.pi / 2] + [box(0.03, 0.03, 0.20, bevel=0.005).translate(0, 0.0, -0.10)]), brass, 0, 4.35, mz + 0.21)
    A("lantern_light", capsule(0.062, 0.19), warm, 0, 4.455, mz + 0.21)

    # working gear
    A("winch", MeshData.combine([cylinder(0.15, 0.62, segments=28, bevel=0.01).rotate(0, 0, 90)] + [cylinder(0.24, 0.05, segments=32, bevel=0.012).rotate(0, 0, 90).translate(x, 0, 0) for x in (-0.33, 0.33)] + [box(0.07, 0.52, 0.30, bevel=0.012).translate(x, -0.17, 0) for x in (-0.42, 0.42)]), steel, 0, 1.49, 1.75)
    A("winch_rope", MeshData.combine([torus(0.165, 0.022, major_segs=28, minor_segs=8, plane="yz").translate(-0.27 + 0.045 * k, 0, 0) for k in range(13)]), rope, 0, 1.49, 1.75)
    cr = []
    for x, y, z, r in ((-0.58, 1.09, 0.80, 6), (-0.56, 1.38, 0.78, -5), (0.62, 1.09, 0.72, -8)):
        one = [box(0.62, 0.075, 0.025, bevel=0.005).translate(0, 0.05 + 0.10 * k, sz * 0.21) for k in range(3) for sz in (-1, 1)] + [box(0.025, 0.075, 0.42, bevel=0.005).translate(sx * 0.30, 0.05 + 0.10 * k, 0) for k in range(3) for sx in (-1, 1)] + [box(0.045, 0.31, 0.045, bevel=0.005).translate(sx * 0.275, 0.155, sz * 0.185) for sx in (-1, 1) for sz in (-1, 1)] + [box(0.60, 0.03, 0.42, bevel=0.005).translate(0, 0.02, 0)]
        cr.append(MeshData.combine(one).rotate(0, r, 0).translate(x, y - 0.01, z))
    A("crates", MeshData.combine(cr), dark)
    A("net_pile", MeshData.combine([torus(0.36 - 0.035 * k, 0.055, major_segs=40, minor_segs=10).translate(0.03 * math.sin(k * 2), 1.125 + 0.07 * k, 0.03 * math.cos(k * 3)) for k in range(5)] + [cylinder(0.34, 0.22, segments=24, bevel=0.05).translate(0, 1.18, 0)]), rope, 0, 0, -2.85)
    A("net_floats", MeshData.combine([sphere(0.085, subdivisions=2).translate(0.36 * math.cos(q), 1.26 + 0.05 * math.sin(q * 3), 0.36 * math.sin(q)) for q in np.arange(9) * 2 * math.pi / 9]), orange, 0, 0, -2.85)
    ty = []
    for t in (0.18, 0.42, 0.64):
        for sd in (-1, 1):
            ty.append(torus(0.19, 0.068, major_segs=32, minor_segs=14, plane="yz").rotate(0, -sd * (22 if t > 0.6 else 0), 0).translate(sd * (half(t) + 0.10), sheer(t) - 0.40, -LEN / 2 + LEN * t))
    A("tyres", MeshData.combine(ty), rubber)
    A("tyre_ropes", MeshData.combine([tube_along_curve(Curve3D.catmull_rom([(sd * (half(t) + 0.10), sheer(t) - 0.22, -LEN / 2 + LEN * t), (sd * (half(t) + 0.09), sheer(t) - 0.08, -LEN / 2 + LEN * t), (sd * (half(t) - 0.04), sheer(t) + 0.055, -LEN / 2 + LEN * t)]), radius=0.014, segments=8) for t in (0.18, 0.42, 0.64) for sd in (-1, 1)]), rope)
    A("bitts", MeshData.combine([cylinder(0.05, 0.42, segments=18, bevel=0.01).translate(x, 0.21, 0) for x in (-0.13, 0.13)] + [cylinder(0.03, 0.5, segments=14, bevel=0.01).rotate(0, 0, 90).translate(0, 0.26, 0)]), dark, 0, 1.06, 2.55)
    s.ground_all(0.0)
    return s
