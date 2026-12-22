"""40 mm chronograph. Modelled in millimetres, dial facing +Y with 12 o'clock at -Z, then posed upright."""

import numpy as np

from meshwork import *

BLUE = (0.035, 0.085, 0.20)
ORANGE = (0.95, 0.28, 0.04)


def dial_material() -> Material:
    """Sunburst blue with a printed minute track."""
    c = TextureCanvas(2048, 2048, bg=BLUE)
    yy, xx = np.mgrid[0:2048, 0:2048] / 1023.5 - 1.0
    ang, r = np.arctan2(yy, xx), np.hypot(xx, yy)
    burst = 0.80 + 0.30 * np.cos(ang * 2 + 0.9) ** 2 + 0.05 * np.random.default_rng(4).standard_normal(4096)[((ang / np.pi + 1) * 2047).astype(int)]
    base = np.clip(np.array(BLUE) * (burst * (1.12 - 0.45 * r**3))[..., None], 0, 1)
    from PIL import Image, ImageDraw

    c.img = Image.fromarray((base * 255).astype(np.uint8))
    c.draw = ImageDraw.Draw(c.img)
    for i in range(240):
        a = np.radians(i * 1.5)
        r1 = 0.905 if i % 20 == 0 else (0.925 if i % 4 == 0 else 0.945)
        p, q = (np.array([np.sin(a), -np.cos(a)]) * k * 0.5 + 0.5 for k in (r1, 0.965))
        c.line(*p, *q, color=(0.92, 0.93, 0.95), width_px=6 if i % 4 == 0 else 3)
    c.text(0.5, 0.262, "MESHWORK", color=(0.93, 0.94, 0.96), size_px=74)
    c.text(0.5, 0.300, "CHRONOGRAPH", color=(0.80, 0.83, 0.88), size_px=32)
    c.text(0.5, 0.335, "AUTOMATIC", color=ORANGE, size_px=30)
    return c.to_material("sunburst_dial", roughness=0.34, metallic=0.55)


def register_material(labels: tuple[str, str, str, str], ticks: int) -> Material:
    c = TextureCanvas(768, 768, bg=(0.80, 0.81, 0.83))
    for k in range(46):  # azure-cut concentric grooves
        e = 0.03 + k * 0.0102
        c.ellipse(e, e, 1 - e, 1 - e, outline=(0.74, 0.75, 0.78) if k % 2 else (0.85, 0.86, 0.88), width_px=4)
    for i in range(ticks):
        a = 2 * np.pi * i / ticks
        r1 = 0.76 if i % (ticks // 4) == 0 else 0.84
        p, q = (np.array([np.sin(a), -np.cos(a)]) * k * 0.5 + 0.5 for k in (r1, 0.93))
        c.line(*p, *q, color=(0.05, 0.06, 0.09), width_px=9 if i % (ticks // 4) == 0 else 5)
    for text, (u, v) in zip(labels, ((0.5, 0.21), (0.79, 0.5), (0.5, 0.79), (0.21, 0.5))):
        c.text(u, v, text, color=(0.05, 0.06, 0.09), size_px=104)
    return c.to_material(f"register_{labels[0]}", roughness=0.38, metallic=0.35)


def tachymeter_material() -> Material:
    from PIL import Image, ImageDraw, ImageFont

    size = 2048
    img = Image.new("RGB", (size, size), (9, 9, 11))
    font = ImageFont.load_default(size=74)
    for value in (60, 65, 70, 75, 80, 90, 100, 110, 120, 140, 160, 180, 200, 240, 300, 400, 500):
        deg = 360.0 * 60.0 / value
        tile = Image.new("L", (size, size), 0)
        d = ImageDraw.Draw(tile)
        d.text((size / 2, size * 0.0555), str(value), fill=255, font=font, anchor="mm")
        d.ellipse([size / 2 - 7, size * 0.088, size / 2 + 7, size * 0.088 + 14], fill=255)
        img.paste((236, 238, 242), mask=tile.rotate(-deg, resample=Image.BICUBIC))
    mat = mat_from_textures("tachymeter_ceramic", np.asarray(img), roughness=0.30)
    mat.clearcoat, mat.clearcoat_roughness = 1.0, 0.03
    return mat


def hand(points: list[tuple[float, float]], thick: float = 0.22, bevel: float = 0.05) -> MeshData:
    """Outline drawn as (across, towards the tip), laid flat pointing at 12."""
    return extrude(Profile2D.polygon([(-x, -y) for x, y in points]), thick, bevel=bevel, bevel_segs=2)


def build() -> Scene:
    scene = Scene("chronograph")
    mm = 0.001
    pose = mat4_rotate_x(74.0) @ mat4_scale(mm)

    steel = mat_metal("steel", roughness=0.30, tiling=(28, 28))
    polished = mat_solid("polished_steel", (0.86, 0.87, 0.89), metallic=1.0, roughness=0.10)
    lume = mat_solid("lume", (0.86, 0.93, 0.84), roughness=0.55)
    accent = mat_paint("orange_lacquer", ORANGE, roughness=0.15)
    leather = mat_leather("tan", wrap_seams=False, tiling=(26, 26))
    thread = mat_solid("linen_thread", (0.88, 0.83, 0.72), roughness=0.85)

    def add(name: str, mesh: MeshData, mat: Material) -> None:
        # The movement of a watch is a stack of touching parts, so overlaps between them are intended.
        part = scene.add(name, mesh, mat, tags={"watch"})
        part.transform = pose.copy()

    def spin(mesh: MeshData, deg: float) -> MeshData:
        return mesh.rotate(ry=-deg)

    # ---- case
    add("case_mid", revolve([(0, -4.2), (17.2, -4.2), (18.6, -3.7), (19.7, -2.4), (20.0, -0.8), (20.0, 1.1), (19.6, 1.9), (18.9, 2.2), (15.9, 2.2), (15.9, 0.8), (0, 0.8)], segments=160), steel)
    side = [(13.0, 1.5), (17.5, 1.7), (20.8, 0.7), (23.0, -1.6), (23.9, -4.6), (23.4, -5.6), (21.9, -5.5), (20.0, -4.3), (17.0, -3.9), (13.0, -3.9)]
    curve = Curve3D.catmull_rom([(z, y, 0.0) for z, y in side], closed=True, samples=72).points[:, :2]
    lug = extrude(Profile2D.polygon([tuple(p) for p in curve]), 3.0, bevel=0.45, bevel_segs=4, center_y=True).rotate(rx=-90)
    lugs = []
    for sx in (-1, 1):
        for sz in (0, 180):
            lugs.append(lug.rotate(ry=-90 + sz).translate(sx * 11.75, 0, 0))
    add("lugs", MeshData.combine(lugs), polished)
    add("spring_bars", MeshData.combine([cylinder(0.75, 23.0, segments=28).rotate(rz=90).translate(0, -3.4, z) for z in (-21.6, 21.6)]), polished)
    back = revolve([(0, -6.0), (14.8, -6.0), (15.6, -5.6), (17.0, -4.4), (17.0, -4.0), (0, -4.0)], segments=120)
    notch = box(2.6, 0.7, 1.7, bevel=0.15)
    add("caseback", csg_subtract(back, *[notch.translate(0, -6.0, 13.6).rotate(ry=a) for a in range(0, 360, 60)]), polished)
    c = TextureCanvas(1024, 1024, bg=(0.62, 0.63, 0.65))
    for k in range(60):  # brushed rings around the engraving
        e = 0.02 + k * 0.008
        c.ellipse(e, e, 1 - e, 1 - e, outline=(0.58, 0.59, 0.61) if k % 2 else (0.66, 0.67, 0.69), width_px=5)
    for v, text, px in ((0.36, "MESHWORK", 96), (0.50, "CALIBRE MW-01", 60), (0.59, "SAPPHIRE  316L STEEL", 48), (0.67, "10 ATM", 48)):
        c.text(0.5, v, text, color=(0.16, 0.16, 0.18), size_px=px)
    add("caseback_plate", cylinder(11.6, 0.3, segments=96).rotate(rx=180).translate(0, -6.05, 0).with_uv("planar_y"), c.to_material("engraved_steel", roughness=0.28, metallic=0.95))

    # ---- bezel, crystal
    add("bezel", revolve([(16.1, 2.0), (19.3, 2.0), (19.7, 2.4), (19.7, 3.1), (19.3, 3.7), (18.9, 4.0), (18.75, 3.65), (16.65, 4.05), (16.5, 4.35), (16.1, 4.35), (16.1, 2.0)], segments=180), polished)
    add("tachymeter", revolve([(16.7, 3.4), (18.8, 3.4), (18.8, 3.85), (16.7, 4.25), (16.7, 3.4)], segments=180).with_uv("planar_y"), tachymeter_material())
    dome = [(r, 4.4 + 1.5 * (1 - (r / 16.0) ** 2)) for r in np.linspace(0, 15.6, 18)]
    under = [(r, 3.3 + 1.2 * (1 - (r / 16.0) ** 2)) for r in np.linspace(15.9, 0, 18)]
    crystal = mat_glass((0.985, 0.99, 0.995), alpha=0.16, roughness=0.02, ior=1.45)
    add("crystal", revolve([*dome, (15.95, 4.25), *under], segments=128), crystal)
    add("rehaut", revolve([(15.3, 1.2), (16.2, 1.2), (16.2, 3.4), (15.9, 3.4), (15.3, 1.2)], segments=160), steel)

    # ---- dial
    add("dial", cylinder(15.5, 0.5, segments=160).translate(0, 1.0, 0).with_uv("planar_y"), dial_material())
    top = 1.25
    registers = {"3": ((7.4, 0.0), ("30", "10", "20", ""), 30, 118), "6": ((0.0, 7.4), ("12", "3", "6", "9"), 12, 305), "9": ((-7.4, 0.0), ("60", "15", "30", "45"), 60, 42)}
    for key, ((x, z), labels, ticks, angle) in registers.items():
        add(f"sub_dial_{key}", cylinder(3.75, 0.12, segments=96).translate(x, top + 0.03, z).with_uv("planar_y"), register_material(labels, ticks))
        add(f"sub_ring_{key}", revolve([(3.65, 0), (4.05, 0), (4.05, 0.22), (3.85, 0.30), (3.65, 0.16), (3.65, 0)], segments=96).translate(x, top - 0.02, z), polished)
        pin = MeshData.combine([hand([(-0.13, -0.9), (0.13, -0.9), (0.16, 0), (0.05, 2.9), (-0.05, 2.9), (-0.16, 0)], 0.10, 0.02), cylinder(0.36, 0.22, segments=32, bevel=0.05).translate(0, 0.05, 0)])
        add(f"sub_hand_{key}", spin(pin, angle).translate(x, top + 0.22, z), accent if key == "3" else polished)

    # ---- applied markers, skipping the registers
    frame = box(0.95, 0.55, 2.9, bevel=0.12, bevel_segs=3)
    fill = box(0.50, 0.12, 2.3, bevel=0.04)
    spots = [(h * 30.0, 0.0) for h in (1, 2, 4, 5, 7, 8, 10, 11)] + [(0.0, -0.72), (0.0, 0.72)]
    place = [pose @ mat4_rotate_y(-deg) @ mat4_translate(dx, top + 0.2, -12.2) for deg, dx in spots]
    scene.add_instances("indices", [("frame", frame, polished)], place)
    scene.add_instances("lume", [("fill", fill, lume)], [m @ mat4_translate(0, 0.26, 0) for m in place])

    # ---- hands
    def baton(length: float, w: float) -> MeshData:
        return hand([(-w * 0.55, -2.6), (w * 0.55, -2.6), (w, length * 0.72), (0, length), (-w, length * 0.72)], 0.26, 0.09)

    for name, length, w, y, deg in (("hour", 8.3, 0.62, 1.95, 305.0), ("minute", 12.7, 0.52, 2.30, 52.0)):
        add(f"hand_{name}", spin(baton(length, w), deg).translate(0, y, 0), polished)
        strip = hand([(-w * 0.34, length * 0.30), (w * 0.34, length * 0.30), (w * 0.52, length * 0.70), (0, length * 0.86), (-w * 0.52, length * 0.70)], 0.08, 0.015)
        add(f"hand_{name}_lume", spin(strip, deg).translate(0, y + 0.22, 0), lume)
    sweep_hand = MeshData.combine([
        hand([(-0.16, -4.2), (0.16, -4.2), (0.13, 0), (0.045, 14.2), (-0.045, 14.2), (-0.13, 0)], 0.12, 0.02),
        cylinder(0.75, 0.16, segments=40, bevel=0.03).translate(0, 0.06, 3.6),
    ])
    add("hand_seconds", spin(sweep_hand, 188.0).translate(0, 2.66, 0), accent)
    add("hand_hub", cylinder(0.85, 1.9, segments=48, bevel=0.12, bevel_segs=3).translate(0, 2.1, 0), polished)

    # ---- crown and pushers on the 3 o'clock flank
    flutes = [(np.cos(a) * r, np.sin(a) * r) for i in range(36) for a, r in (((i + 0.0) / 36 * 2 * np.pi, 3.15), ((i + 0.3) / 36 * 2 * np.pi, 3.15), ((i + 0.5) / 36 * 2 * np.pi, 2.9), ((i + 0.8) / 36 * 2 * np.pi, 2.9))]
    crown = MeshData.combine([
        extrude(Profile2D.polygon(flutes), 3.0, bevel=0.25, bevel_segs=3).translate(0, 1.3, 0),
        cylinder(2.3, 1.9, segments=48).translate(0, 0.6, 0),
        cylinder(1.9, 0.5, segments=48, bevel=0.15).translate(0, 4.4, 0),
    ])
    add("crown", crown.rotate(rz=-90).translate(19.4, -1.0, 0), polished)
    push = MeshData.combine([
        cylinder(1.35, 2.2, segments=40).translate(0, 0.8, 0),
        cylinder(1.75, 0.8, segments=48, bevel=0.15).translate(0, 1.5, 0),
        cylinder(2.05, 1.9, segments=48, bevel=0.35, bevel_segs=4).translate(0, 3.0, 0),
    ]).rotate(rz=-90).translate(19.0, -0.9, 0)
    add("pushers", MeshData.combine([push.rotate(ry=a) for a in (29.0, -29.0)]), polished)

    # ---- strap: one padded loop around an invisible wrist, thinner towards the clasp
    path = [(0, -2.7, 20.5), (0, -3.7, 23.2), (0, -7.4, 26.4), (0, -15, 28.9), (0, -27, 28.4), (0, -40, 21.0), (0, -46, 8.0), (0, -47, 0)]
    loop = Curve3D.catmull_rom(path + [(x, y, -z) for x, y, z in path[-2::-1]], samples=140)
    axis = loop.frame_at(0.5)
    wide_first = abs(float(axis.normal[0])) > 0.5

    def section(w: float, t: float) -> Profile2D:
        return Profile2D.rect(w, t, fillet=t * 0.42) if wide_first else Profile2D.rect(t, w, fillet=t * 0.42)

    stops = [(0.0, section(20.0, 3.6)), (0.06, section(20.0, 4.0)), (0.22, section(19.0, 3.0)), (0.5, section(18.0, 2.4)), (0.78, section(19.0, 3.0)), (0.94, section(20.0, 4.0)), (1.0, section(20.0, 3.6))]
    add("strap", loft_along_curve(loop, stops, samples=140, resample_count=48), leather)
    stitch = capsule(0.24, 1.35, segments=10, rings=4)
    marks = []
    for t in np.concatenate([np.linspace(0.055, 0.42, 26), np.linspace(0.58, 0.945, 26)]):
        fr = loop.frame_at(float(t))
        out = np.array([0.0, *(np.asarray(fr.origin) - np.array([0, -24, 0]))[1:]])
        out /= np.linalg.norm(out)
        n = np.cross(fr.tangent, [1.0, 0.0, 0.0])
        n = n if n @ out > 0 else -n
        near = min(t, 1 - t)
        half_t = np.interp(near, [0, 0.06, 0.22, 0.5], [1.8, 2.0, 1.5, 1.2])
        half_w = np.interp(near, [0, 0.06, 0.22, 0.5], [10.0, 10.0, 9.5, 9.0]) - 1.7
        for sx in (-1, 1):
            m = mat4_from_frame(np.asarray(fr.origin) + n * half_t + np.array([sx * half_w, 0, 0]), np.cross(fr.tangent, n), fr.tangent, n)
            marks.append(pose @ m)
    scene.add_instances("stitches", [("thread", stitch, thread)], marks)
    clasp = Profile2D.rect(21.0, 6.0, fillet=1.4).subtract(Profile2D.rect(18.3, 3.2, fillet=0.8))
    add("buckle", extrude(clasp, 11.0, bevel=0.4, bevel_segs=3, center_y=True).rotate(rx=90).translate(0, -47.0, 0), polished)

    add("clasp_buttons", MeshData.combine([box(1.0, 1.7, 4.2, bevel=0.3, bevel_segs=3).translate(x, -47.0, 0) for x in (-10.7, 10.7)]), steel)
    add("clasp_plate", box(15.5, 0.5, 8.2, bevel=0.18, bevel_segs=3).translate(0, -50.05, 0), steel)

    names = list(scene.parts)
    for name in names:
        scene.parts[name].allow_overlap_with.update(n for n in names if n != name)
    scene.ground_all(0.0)
    return scene
