"""Upright arcade cabinet, about 24k triangles. Player side faces +Z; the side outline is drawn as (z, y)."""

import math

import numpy as np

from meshwork import *

OUTLINE = [(-0.40, 0.04), (0.28, 0.04), (0.33, 0.80), (0.40, 0.88), (0.40, 0.95), (0.14, 1.04), (0.02, 1.43), (0.20, 1.50), (0.22, 1.76), (0.17, 1.80), (-0.26, 1.80), (-0.40, 1.52)]
UPRIGHT = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)  # extrusion axis to +X
INSET, WIDTH = 0.022, 0.65
CYAN, PINK, GOLD = (0.10, 0.85, 1.0), (1.0, 0.16, 0.55), (1.0, 0.76, 0.16)


def on_face(a: int, b: int, away: float = 0.0) -> np.ndarray:
    """Frame at the middle of outline edge a-b: +Y runs up the edge, +Z faces outwards from the inset body."""
    (z0, y0), (z1, y1) = OUTLINE[a], OUTLINE[b]
    up = np.array([0.0, y1 - y0, z1 - z0]) / math.hypot(y1 - y0, z1 - z0)
    normal = np.cross([1.0, 0.0, 0.0], up)
    frame = np.eye(4)
    frame[:3, 1], frame[:3, 2] = up, normal
    frame[:3, 3] = np.array([0.0, (y0 + y1) / 2, (z0 + z1) / 2]) + normal * (away - INSET)
    return frame


def stars(c: TextureCanvas, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    for u, v, s in rng.random((n, 3)):
        r = 0.0008 + 0.0016 * s
        c.ellipse(u - r, v - r, u + r, v + r, fill=(0.6 + 0.4 * s,) * 3)


def poly(c: TextureCanvas, pts, fill) -> None:
    w, h = c.img.size
    c.draw.polygon([(u * w, v * h) for u, v in pts], fill=tuple(int(255 * x) for x in fill))


INVADER = ["..X.....X..", "...X...X...", "..XXXXXXX..", ".XX.XXX.XX.", "XXXXXXXXXXX", "X.XXXXXXX.X", "X.X.....X.X", "...XX.XX..."]


def invader(c: TextureCanvas, u: float, v: float, px: float, color, aspect: float = 1.0) -> None:
    for j, row in enumerate(INVADER):
        for i, ch in enumerate(row):
            if ch == "X":
                c.rect(u + i * px, v + j * px * aspect, u + (i + 1.05) * px, v + (j + 1.05) * px * aspect, fill=color)


def screen_art() -> Material:
    c = TextureCanvas(1024, 768, bg=(0.004, 0.006, 0.03))
    stars(c, 140, 3)
    c.text(0.17, 0.06, "1UP  018450", color=PINK, size_px=38)
    c.text(0.76, 0.06, "HI  096200", color=GOLD, size_px=38)
    for row, color in enumerate((PINK, GOLD, CYAN, CYAN)):
        for col in range(8):
            invader(c, 0.10 + col * 0.103, 0.16 + row * 0.105, 0.0058, color, 4 / 3)
    for x in (0.16, 0.38, 0.60, 0.82):
        poly(c, [(x - 0.05, 0.80), (x - 0.03, 0.745), (x + 0.03, 0.745), (x + 0.05, 0.80), (x + 0.025, 0.80), (x, 0.775), (x - 0.025, 0.80)], (0.2, 0.95, 0.4))
    poly(c, [(0.47, 0.92), (0.47, 0.895), (0.492, 0.885), (0.5, 0.855), (0.508, 0.885), (0.53, 0.895), (0.53, 0.92)], (0.95, 0.98, 1.0))
    c.rect(0.498, 0.66, 0.502, 0.72, fill=GOLD)
    c.text(0.5, 0.965, "CREDIT 02", color=(0.8, 0.85, 1.0), size_px=30)
    for y in range(0, 768, 4):  # scanlines
        c.draw.line([(0, y), (1024, y)], fill=(0, 0, 4), width=1)
    mat = c.to_material("crt_picture", roughness=0.4, emissive=(1.0, 1.0, 1.0))
    mat.emissive_strength = 2.2
    return mat


def marquee_art() -> Material:
    c = TextureCanvas(1536, 600, bg=(0.05, 0.01, 0.16))
    for i in range(60):
        t = i / 59
        c.rect(0, t * 0.62, 1, t * 0.62 + 0.02, fill=(0.05 + 0.75 * t**2, 0.01 + 0.10 * t, 0.20 + 0.25 * t))
    c.ellipse(0.36, 0.10, 0.64, 0.82, fill=GOLD)
    for k in range(5):
        c.rect(0.34, 0.40 + k * 0.06, 0.66, 0.40 + k * 0.06 + 0.008 + 0.004 * k, fill=(0.62, 0.10, 0.36))
    c.rect(0, 0.64, 1, 1, fill=(0.03, 0.01, 0.10))
    for k in range(-14, 15):
        c.line(0.5 + k * 0.035, 0.64, 0.5 + k * 0.16, 1.0, color=CYAN, width_px=3)
    for v in (0.64, 0.68, 0.74, 0.83, 0.95):
        c.line(0, v, 1, v, color=CYAN, width_px=3)
    for off, col in ((0.006, (0.05, 0.0, 0.12)), (0.0, (1.0, 1.0, 1.0))):
        c.text(0.5 + off, 0.47 + off * 2, "MESH RAIDERS", color=col, size_px=190)
    mat = c.to_material("marquee_art", roughness=0.25, emissive=(1.0, 1.0, 1.0))
    mat.emissive_strength = 1.7
    return mat


def side_art(mirrored: bool) -> Material:
    """Drawn as (depth, height); flipped because planar_y puts z = 0 at the top of the image."""
    from PIL import ImageOps

    c = TextureCanvas(1024, 2048, bg=(0.018, 0.016, 0.045))
    stars(c, 160, 8)
    for k, col in enumerate((PINK, (1.0, 0.42, 0.18), GOLD, CYAN)):
        o = k * 0.032
        poly(c, [(0, 0.74 - o), (0.42, 0.56 - o), (1, 0.18 - o), (1, 0.205 - o), (0.42, 0.585 - o), (0, 0.765 - o)], col)
    invader(c, 0.22, 0.24, 0.036, CYAN, 0.5)
    invader(c, 0.50, 0.68, 0.028, PINK, 0.5)
    c.img = ImageOps.flip(ImageOps.mirror(c.img) if mirrored else c.img)
    return c.to_material("side_art_left" if mirrored else "side_art_right", roughness=0.32)


def panel_art() -> Material:
    c = TextureCanvas(1536, 700, bg=(0.03, 0.025, 0.07))
    for k, col in enumerate((PINK, GOLD, CYAN)):
        c.rect(0, 0.90 + k * 0.03, 1, 0.92 + k * 0.03, fill=col)
    for u, label, col in ((0.25, "PLAYER 1", PINK), (0.75, "PLAYER 2", CYAN)):
        c.rect(u - 0.215, 0.20, u + 0.215, 0.82, outline=col, line_px=6)
        c.rect(u - 0.09, 0.15, u + 0.09, 0.25, fill=(0.03, 0.025, 0.07))
        c.text(u, 0.20, label, color=col, size_px=52)
    return c.to_material("panel_art", roughness=0.35)


def build() -> Scene:
    scene = Scene("arcade_cabinet")
    black = mat_solid("black_laminate", (0.018, 0.018, 0.021), roughness=0.42)
    satin = mat_solid("satin_black_metal", (0.03, 0.03, 0.034), metallic=0.6, roughness=0.38)
    trim = mat_paint("t_molding_red", (0.80, 0.03, 0.06), roughness=0.25)
    chrome = mat_solid("chrome", (0.90, 0.91, 0.93), metallic=1.0, roughness=0.08)
    rubber = mat_solid("rubber", (0.02, 0.02, 0.02), roughness=0.8)
    red, blue, white = (mat_paint(n, c, roughness=0.18) for n, c in (("plastic_red", (0.85, 0.03, 0.05)), ("plastic_blue", (0.03, 0.20, 0.85)), ("plastic_white", (0.86, 0.86, 0.84))))

    def put(name: str, mesh: MeshData, mat: Material, frame: np.ndarray) -> None:
        scene.add(name, mesh, mat).transform = frame.copy()

    # ---- body
    side = Profile2D.polygon(OUTLINE).offset(-0.018, quad_segs=5).offset(0.018, quad_segs=5)
    core = Profile2D.polygon(OUTLINE).offset(-INSET)
    put("cabinet_core", extrude(core, WIDTH - 0.04, center_y=True), black, UPRIGHT)
    edge = side.offset(0.0012).subtract(side.offset(-0.006))
    decal = extrude(side.offset(-0.008), 0.0012, center_y=True).with_uv("planar_y")
    for tag, sx in (("left", -1), ("right", 1)):
        put(f"side_{tag}", extrude(side, 0.018, bevel=0.002, bevel_segs=1, center_y=True), black, mat4_translate(sx * (WIDTH / 2 - 0.011), 0, 0) @ UPRIGHT)
        put(f"side_art_{tag}", decal, side_art(tag == "left"), mat4_translate(sx * (WIDTH / 2 - 0.0017), 0, 0) @ UPRIGHT)
        put(f"t_molding_{tag}", extrude(edge, 0.0205, center_y=True), trim, mat4_translate(sx * (WIDTH / 2 - 0.0103), 0, 0) @ UPRIGHT)

    # ---- marquee
    put("marquee", decal_plate(0.604, 0.225, 0.006), marquee_art(), on_face(7, 8, 0.002))
    rail = [box(0.606, 0.014, 0.016, bevel=0.003).translate(0, y, 0) for y in (-0.119, 0.119)]
    put("marquee_rails", MeshData.combine(rail), chrome, on_face(7, 8, 0.004))

    # ---- monitor: bezel, curved picture tube, smoked cover glass
    frame = Profile2D.rect(0.604, 0.396).subtract(Profile2D.rect(0.436, 0.330, fillet=0.030))
    put("screen_bezel", extrude(frame, 0.020, bevel=0.005, bevel_segs=2, center_y=True).rotate(rx=90), satin, on_face(5, 6, 0.012))
    put("crt", decal_plate(0.434, 0.328, 0.002), screen_art(), on_face(5, 6, 0.0025))
    put("bezel_light_strip", MeshData.combine([capsule(0.0022, 0.30, segments=10, rings=3).translate(x, 0, 0) for x in (-0.255, 0.255)]), mat_emissive("neon_pink", PINK, 3.0), on_face(5, 6, 0.0235))
    glass = mat_glass((0.93, 0.95, 0.97), alpha=0.12, roughness=0.03)
    put("cover_glass", box(0.452, 0.346, 0.003, bevel=0.0008), glass, on_face(5, 6, 0.0245))

    # ---- control panel, controls standing on its surface
    deck = on_face(4, 5, 0.004)
    put("control_panel", box(0.604, 0.268, 0.010, bevel=0.003), satin, deck)
    put("panel_overlay", decal_plate(0.590, 0.256, 0.0012), panel_art(), deck @ mat4_translate(0, 0, 0.0056))
    stand = deck @ mat4_translate(0, 0, 0.0060) @ mat4_rotate_x(90)  # +Y now leaves the panel; +Z runs towards the player

    rim = revolve([(0, 0), (0.0170, 0), (0.0170, 0.0022), (0.0155, 0.0042), (0.0128, 0.0042), (0.0122, 0.0030), (0, 0.0030)], segments=20)
    plunger = revolve([(0, 0.0025), (0.0114, 0.0025), (0.0114, 0.0072), (0.0104, 0.0086), (0, 0.0078)], segments=20)
    spots = [(dx + i * 0.040, dz + (0.008 if i == 0 else 0.0)) for dz in (-0.004, 0.036) for i, dx in enumerate([0.0] * 3)]
    for name, x0, mat in (("button_p1", -0.150, red), ("button_p2", 0.138, blue)):
        scene.add_instances(name, [("rim", rim, mat), ("cap", plunger, mat)], [stand @ mat4_translate(x0 + x, 0, z) for x, z in spots])
    scene.add_instances("button_start", [("rim", rim, white), ("cap", plunger, white)], [stand @ mat4_translate(x, 0, -0.100) for x in (-0.035, 0.035)])
    washer = revolve([(0, 0), (0.021, 0), (0.020, 0.002), (0.010, 0.0032), (0, 0.0032)], segments=24)
    shaft = cylinder(0.0048, 0.052, segments=14, center=False)
    ball = sphere(0.0175, subdivisions=3).translate(0, 0.062, 0)
    for name, x, mat in (("stick_p1", -0.222, red), ("stick_p2", 0.066, blue)):
        scene.add_instances(name, [("washer", washer, rubber), ("shaft", shaft, chrome), ("ball", ball, mat)], [stand @ mat4_translate(x, 0, 0.014) @ mat4_rotate_x(4)])

    # ---- coin door and lower front
    low = on_face(1, 2)
    surround = Profile2D.rect(0.300, 0.360, fillet=0.012).subtract(Profile2D.rect(0.252, 0.312, fillet=0.006))
    put("coin_frame", extrude(surround, 0.014, bevel=0.003, bevel_segs=2, center_y=True).rotate(rx=90), satin, low @ mat4_translate(0, -0.03, 0.006))
    put("coin_door", box(0.246, 0.306, 0.012, bevel=0.003), satin, low @ mat4_translate(0, -0.03, 0.005))
    plates = [box(0.074, 0.120, 0.008, bevel=0.002).translate(x, 0.05, 0) for x in (-0.055, 0.055)]
    put("coin_plates", MeshData.combine(plates), chrome, low @ mat4_translate(0, -0.03, 0.013))
    put("coin_slots", MeshData.combine([box(0.046, 0.030, 0.004, bevel=0.001).translate(x, 0.074, 0) for x in (-0.055, 0.055)]), mat_emissive("coin_lamp", (1.0, 0.30, 0.04), 3.5), low @ mat4_translate(0, -0.03, 0.0175))
    put("coin_slits", MeshData.combine([box(0.005, 0.034, 0.004, bevel=0.001).translate(x, 0.028, 0) for x in (-0.055, 0.055)]), rubber, low @ mat4_translate(0, -0.03, 0.0166))
    put("coin_return", MeshData.combine([box(0.074, 0.056, 0.010, bevel=0.003).translate(x, -0.085, 0) for x in (-0.055, 0.055)]), rubber, low @ mat4_translate(0, -0.03, 0.013))
    lock = MeshData.combine([cylinder(0.011, 0.010, segments=20, bevel=0.002), box(0.002, 0.004, 0.012, bevel=0.0005).translate(0, 0.005, 0)]).rotate(rx=90)
    put("coin_lock", lock, chrome, low @ mat4_translate(0, -0.055, 0.013))
    put("kick_plate", box(0.604, 0.110, 0.004, bevel=0.0012), mat_metal("steel", roughness=0.32, tiling=(3, 3)), low @ mat4_translate(0, -0.308, 0.001))

    # ---- speaker slots under the marquee, screws, vents, feet
    under = on_face(6, 7, 0.0003)
    slots = [under @ mat4_translate(sx * 0.17 + i * 0.013, 0, 0) for sx in (-1, 1) for i in range(-4, 5)]
    scene.add_instances("speaker_slots", [("slot", box(0.006, 0.090, 0.003, bevel=0.0012), rubber)], slots)
    screw = revolve([(0, 0), (0.0048, 0), (0.0046, 0.0012), (0.0028, 0.0024), (0, 0.0028)], segments=14).rotate(rx=90)
    at = [on_face(4, 5, 0.0095) @ mat4_translate(x, y, 0) for x in (-0.288, 0, 0.288) for y in (-0.120, 0.120)]
    at += [low @ mat4_translate(x, y - 0.03, 0.0125) for x in (-0.138, 0.138) for y in (-0.166, 0.166)]
    at += [low @ mat4_translate(x, -0.308, 0.0025) for x in (-0.28, -0.14, 0.14, 0.28)]
    at += [on_face(5, 6, 0.0215) @ mat4_translate(x, y, 0) for x in (-0.283, 0.283) for y in (-0.175, 0.175)]
    scene.add_instances("screws", [("head", screw, chrome)], at)
    back = np.eye(4) @ mat4_translate(0, 0, -0.40 + INSET) @ mat4_rotate_y(180)
    scene.add_instances("vents", [("slot", box(0.300, 0.008, 0.004, bevel=0.0015), rubber)], [back @ mat4_translate(0, 1.16 + i * 0.022, 0.0005) for i in range(9)])
    put("service_door", box(0.46, 0.72, 0.010, bevel=0.002), mat_solid("grey_hammer_paint", (0.10, 0.10, 0.11), metallic=0.3, roughness=0.45), back @ mat4_translate(0, 0.62, 0.003))
    put("door_hardware", MeshData.combine([
        *[cylinder(0.006, 0.060, segments=14).translate(-0.232, y, 0.004) for y in (-0.26, 0.0, 0.26)],
        cylinder(0.013, 0.012, segments=20, bevel=0.002).rotate(rx=90).translate(0.19, 0.05, 0.010),
    ]), chrome, back @ mat4_translate(0, 0.62, 0.003))
    put("power_inlet", box(0.060, 0.085, 0.012, bevel=0.003), mat_metal("steel", roughness=0.35, tiling=(3, 3)), back @ mat4_translate(0.17, 0.16, 0.003))
    put("power_socket", box(0.030, 0.022, 0.004, bevel=0.001), rubber, back @ mat4_translate(0.17, 0.146, 0.010))
    put("power_switch", box(0.022, 0.026, 0.005, bevel=0.0015), red, back @ mat4_translate(0.17, 0.180, 0.0105))
    foot = revolve([(0, 0), (0.022, 0), (0.024, 0.004), (0.020, 0.012), (0.008, 0.016), (0.008, 0.066), (0, 0.066)], segments=20)
    scene.add_instances("feet", [("leg", foot, rubber)], [mat4_translate(x, 0, z) for x in (-0.24, 0.24) for z in (-0.32, 0.20)])

    names = list(scene.parts)
    for name in names:  # panels, trim, and hardware are set into each other on purpose
        scene.parts[name].allow_overlap_with.update(n for n in names if n != name)
    return scene
