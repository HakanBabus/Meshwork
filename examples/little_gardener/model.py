"""The Little Gardener: a ten second tall short about a small robot that waters a pot until a flower opens.

Spec (invented character, sizes chosen to look like a real desk toy):
  robot 0.30 m tall on four rubber wheels, arm with a separate can so that shoulder and wrist both move
  terracotta pot 0.15 m wide, flower 0.25 m tall, oak table top 1.7 x 0.8 m
At rest the story is over: the robot stands at the pot and the flower is open. Clips lead to that point (`arrive`)
or start from it. A shot that has to show the time before puts the start of a clip far ahead, like `{"grow": 99}`.

Film:  meshwork film examples/little_gardener/model.py -o little_gardener.mp4 --size 9:16 --lighting daylight
"""

import math

import numpy as np

from meshwork import *

YAW = 62.0
STAND = mat4_trs((-0.13, 0.0, -0.05), (0, YAW, 0))
POT_Z = 0.285  # in front of the robot
WHEEL_R = 0.032
ROLL = 0.42


def way(x: float, y: float, z: float) -> tuple[float, float, float]:
    """A direction seen from the robot, in world axes."""
    return tuple(STAND[:3, :3] @ np.array([x, y, z]))


def spot(x: float, y: float, z: float) -> tuple[float, float, float]:
    return tuple((STAND @ np.array([x, y, z, 1.0]))[:3])


def build() -> Scene:
    s = Scene("little_gardener")

    def put(name, mesh, mat, pos=(0, 0, 0), rot=(0, 0, 0), **kw):
        part = s.add(name, mesh, mat, pos=pos, rot=rot, **kw)
        part.transform = STAND @ part.transform

    shell_paint = mat_paint("sun_yellow", (0.96, 0.68, 0.12))
    cream = mat_paint("cream", (0.93, 0.89, 0.80))
    dark = mat_solid("graphite", (0.075, 0.08, 0.09), roughness=0.55)
    glassy = mat_solid("face_glass", (0.015, 0.02, 0.03), roughness=0.08)
    steel, brass, rubber = mat_metal("steel"), mat_metal("brass"), mat_rubber()
    glow = mat_emissive("eye_glow", (0.35, 0.95, 1.0), 5.0)
    lamp = mat_emissive("antenna_glow", (1.0, 0.42, 0.12), 6.0)
    enamel = mat_paint("enamel_blue", (0.10, 0.33, 0.52))

    # --- table
    s.add("table_top", box(1.7, 0.04, 0.8, bevel=0.008), mat_planks("oak"), pos=(0, -0.02, 0))

    # --- robot body
    put("robot_chassis", box(0.112, 0.03, 0.118, bevel=0.009), dark, (0, 0.044, 0), tags={"floating_ok"})  # it hops for joy
    put("robot_body", box(0.132, 0.112, 0.108, bevel=0.03, bevel_segs=5), shell_paint, (0, 0.108, 0))
    put("robot_belt", box(0.1345, 0.011, 0.1105, bevel=0.004), cream, (0, 0.083, 0))
    put("robot_panel", box(0.066, 0.04, 0.006, bevel=0.0025), cream, (-0.012, 0.122, 0.0545), allow_overlap_with={"robot_body"})
    art = TextureCanvas(480, 280, bg=(0.93, 0.89, 0.80))
    art.text(0.5, 0.34, "FERN", size_px=118, color=(0.12, 0.13, 0.15))
    art.text(0.5, 0.74, "GARDEN UNIT 03", size_px=44, color=(0.55, 0.32, 0.08))
    put("robot_label", decal_plate(0.056, 0.0325, facing="+z"), art.to_material("robot_label"), (-0.012, 0.122, 0.0578))
    for i, (x, y) in enumerate([(-0.042, 0.139), (0.018, 0.139), (-0.042, 0.105), (0.018, 0.105)]):
        put(f"robot_screw_{i}", sphere(0.0022, 2), steel, (x, y, 0.0575))
    put("robot_tank", capsule(0.024, 0.085), cream, (0, 0.118, -0.062), allow_overlap_with={"robot_body"})
    for i, y in enumerate((0.1, 0.136)):
        put(f"robot_tank_strap_{i}", torus(0.0243, 0.0022, plane="xz"), steel, (0, y, -0.062))
    put("robot_neck", cylinder(0.017, 0.05, bevel=0.002), dark, (0, 0.178, 0))
    for i in range(3):
        put(f"robot_neck_ring_{i}", torus(0.0175, 0.0028, plane="xz"), steel, (0, 0.171 + 0.006 * i, 0))
    put("robot_shoulder_l", sphere(0.019), dark, (-0.069, 0.142, 0), allow_overlap_with={"robot_body"})
    put("robot_arm_l", capsule(0.0095, 0.07), shell_paint, (-0.081, 0.112, 0.006), (8, 0, -14))
    put("robot_hand_l", sphere(0.0145), dark, (-0.089, 0.079, 0.011))

    # --- wheels
    wheels = []
    for side, x in (("l", -0.069), ("r", 0.069)):
        for end, z in (("front", 0.036), ("rear", -0.036)):
            name = f"wheel_{end}_{side}"
            tyre = MeshData.combine([cylinder(WHEEL_R, 0.022, bevel=0.005, segments=40).rotate(0, 0, 90)] + [box(0.0225, 0.0045, 0.007, bevel=0.001).translate(0, WHEEL_R - 0.0016, 0).rotate(a, 0, 0) for a in range(0, 360, 24)])
            out = 1 if x > 0 else -1
            hub = MeshData.combine([cylinder(0.016, 0.004, bevel=0.0012).rotate(0, 0, 90).translate(out * 0.011, 0, 0)] + [sphere(0.0022, 2).translate(out * 0.0132, 0.0105 * math.cos(a), 0.0105 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 5, endpoint=False)])
            put(f"{name}_tyre", tyre, rubber, (x, WHEEL_R + 0.0004, z), allow_overlap_with={"robot_chassis", "robot_body"})
            put(f"{name}_hub", hub, cream, (x, WHEEL_R + 0.0004, z), allow_overlap_with={f"{name}_tyre"})
            wheels.append((name, spot(x, WHEEL_R + 0.0004, z)))

    # --- head
    put("head_shell", box(0.128, 0.09, 0.096, bevel=0.03, bevel_segs=5), shell_paint, (0, 0.238, 0))
    put("head_face", box(0.1, 0.062, 0.012, bevel=0.005), glassy, (0, 0.238, 0.0445), allow_overlap_with={"head_shell"})
    put("head_trim", sweep(Profile2D.circle(0.0026), Curve3D.catmull_rom([(0.051 * a, 0.032 * b, 0) for a, b in ((-0.9, -1), (0.9, -1), (1, -0.8), (1, 0.8), (0.9, 1), (-0.9, 1), (-1, 0.8), (-1, -0.8))], closed=True)), cream, (0, 0.238, 0.049))
    for side, x in (("l", -0.0215), ("r", 0.0215)):
        put(f"eye_{side}", sphere(0.0105).scale(1.0, 1.28, 0.22), glow, (x, 0.243, 0.0508))
    put("head_smile", tube_along_curve(Curve3D.arc(0.011, 205, 335), radius=0.0014), glow, (0, 0.2325, 0.0508))
    for side, x in (("l", -0.0655), ("r", 0.0655)):
        put(f"head_ear_{side}", cylinder(0.0165, 0.011, bevel=0.003), cream, (x, 0.238, 0), (0, 0, 90))
        put(f"head_ear_cap_{side}", cylinder(0.009, 0.015, bevel=0.003), dark, (x, 0.238, 0), (0, 0, 90), allow_overlap_with={f"head_ear_{side}"})
    put("head_antenna", cylinder(0.0022, 0.05, bevel=0.0005), steel, (0.03, 0.3, -0.012))
    put("head_antenna_foot", cylinder(0.0065, 0.008, bevel=0.002), dark, (0.03, 0.284, -0.012), allow_overlap_with={"head_antenna"})
    put("head_antenna_bulb", sphere(0.0075), lamp, (0.03, 0.327, -0.012), allow_overlap_with={"head_antenna"})

    # --- right arm, held forward, and the watering can in its hand
    put("arm_shoulder", sphere(0.019), dark, (0.071, 0.142, 0), allow_overlap_with={"robot_body"})
    put("arm_upper", capsule(0.0095, 0.1), shell_paint, (0.079, 0.139, 0.046), (92, 0, 0))
    put("arm_hand", sphere(0.0145), dark, (0.079, 0.137, 0.095))
    put("can_handle", torus(0.021, 0.0033, plane="yz"), brass, (0.079, 0.137, 0.112), allow_overlap_with={"arm_hand"})
    put("can_body", revolve([(0.0, 0.0), (0.028, 0.0), (0.03, 0.002), (0.0265, 0.046), (0.0278, 0.049), (0.025, 0.05), (0.0235, 0.046), (0.0265, 0.005), (0.0, 0.004)]), enamel, (0.079, 0.112, 0.156))
    put("can_band", torus(0.0284, 0.0016, plane="xz"), brass, (0.079, 0.1385, 0.156))
    spout = Curve3D.catmull_rom([(0, 0.012, 0.022), (0, 0.022, 0.048), (0, 0.046, 0.068), (0, 0.058, 0.079)])
    put("can_spout", tube_along_curve(spout, radius=0.0062, radius_end=0.0042), enamel, (0.079, 0.112, 0.156))
    put("can_rose", cylinder(0.0068, 0.009, radius_top=0.0105, bevel=0.001), brass, (0.079, 0.1725, 0.2375), (47, 0, 0))

    # --- pot and soil
    pot_at = (0.079, 0.0, POT_Z)
    put("pot_shell", revolve([(0.0, 0.0), (0.05, 0.0), (0.053, 0.003), (0.066, 0.066), (0.074, 0.067), (0.0765, 0.071), (0.0775, 0.086), (0.0755, 0.089), (0.069, 0.089), (0.067, 0.086), (0.058, 0.012), (0.0, 0.01)], segments=72), mat_solid("terracotta", (0.66, 0.30, 0.17), roughness=0.82), pot_at)
    soil = displace(subdivide(cylinder(0.0605, 0.014, radius_top=0.0655, segments=64), 2, crease_angle=30), strength=0.0025, scale=70.0)
    put("pot_soil", soil, mat_solid("soil", (0.115, 0.07, 0.045), roughness=0.95), (0.079, 0.071, POT_Z), allow_overlap_with={"pot_shell"})
    rng = np.random.default_rng(4)
    for i in range(9):
        a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0.03, 0.055)
        put(f"pot_pebble_{i}", sphere(rng.uniform(0.0035, 0.006), 2).scale(1.2, 0.7, 1.0), mat_stone("rock"), (0.079 + r * math.cos(a), 0.0785, POT_Z + r * math.sin(a)), allow_overlap_with={"pot_soil"})

    # --- plant
    root = np.array([0.079, 0.074, POT_Z])
    green, leaf_green = mat_solid("stem_green", (0.20, 0.42, 0.13), roughness=0.5), mat_solid("leaf_green", (0.17, 0.47, 0.15), roughness=0.42)
    stem_line = Curve3D.catmull_rom([(0, 0, 0), (0.006, 0.05, 0.003), (-0.005, 0.11, 0.0), (0.0, 0.168, 0.004)])
    put("stem", tube_along_curve(stem_line, radius=0.0046, radius_end=0.0032), green, root, allow_overlap_with={"pot_soil"})

    def blade(length: float, width: float, lift: float) -> MeshData:
        """A leaf along +X from the origin, folded along its middle and curling down at the tip."""
        mesh = sphere(0.5, 4)
        v = mesh.vertices
        u = v[:, 0] + 0.5
        wide = np.sin(np.pi * np.clip(u, 0, 1) ** 0.8)
        side = v[:, 2] * 2.0
        x, z = u * length, side * width * 0.5 * (0.35 + 0.65 * wide)
        y = v[:, 1] * 0.0032 + lift * np.sin(u * 2.4) + np.abs(side) * width * 0.16
        mesh.vertices = np.column_stack([x, y, z])
        return mesh

    leaves = []
    for i, (h, turn, size) in enumerate([(0.035, 20, 0.062), (0.05, 200, 0.068), (0.085, 300, 0.055), (0.105, 110, 0.05)]):
        base = stem_line.points[int(h / 0.168 * (len(stem_line.points) - 1))] + root
        put(f"leaf_{i}", blade(size, size * 0.52, 0.02).rotate(0, turn, 0), leaf_green, base, allow_overlap_with={"stem"})
        leaves.append((f"leaf_{i}", spot(*base)))
    top = root + np.array([0.0, 0.168, 0.004])
    tilt = 48.0  # the flower looks up and towards the robot and the camera
    face = mat4_trs(tuple(top), (0, -20, 0)) @ mat4_rotate_x(tilt)
    face_w = STAND @ face
    coral, deep = mat_solid("petal_coral", (0.93, 0.30, 0.24), roughness=0.45), mat_solid("petal_deep", (0.80, 0.16, 0.20), roughness=0.45)

    def on_flower(name, mesh, mat, **kw):
        s.add(name, mesh, mat, **kw).transform = face_w

    on_flower("flower_cup", revolve([(0.0, -0.010), (0.004, -0.009), (0.011, 0.0), (0.0, 0.003)]), green, allow_overlap_with={"stem"})
    seeds = [sphere(0.0017, 1).translate(0.0125 * math.sqrt(k / 60) * math.cos(k * 2.39996), 0.0075 * (1 - k / 95), 0.0125 * math.sqrt(k / 60) * math.sin(k * 2.39996)) for k in range(60)]
    on_flower("flower_heart", MeshData.combine([sphere(0.0135).scale(1.0, 0.55, 1.0), *seeds]), mat_solid("pollen", (0.96, 0.66, 0.10), roughness=0.7), allow_overlap_with={"flower_cup"})
    petals = []
    for ring, (count, size, mat, drop) in enumerate(((10, 0.043, coral, 0.0), (8, 0.032, deep, 0.0022))):
        for i in range(count):
            a = 360.0 / count * (i + 0.5 * ring)
            hinge = mat4_rotate_y(a) @ mat4_translate(0.0085, drop, 0)
            name = f"petal_{ring}_{i}"
            on_flower(name, blade(size, size * 0.5, 0.006).transform(hinge), mat, allow_overlap_with={"flower_heart", "flower_cup"} | {f"petal_{r}_{k}" for r in range(2) for k in range(10)})
            frame = face_w @ hinge
            petals.append((name, tuple(frame[:3, 3]), tuple(frame[:3, 2]), ring, i))

    # --- props behind the action
    stack = [((0.18, 0.026, 0.13), (0.20, 0.33, 0.30), 6), ((0.165, 0.02, 0.12), (0.72, 0.36, 0.22), -5), ((0.15, 0.024, 0.112), (0.84, 0.76, 0.58), 11)]
    y = 0.0
    for i, ((w, h, d), rgb, yaw) in enumerate(stack):
        s.add(f"book_{i}_pages", box(w - 0.006, h - 0.006, d - 0.004, bevel=0.001), mat_solid("paper", (0.90, 0.86, 0.76), roughness=0.9), pos=(-0.36, y + h / 2, -0.22), rot=(0, yaw, 0))
        cover = csg_subtract(box(w, h, d, bevel=0.0025), box(w, h - 0.007, d - 0.008).translate(0.006, 0, 0.007))
        s.add(f"book_{i}_cover", cover, mat_fabric("linen", rgb), pos=(-0.36, y + h / 2, -0.22), rot=(0, yaw, 0), allow_overlap_with={f"book_{i}_pages"})
        y += h - 0.0004
    s.add("spare_pot", revolve([(0.0, 0.0), (0.03, 0.0), (0.041, 0.055), (0.046, 0.056), (0.046, 0.068), (0.041, 0.068), (0.034, 0.01), (0.0, 0.008)]), mat_solid("terracotta_dark", (0.52, 0.22, 0.13), roughness=0.85), pos=(-0.35, y - 0.0006, -0.22))

    # --- water: at rest every drop has sunk into the soil
    water = mat_glass((0.75, 0.9, 1.0))
    drops = [f"drop_{i}" for i in range(22)]
    for i, name in enumerate(drops):
        put(name, sphere(0.0046, 2).scale(0.8, 1.35, 0.8), water, (0.079 + 0.011 * math.sin(i * 2.1), 0.066, POT_Z - 0.026 + 0.008 * math.cos(i * 3.7)), allow_overlap_with={"pot_soil"})

    # --- what moves
    s.movable("robot", ["robot_*"], pivot=spot(0, 0, 0))
    for name, at in wheels:
        s.movable(name, f"{name}_*", pivot=at, parent="robot")
    s.movable("head", ["head_*"], pivot=spot(0, 0.19, 0), parent="robot")
    s.movable("eyes", "eye_*", pivot=spot(0, 0.243, 0.0508), parent="head")
    s.movable("arm", "arm_*", pivot="arm_shoulder", parent="robot")
    s.movable("can", "can_*", pivot="arm_hand", parent="arm")
    s.movable("plant", "stem", pivot=spot(*root))
    for name, at in leaves:
        s.movable(f"{name}_joint", name, pivot=at, parent="plant")
    s.movable("flower", "flower_*", pivot=tuple(face_w[:3, 3]), parent="plant")
    for name, at, _, _, _ in petals:
        s.movable(f"{name}_joint", name, pivot=at, parent="flower")
    for name in drops:
        s.movable(f"{name}_fall", name, pivot=name)

    sideways = way(1, 0, 0)
    back = np.array(way(0, 0, -1)) * ROLL
    s.animate("robot", "roll_in", slide=tuple(back), seconds=1.9, arrive=True, ease="out")
    for name, _ in wheels:
        s.animate(name, "roll_in", turn=(sideways, -math.degrees(ROLL / WHEEL_R)), seconds=1.9, arrive=True, ease="out")
    s.animate("head", "roll_in", turn=(sideways, 9), start=1.6, seconds=0.7, back=True)  # nods as it stops
    s.animate("eyes", "blink", scale=(1, 0.08, 1), seconds=0.2, back=True)
    s.animate("arm", "pour", turn=(sideways, -38), seconds=0.7)
    s.animate("can", "pour", turn=(sideways, 74), start=0.35, seconds=0.6)
    s.animate("head", "pour", turn=(sideways, 12), seconds=0.7)
    # Where the rose is once arm and can have turned, so that the water starts there.
    pose = s.pose_matrices({"pour": 9.0})["can"]
    lip = (pose @ np.array([*spot(0.079, 0.1755, 0.241), 1.0]))[:3]
    for i, name in enumerate(drops):
        away = lip - s.parts[name].center
        begin = 0.9 + 0.065 * i
        s.animate(f"{name}_fall", "pour", slide=tuple(away), start=begin, seconds=0.17, arrive=True, ease="in")
        s.animate(f"{name}_fall", "pour", scale=0.0, start=begin, seconds=0.05, arrive=True, ease="even")
    s.animate("plant", "grow", scale=0.0, seconds=1.0, arrive=True, ease="spring")
    for i, (name, _) in enumerate(leaves):
        s.animate(f"{name}_joint", "grow", scale=0.0, start=0.35 + 0.16 * i, seconds=0.8, arrive=True, ease="spring")
    s.animate("flower", "grow", scale=0.0, start=0.8, seconds=0.8, arrive=True, ease="spring")
    for name, _, axis, ring, i in petals:
        s.animate(f"{name}_joint", "grow", turn=(axis, 78), start=1.35 + 0.25 * (1 - ring) + 0.03 * i, seconds=0.7, arrive=True, ease="spring")
    s.animate("robot", "joy", slide=(0, 0.035, 0), seconds=0.42, back=True, ease="out")
    s.animate("robot", "joy", slide=(0, 0.022, 0), start=0.5, seconds=0.34, back=True, ease="out")
    s.animate("head", "joy", turn=(sideways, -9), seconds=1.0, back=True)
    s.animate("flower", "sway-loop", turn=(way(0, 0, 1), 7), seconds=1.4, back=True)

    # --- the film
    before = {"grow": 99.0}
    s.shot(2.4, eye=(0.16, 0.24, 1.42), target=(0.05, 0.17, 0.0), fov=32, move="push_in", amount=0.14, play={"roll_in": 0.1, "blink": 2.05, **before}, caption="Day 1", caption_at="top", fade_in=0.35)
    s.shot(2.6, eye=(0.38, 0.28, 0.82), target=(0.085, 0.155, 0.06), fov=32, move="drift", amount=0.1, play={"pour": 0.0, **before}, caption="Just add water.", caption_at="top")
    s.shot(2.9, eye=(0.44, 0.28, 0.55), target=(0.18, 0.172, 0.09), fov=34, move="push_in", amount=0.2, play={"grow": 0.15}, fstop=8)
    s.shot(2.8, eye=(0.14, 0.25, 1.28), target=(0.05, 0.175, 0.03), fov=31, move="orbit", amount=16, play={"joy": 0.2, "blink": 1.5, "sway-loop": 0.0}, caption="Worth the wait.", caption_at="top", fade_out=0.4)
    s.metadata["lighting"] = "daylight"
    return s
