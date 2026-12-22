"""Showcase 2: Pro Competition Carbon-Fiber Tennis Racket — aerodynamic swept hoop, lofted Y-throat, 16x19 interwoven strings, octagonal grip with spiral overgrip, butt cap, bumper guard, and dampener."""

from __future__ import annotations

import math
import numpy as np

from meshwork import (
    Curve3D,
    Profile2D,
    Scene,
    cylinder,
    extrude,
    loft_along_curve,
    mat4_trs,
    mat_carbon_fiber,
    mat_leather,
    mat_metal,
    mat_paint,
    mat_rubber,
    mat_string,
    string_lattice,
    sweep,
)


def build() -> Scene:
    scene = Scene("pro_tennis_racket")

    # Authentic tournament 27-inch (0.686m) tennis racket geometry (Y-up, face in XY plane)
    HOOP_CY = 0.520
    HOOP_RX = 0.128
    HOOP_RY = 0.166
    GRIP_TOP = 0.200
    THROAT_JOIN_Y = 0.232
    BRIDGE_Y = HOOP_CY - HOOP_RY + 0.004  # 0.358m

    # Materials
    m_carbon = mat_carbon_fiber(
        dark=(0.055, 0.062, 0.075),
        light=(0.22, 0.25, 0.29),
        cells=28.0,
        roughness=0.22,
        tiling=(10.0, 14.0),
    )
    m_accent = mat_paint("racket_crimson", color=(0.86, 0.14, 0.16), roughness=0.18, metallic=0.18)
    m_silver = mat_metal("titanium", roughness=0.20, tiling=(2.0, 2.0))
    m_rubber = mat_rubber((0.08, 0.085, 0.095))
    m_grip = mat_leather("black", wrap_seams=True, roughness=0.64, tiling=(2.0, 5.0), seed=55)
    m_tape = mat_paint("grip_tape", color=(0.84, 0.13, 0.15), roughness=0.35, metallic=0.05)
    m_strings = mat_string((0.92, 0.96, 0.26))

    # 1. Aerodynamic Carbon-Fiber Oval Hoop
    hoop_curve = Curve3D.ellipse(HOOP_RX, HOOP_RY, plane="xy", center=(0.0, HOOP_CY, 0.0), samples=84)
    # Profile X aligns with parallel-transport normal (+Z out of plane -> frame depth 22mm), Profile Y aligns with radial width (13mm)
    beam_prof = Profile2D.airfoil(0.022, 0.0135, segments=24)
    hoop_mesh = sweep(beam_prof, hoop_curve, samples=84, crease_angle=52.0)
    hoop = scene.add("hoop_frame", hoop_mesh, material=m_carbon)

    # 2. Protective Matte Black Head Bumper Guard along upper 46% arc (from 22 deg to 158 deg)
    bumper_angs = np.linspace(math.radians(18.0), math.radians(162.0), 42)
    bumper_pts = np.column_stack(
        [
            (HOOP_RX + 0.0042) * np.cos(bumper_angs),
            HOOP_CY + (HOOP_RY + 0.0042) * np.sin(bumper_angs),
            np.zeros_like(bumper_angs),
        ]
    )
    bumper_curve = Curve3D(bumper_pts, closed=False, initial_normal=(0.0, 0.0, 1.0))
    bumper_prof = Profile2D.rect(0.0185, 0.0082, fillet=0.0028)
    bumper_mesh = sweep(
        bumper_prof,
        bumper_curve,
        scale_fn=lambda t: (1.0, 0.35 + 0.65 * math.sin(t * math.pi) ** 0.35),
        samples=42,
        crease_angle=45.0,
    )
    scene.add("bumper_guard", bumper_mesh, material=m_rubber, parent="hoop_frame", allow_overlap_with={"hoop_frame"})

    # 3. Sleek Racing Crimson Accent Strips at 3-o'clock & 9-o'clock hoop shoulders
    for side, a0, a1 in [("right", -22.0, 16.0), ("left", 164.0, 202.0)]:
        angs = np.linspace(math.radians(a0), math.radians(a1), 18)
        pts = np.column_stack(
            [HOOP_RX * np.cos(angs), HOOP_CY + HOOP_RY * np.sin(angs), np.zeros_like(angs)]
        )
        c_acc = Curve3D(pts, closed=False, initial_normal=(0.0, 0.0, 1.0))
        acc_mesh = sweep(Profile2D.airfoil(0.0234, 0.0148, segments=22), c_acc, samples=18, crease_angle=52.0)
        scene.add(
            f"accent_{side}",
            acc_mesh,
            material=m_accent,
            parent="hoop_frame",
            allow_overlap_with={"hoop_frame", "bumper_guard"},
        )

    # 4. Iconic Open Y-Throat Arms (Left & Right) seamlessly lofting from shaft collar to hoop lower shoulders
    for side, sx in [("right", 1.0), ("left", -1.0)]:
        ang_join = math.radians(-58.0 if sx > 0 else -122.0)
        jx = HOOP_RX * math.cos(ang_join)
        jy = HOOP_CY + HOOP_RY * math.sin(ang_join)
        arm_curve = Curve3D.bezier(
            [
                (sx * 0.0085, GRIP_TOP + 0.012, 0.0),
                (sx * 0.022, THROAT_JOIN_Y + 0.042, 0.0),
                (sx * 0.052, jy - 0.042, 0.0),
                (jx, jy + 0.004, 0.0),
            ],
            samples=30,
            initial_normal=(0.0, 0.0, 1.0),
        )
        arm_mesh = loft_along_curve(
            arm_curve,
            [
                (0.00, Profile2D.rect(0.019, 0.0155, fillet=0.0045)),
                (0.45, Profile2D.rect(0.019, 0.0145, fillet=0.0042)),
                (1.00, Profile2D.airfoil(0.021, 0.0135, segments=20)),
            ],
            samples=30,
            resample_count=20,
            crease_angle=48.0,
        )
        scene.add(
            f"throat_arm_{side}",
            arm_mesh,
            material=m_carbon,
            parent="hoop_frame",
            allow_overlap_with={"hoop_frame", "throat_bridge", "shaft_collar", "throat_arm_left", "throat_arm_right", "silver_trim_ring"},
        )

    # 5. Curved Throat Bridge (inner crossbar under hoop base, completing classic triangular throat window)
    bridge_curve = Curve3D.bezier(
        [
            (-0.068, BRIDGE_Y + 0.014, 0.0),
            (-0.028, BRIDGE_Y - 0.002, 0.0),
            (0.028, BRIDGE_Y - 0.002, 0.0),
            (0.068, BRIDGE_Y + 0.014, 0.0),
        ],
        samples=20,
    )
    bridge_mesh = sweep(Profile2D.airfoil(0.019, 0.011, segments=18), bridge_curve, samples=20, crease_angle=48.0)
    scene.add(
        "throat_bridge",
        bridge_mesh,
        material=m_carbon,
        parent="hoop_frame",
        allow_overlap_with={"hoop_frame", "throat_arm_left", "throat_arm_right", "string_bed"},
    )

    # 6. Shaft Transition Collar (aligned identically with octagonal grip -> smoothly cradles Y-throat base!)
    collar_curve = Curve3D.line(
        (0.0, GRIP_TOP - 0.006, 0.0),
        (0.0, THROAT_JOIN_Y + 0.003, 0.0),
        samples=14,
        initial_normal=(1.0, 0.0, 0.0),
    )
    collar_mesh = loft_along_curve(
        collar_curve,
        [
            (0.00, Profile2D.octagon(0.0315, 0.0275, chamfer=0.30)),
            (0.55, Profile2D.rect(0.0345, 0.0235, fillet=0.006)),
            (1.00, Profile2D.rect(0.0380, 0.0205, fillet=0.006)),
        ],
        samples=14,
        resample_count=24,
        crease_angle=42.0,
    )
    collar = scene.add(
        "shaft_collar",
        collar_mesh,
        material=m_carbon,
        parent="hoop_frame",
        allow_overlap_with={"throat_arm_left", "throat_arm_right", "grip_handle", "grip_finish_tape", "silver_trim_ring"},
    )
    collar.define_socket("grip_mount", (0.0, GRIP_TOP, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))

    # Red finishing tape band right at top of grip
    tape_mesh = extrude(Profile2D.octagon(0.0335, 0.0295, chamfer=0.30), height=0.016, bevel=0.0015, center_y=True)
    scene.add(
        "grip_finish_tape",
        tape_mesh,
        material=m_tape,
        pos=(0.0, GRIP_TOP - 0.007, 0.0),
        parent="shaft_collar",
        allow_overlap_with={"shaft_collar", "grip_handle", "overgrip_spiral", "silver_trim_ring"},
    )

    # 7. Ergonomic Octagonal Grip Handle + Raised 3D Helical Overgrip Wrap
    GRIP_H = 0.184
    grip_mesh = extrude(Profile2D.octagon(0.0315, 0.0275, chamfer=0.30), height=GRIP_H, bevel=0.0018, center_y=False)
    grip = scene.add(
        "grip_handle",
        grip_mesh,
        material=m_grip,
        parent="shaft_collar",
        allow_overlap_with={"shaft_collar", "grip_finish_tape", "butt_cap", "overgrip_spiral"},
    )
    scene.attach(grip, "top", collar, "grip_mount", embed=0.004)

    # Raised helical leather overgrip rib spiraling cleanly down the handle!
    gb0, gb1 = grip.world_bounds()
    helix_pts = []
    n_h = 140
    turns = 8.5
    for i in range(n_h):
        t = i / (n_h - 1)
        ang = t * turns * 2.0 * math.pi
        y_h = gb0[1] + 0.012 + t * (GRIP_H - 0.024)
        # Follow octagonal-oval grip perimeter cleanly
        rx_h, rz_h = 0.0160, 0.0140
        helix_pts.append([rx_h * math.cos(ang), y_h, rz_h * math.sin(ang)])
    overgrip_curve = Curve3D(helix_pts, closed=False)
    overgrip_mesh = sweep(Profile2D.ellipse(0.0016, 0.0024, segments=8), overgrip_curve, samples=n_h, cap=True, crease_angle=65.0)
    scene.add(
        "overgrip_spiral",
        overgrip_mesh,
        material=m_grip,
        parent="grip_handle",
        allow_overlap_with={"grip_handle", "grip_finish_tape", "butt_cap"},
    )

    # 8. Flared Ergonomic Butt Cap + Recessed Metallic End Logo Medallion
    butt_curve = Curve3D.line((0.0, 0.0, 0.0), (0.0, 0.024, 0.0), samples=8)
    butt_mesh = loft_along_curve(
        butt_curve,
        [
            (0.00, Profile2D.octagon(0.0385, 0.0345, chamfer=0.30)),
            (0.28, Profile2D.octagon(0.0395, 0.0355, chamfer=0.30)),
            (1.00, Profile2D.octagon(0.0328, 0.0288, chamfer=0.30)),
        ],
        samples=8,
        resample_count=16,
        crease_angle=35.0,
    )
    butt = scene.add(
        "butt_cap",
        butt_mesh,
        material=m_rubber,
        parent="grip_handle",
        allow_overlap_with={"grip_handle", "overgrip_spiral", "butt_logo"},
    )
    scene.attach(butt, "top", grip, "bottom", embed=0.008)

    logo_mesh = extrude(Profile2D.octagon(0.024, 0.021, chamfer=0.30), height=0.003, bevel=0.0006, center_y=True)
    logo = scene.add(
        "butt_logo",
        logo_mesh,
        material=m_accent,
        parent="butt_cap",
        allow_overlap_with={"butt_cap"},
    )
    scene.attach(logo, "top", butt, "bottom", embed=0.0015)

    # 9. Authentic 16x19 Interwoven Tennis String Bed
    strings_mesh = string_lattice(
        rx=HOOP_RX - 0.004,
        ry=HOOP_RY - 0.004,
        mains=16,
        crosses=19,
        string_radius=0.00095,
        weave_amp=0.00065,
        center=(0.0, HOOP_CY, 0.0),
        plane="xy",
        segments=6,
    )
    scene.add(
        "string_bed",
        strings_mesh,
        material=m_strings,
        parent="hoop_frame",
        tags={"strings"},
        allow_overlap_with={"hoop_frame", "throat_bridge", "bumper_guard", "dampener"},
    )

    # 10. Pro Silicone Vibration Dampener tucked between the two center mains above the throat bridge
    damp_mesh = cylinder(0.0115, 0.0075, segments=24, bevel=0.0018).rotate(90.0, 0.0, 0.0)
    scene.add(
        "dampener",
        damp_mesh,
        material=m_accent,
        pos=(0.0, HOOP_CY - HOOP_RY + 0.024, 0.0),
        parent="string_bed",
        allow_overlap_with={"string_bed"},
    )

    # Silver brand ring right above grip tape
    brand_ring = extrude(Profile2D.octagon(0.0342, 0.0302, chamfer=0.30), height=0.0045, bevel=0.0008, center_y=True)
    scene.add(
        "silver_trim_ring",
        brand_ring,
        material=m_silver,
        pos=(0.0, GRIP_TOP + 0.004, 0.0),
        parent="shaft_collar",
        allow_overlap_with={"shaft_collar", "grip_finish_tape"},
    )

    scene.ground_all(0.0)
    # Set the finished length from the butt cap to the outside of the bumper guard.
    bmin, bmax = scene.bounds()
    length_scale = mat4_trs(scale=(1.0, (27 * 0.0254) / (bmax[1] - bmin[1]), 1.0))
    for part in scene.parts.values():
        part.transform = length_scale @ part.transform
    return scene


if __name__ == "__main__":
    sc = build()
    print(sc.audit(check_grounding=True).to_compact_text(include_contacts=True))
