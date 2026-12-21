"""Showcase 1: Forged Medieval Pickaxe — curved ash handle, leather wrap, brass ferrules, forged eye collar, faceted pick & adze, langets, rivets."""

from __future__ import annotations

import math
import numpy as np

from meshwork import (
    Curve3D,
    MeshData,
    Profile2D,
    Scene,
    box,
    capsule,
    csg_subtract,
    cylinder,
    displace,
    extrude,
    loft_along_curve,
    mat_forged_steel,
    mat_leather,
    mat_metal,
    mat_wood,
    revolve,
    sphere,
    sweep,
    torus,
)


def build() -> Scene:
    scene = Scene("forged_pickaxe")

    # Real-world dimensions (meters, Y-up)
    HANDLE_LEN = 0.86
    HEAD_Y = 0.775

    # Materials (procedural PBR with normal & roughness maps)
    m_ash = mat_wood("ash", roughness=0.52, rings=12.0, tiling=(1.8, 3.6), seed=14)
    m_steel = mat_forged_steel(
        base=(0.24, 0.27, 0.31),
        highlight=(0.68, 0.72, 0.78),
        hammered=0.72,
        roughness=0.28,
        tiling=(10.0, 10.0),
        seed=27,
    )
    m_edge = mat_metal("steel", roughness=0.18, tiling=(2.5, 2.5), seed=9)
    m_brass = mat_metal("brass", roughness=0.24, tiling=(2.0, 2.0), seed=31)
    m_leather = mat_leather("brown", wrap_seams=True, roughness=0.56, tiling=(2.2, 4.5), seed=41)

    # 1. Ergonomic subtle S-curved ash handle (swept oval with palm swell + head eye swell)
    handle_curve = Curve3D.catmull_rom(
        [
            (0.000, 0.025, 0.000),
            (0.006, 0.200, 0.004),
            (-0.005, 0.480, -0.003),
            (0.000, 0.720, 0.000),
            (0.000, HANDLE_LEN, 0.000),
        ],
        samples=44,
        initial_normal=(1.0, 0.0, 0.0),
    )

    def handle_scale(t: float) -> tuple[float, float]:
        # Flared pommel end -> ergonomic waist -> sturdy upper eye swell
        pommel_flare = 0.14 * math.exp(-((t - 0.04) / 0.09) ** 2)
        grip_swell = 0.07 * math.exp(-((t - 0.24) / 0.15) ** 2)
        neck_pinch = -0.08 * math.exp(-((t - 0.62) / 0.18) ** 2)
        eye_swell = 0.28 * math.exp(-((t - 0.90) / 0.14) ** 2)
        sx = 1.0 + pommel_flare + grip_swell + neck_pinch + eye_swell * 1.15
        sz = 1.0 + pommel_flare + grip_swell + neck_pinch + eye_swell * 0.85
        return (sx, sz)

    handle_prof = Profile2D.ellipse(0.0175, 0.0235, segments=28)
    handle_mesh = sweep(handle_prof, handle_curve, scale_fn=handle_scale, samples=44, crease_angle=70.0)
    handle = scene.add("handle_shaft", handle_mesh, material=m_ash)
    f_head = handle_curve.frame_at(0.89)
    handle.define_socket("head_mount", f_head.origin, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    f_bot = handle_curve.frame_at(0.0)
    handle.define_socket("pommel_mount", f_bot.origin, -f_bot.tangent, f_bot.normal)
    f_top = handle_curve.frame_at(1.0)
    handle.define_socket("wedge_mount", f_top.origin, f_top.tangent, f_top.normal)

    # 2. Turned brass pommel cap attached cleanly to bottom socket
    pommel_mesh = revolve(
        [
            (0.001, 0.000),
            (0.014, 0.004),
            (0.025, 0.014),
            (0.027, 0.022),
            (0.023, 0.028),
            (0.024, 0.040),
            (0.022, 0.044),
        ],
        segments=32,
    ).scale(0.88, 1.0, 1.12)
    pommel = scene.add("pommel_cap", pommel_mesh, material=m_brass)
    scene.attach(pommel, "top", handle, "pommel_mount", embed=0.014)

    # 3. Stitched leather grip sleeve + upper & lower brass ferrules
    grip_pts = [handle_curve.point_at(t) for t in np.linspace(0.08, 0.36, 22)]
    grip_curve = Curve3D(grip_pts, initial_normal=(1.0, 0.0, 0.0))

    def grip_scale(t: float) -> tuple[float, float]:
        ht = 0.08 + t * (0.36 - 0.08)
        sx, sz = handle_scale(ht)
        # Subtle spiral wrap ridge profile along grip
        rib = 0.035 * math.sin(t * 14.0 * math.pi) ** 2
        return (sx * (1.08 + rib), sz * (1.08 + rib))

    grip_mesh = sweep(handle_prof, grip_curve, scale_fn=grip_scale, samples=34, crease_angle=55.0)
    grip = scene.add("leather_grip", grip_mesh, material=m_leather, parent="handle_shaft", allow_overlap_with={"handle_shaft"})
    scene.allow_overlap("leather_grip", "handle_shaft")

    for fname, t_pos in [("grip_ferrule_bot", 0.08), ("grip_ferrule_top", 0.36)]:
        fr = handle_curve.frame_at(t_pos)
        sx, sz = handle_scale(t_pos)
        ring = torus(major_radius=0.022, minor_radius=0.0042, major_segs=32, minor_segs=14, plane="xz")
        ring = ring.scale(sx * 0.90, 1.15, sz * 1.16)
        p_ring = scene.add(
            fname,
            ring,
            material=m_brass,
            pos=fr.origin,
            parent="handle_shaft",
            allow_overlap_with={"handle_shaft", "leather_grip"},
        )
        scene.allow_overlap(p_ring, "leather_grip")

    # 4. Hand-forged central steel eye collar with actual hollow socket cut via Manifold3D CSG
    eye_outer_prof = Profile2D.octagon(0.072, 0.064, chamfer=0.26)
    eye_solid = extrude(eye_outer_prof, height=0.092, bevel=0.007, bevel_segs=2, center_y=True)
    # Add raised top & bottom forged flange lips
    lip_prof = Profile2D.octagon(0.080, 0.072, chamfer=0.26)
    lip_top = extrude(lip_prof, height=0.015, bevel=0.003, center_y=True).translate(0.0, 0.036, 0.0)
    lip_bot = extrude(lip_prof, height=0.015, bevel=0.003, center_y=True).translate(0.0, -0.036, 0.0)
    eye_combined = MeshData.combine([eye_solid, lip_top, lip_bot])
    # Cut true oval handle socket through the collar
    eye_hole = extrude(Profile2D.ellipse(0.021, 0.027, 24), height=0.14, center_y=True)
    eye_mesh = csg_subtract(eye_solid, eye_hole)
    eye_mesh = displace(eye_mesh, strength=0.0012, scale=42.0, kind="hammered", seed=12)
    # Merge beveled collar flanges around the eye
    eye_collar = scene.add(
        "eye_collar",
        eye_mesh,
        material=m_steel,
        pos=(0.0, HEAD_Y, 0.0),
        parent="handle_shaft",
        allow_overlap_with={"handle_shaft"},
    )
    # Decorative forged lip rings
    for lname, ly in [("collar_lip_top", HEAD_Y + 0.038), ("collar_lip_bot", HEAD_Y - 0.038)]:
        lip_cut = csg_subtract(extrude(lip_prof, height=0.014, bevel=0.003, center_y=True), eye_hole)
        scene.add(
            lname,
            lip_cut,
            material=m_steel,
            pos=(0.0, ly, 0.0),
            parent="eye_collar",
            allow_overlap_with={"eye_collar", "handle_shaft"},
        )

    # 5. Blacksmith iron locking wedge seated into top end-grain of handle
    wedge_mesh = box(0.010, 0.026, 0.036, bevel=0.002).rotate(0.0, 0.0, 0.0)
    wedge_part = scene.add(
        "locking_wedge",
        wedge_mesh,
        material=m_edge,
        parent="handle_shaft",
        allow_overlap_with={"handle_shaft", "eye_collar", "collar_lip_top"},
    )
    scene.attach(wedge_part, "bottom", handle, "wedge_mount", embed=0.016)

    # 6. Curved forged pick beak (+X side): graceful downward arc tapering to razor diamond tip
    pick_curve = Curve3D.bezier(
        [
            (0.026, HEAD_Y + 0.004, 0.0),
            (0.115, HEAD_Y + 0.002, 0.0),
            (0.205, HEAD_Y - 0.026, 0.0),
            (0.268, HEAD_Y - 0.072, 0.0),
        ],
        samples=34,
    )
    pick_mesh = loft_along_curve(
        pick_curve,
        [
            (0.00, Profile2D.octagon(0.048, 0.044, chamfer=0.28)),
            (0.20, Profile2D.diamond(0.044, 0.036, bevel=0.20)),
            (0.58, Profile2D.diamond(0.030, 0.022, bevel=0.14)),
            (0.88, Profile2D.diamond(0.014, 0.010, bevel=0.08)),
            (1.00, Profile2D.diamond(0.0025, 0.0025, bevel=0.0)),
        ],
        samples=34,
        resample_count=20,
        crease_angle=34.0,
    )
    # Subtle forged hammer marks near root, keeping sharpened tip crisp!
    pick_mesh = displace(
        pick_mesh,
        strength=0.0011,
        scale=38.0,
        kind="hammered",
        seed=51,
        mask_fn=lambda v: np.clip(1.0 - (v[:, 0] - 0.04) / 0.18, 0.0, 1.0),
    )
    scene.add(
        "pick_beak",
        pick_mesh,
        material=m_steel,
        parent="eye_collar",
        allow_overlap_with={"eye_collar", "collar_lip_top", "collar_lip_bot", "handle_shaft"},
    )

    # 7. Curved forged mattock / chisel adze blade (-X side): flares horizontally into crisp beveled blade
    adze_curve = Curve3D.bezier(
        [
            (-0.026, HEAD_Y + 0.004, 0.0),
            (-0.105, HEAD_Y + 0.000, 0.0),
            (-0.185, HEAD_Y - 0.028, 0.0),
            (-0.236, HEAD_Y - 0.068, 0.0),
        ],
        samples=32,
    )
    adze_mesh = loft_along_curve(
        adze_curve,
        [
            (0.00, Profile2D.octagon(0.048, 0.044, chamfer=0.28)),
            (0.22, Profile2D.rect(0.036, 0.048, fillet=0.008)),
            (0.60, Profile2D.rect(0.022, 0.064, fillet=0.006)),
            (0.88, Profile2D.rect(0.011, 0.074, fillet=0.003)),
            (1.00, Profile2D.rect(0.0024, 0.076, fillet=0.0008)),
        ],
        samples=32,
        resample_count=24,
        crease_angle=34.0,
    )
    adze_mesh = displace(
        adze_mesh,
        strength=0.0010,
        scale=38.0,
        kind="hammered",
        seed=63,
        mask_fn=lambda v: np.clip(1.0 - (-v[:, 0] - 0.04) / 0.15, 0.0, 1.0),
    )
    scene.add(
        "adze_blade",
        adze_mesh,
        material=m_steel,
        parent="eye_collar",
        allow_overlap_with={"eye_collar", "collar_lip_top", "collar_lip_bot", "handle_shaft"},
    )

    # 8. Side iron reinforcement langets (cheek straps) + brass rivets securing the neck
    for side, sx_sign in [("right", 1.0), ("left", -1.0)]:
        strap = box(0.006, 0.155, 0.020, bevel=0.0015).translate(sx_sign * 0.022, HEAD_Y - 0.105, 0.0)
        strap_part = scene.add(
            f"langet_{side}",
            strap,
            material=m_steel,
            parent="eye_collar",
            allow_overlap_with={"handle_shaft", "eye_collar", "collar_lip_bot"},
        )
        for ri, ry in enumerate([HEAD_Y - 0.070, HEAD_Y - 0.115, HEAD_Y - 0.160]):
            rivet = sphere(0.0046, subdivisions=2).scale(0.65, 1.0, 1.0).translate(sx_sign * 0.0255, ry, 0.0)
            scene.add(
                f"rivet_{side}_{ri}",
                rivet,
                material=m_brass,
                parent=strap_part.name,
                allow_overlap_with={strap_part.name, "handle_shaft"},
            )

    # Subtle steel collar band below the langets
    neck_band = torus(0.0235, 0.0036, major_segs=32, minor_segs=12, plane="xz").scale(0.95, 1.2, 1.15)
    scene.add(
        "neck_band",
        neck_band,
        material=m_brass,
        pos=(0.0, HEAD_Y - 0.185, 0.0),
        parent="handle_shaft",
        allow_overlap_with={"handle_shaft", "langet_left", "langet_right"},
    )

    scene.ground_all(0.0)
    return scene


if __name__ == "__main__":
    sc = build()
    print(sc.audit(check_grounding=True).to_compact_text(include_contacts=True))
