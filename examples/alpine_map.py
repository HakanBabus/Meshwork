"""Showcase 3: Alpine River Valley Village Map (64m x 64m) — eroded terrain, river, stone arch bridge, cobblestone road, timber cottages, watchtower, village well, and instanced pine forest & boulders."""

from __future__ import annotations

import math
import numpy as np

from meshwork import (
    Curve3D,
    MeshData,
    Profile2D,
    Scene,
    TerrainField,
    box,
    cone,
    csg_subtract,
    cylinder,
    displace,
    extrude,
    mat_bark,
    mat_emissive,
    mat_foliage,
    mat_stone,
    mat_terrain_biome,
    mat_water,
    mat_wood,
    procedural_oak_tree,
    procedural_pine_tree,
    roof_gable,
    sphere,
    subdivide,
)


def _add_alpine_cottage(
    scene: Scene,
    prefix: str,
    x: float,
    z: float,
    yaw_deg: float,
    width: float,
    length: float,
    wall_h: float,
    roof_mat,
    m_stone,
    m_plaster,
    m_timber,
    m_glow,
) -> None:
    """Build a multi-part medieval alpine timber-framed cottage seated cleanly on terrain."""
    ty = scene.terrain.elevation_at(x, z)
    rot_y = (0.0, yaw_deg, 0.0)
    rad = math.radians(yaw_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def _local_to_world(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        wx = x + lx * ca + lz * sa
        wz = z - lx * sa + lz * ca
        return (wx, ty + ly, wz)

    overlap_grp = {
        "terrain",
        f"{prefix}_plinth",
        f"{prefix}_walls",
        f"{prefix}_roof",
        f"{prefix}_timber",
        f"{prefix}_chimney",
        f"{prefix}_door",
        f"{prefix}_windows",
    }

    # 1. Grounded stone foundation plinth (sunk 0.55m into pad so hillsides never show gaps!)
    plinth_h = 0.95
    plinth = box(width + 0.30, plinth_h, length + 0.30, bevel=0.05)
    scene.add(
        f"{prefix}_plinth",
        plinth,
        material=m_stone,
        pos=(x, ty + plinth_h * 0.5 - 0.50, z),
        rot=rot_y,
        allow_overlap_with=overlap_grp,
    )

    # 2. Warm stucco plaster main walls
    wall_base_y = ty + 0.42
    walls = box(width, wall_h, length, bevel=0.03)
    scene.add(
        f"{prefix}_walls",
        walls,
        material=m_plaster,
        pos=(x, wall_base_y + wall_h * 0.5, z),
        rot=rot_y,
        parent=f"{prefix}_plinth",
        allow_overlap_with=overlap_grp,
    )

    # 3. Half-timber dark oak beams (corner posts + mid-rail + eaves plates)
    beam_parts: list[MeshData] = []
    hw, hl = width * 0.5, length * 0.5
    bw = 0.20
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            beam_parts.append(box(bw, wall_h + 0.06, bw, bevel=0.015).translate(sx * hw, wall_h * 0.5, sz * hl))
    # Mid & top horizontal timber belts (offset 6mm proud of corner posts so faces never coplanarly collide!)
    for by in (wall_h * 0.52, wall_h - 0.08):
        beam_parts.append(box(width + 0.14, 0.16, 0.14, bevel=0.01).translate(0.0, by, hl + 0.006))
        beam_parts.append(box(width + 0.14, 0.16, 0.14, bevel=0.01).translate(0.0, by, -hl - 0.006))
        beam_parts.append(box(0.14, 0.16, length + 0.14, bevel=0.01).translate(hw + 0.006, by, 0.0))
        beam_parts.append(box(0.14, 0.16, length + 0.14, bevel=0.01).translate(-hw - 0.006, by, 0.0))
    scene.add(
        f"{prefix}_timber",
        MeshData.combine(beam_parts),
        material=m_timber,
        pos=(x, wall_base_y, z),
        rot=rot_y,
        parent=f"{prefix}_walls",
        allow_overlap_with=overlap_grp,
    )

    # 4. Steep overhanging gable roof
    pitch_h = width * 0.46
    roof = roof_gable(width, length, pitch_height=pitch_h, overhang=0.45, thickness=0.18)
    scene.add(
        f"{prefix}_roof",
        roof,
        material=roof_mat,
        pos=(x, wall_base_y + wall_h - 0.04, z),
        rot=rot_y,
        parent=f"{prefix}_walls",
        allow_overlap_with=overlap_grp,
    )

    # 5. Stone chimney stack protruding through roof slope
    chim_h = pitch_h + 1.35
    chim = MeshData.combine(
        [
            box(0.72, chim_h, 0.72, bevel=0.03),
            box(0.88, 0.16, 0.88, bevel=0.025).translate(0.0, chim_h * 0.5 + 0.06, 0.0),
        ]
    )
    scene.add(
        f"{prefix}_chimney",
        chim,
        material=m_stone,
        pos=_local_to_world(width * 0.24, 0.42 + wall_h + chim_h * 0.35 - 0.55, -length * 0.18),
        rot=rot_y,
        parent=f"{prefix}_roof",
        allow_overlap_with=overlap_grp,
    )

    # 6. Timber front door + awning + stone step
    door_mesh = MeshData.combine(
        [
            box(1.05, 2.05, 0.18, bevel=0.02).translate(0.0, 1.02, hl + 0.04),
            box(1.35, 0.22, 0.58, bevel=0.03).translate(0.0, 0.08, hl + 0.25),
        ]
    )
    scene.add(
        f"{prefix}_door",
        door_mesh,
        material=m_timber,
        pos=(x, wall_base_y, z),
        rot=rot_y,
        parent=f"{prefix}_walls",
        allow_overlap_with=overlap_grp,
    )

    # 7. Warm glowing cottage windows on front, left, and right facades
    win_meshes = [
        box(0.75, 0.85, 0.14, bevel=0.015).translate(hw * 0.52, wall_h * 0.54, hl + 0.04),
        box(0.75, 0.85, 0.14, bevel=0.015).translate(-hw * 0.52, wall_h * 0.54, hl + 0.04),
        box(0.14, 0.85, 0.80, bevel=0.015).translate(hw + 0.04, wall_h * 0.54, 0.0),
        box(0.14, 0.85, 0.80, bevel=0.015).translate(-hw - 0.04, wall_h * 0.54, 0.0),
    ]
    scene.add(
        f"{prefix}_windows",
        MeshData.combine(win_meshes),
        material=m_glow,
        pos=(x, wall_base_y, z),
        rot=rot_y,
        parent=f"{prefix}_walls",
        allow_overlap_with=overlap_grp,
    )


def _make_pine_template(m_bark, m_pine) -> list[tuple[str, MeshData, object]]:
    """Multi-tiered stylized alpine pine tree template for GPU instancing."""
    trunk = cylinder(0.24, 2.4, radius_top=0.11, segments=10, center=False)
    tiers = []
    specs = [(1.45, 2.3, 1.25), (1.18, 2.1, 2.45), (0.88, 1.9, 3.55), (0.55, 1.5, 4.55)]
    for rad, h, y0 in specs:
        c = cone(rad, h, segments=9, center=False).translate(0.0, y0, 0.0)
        tiers.append(c)
    canopy = MeshData.combine(tiers)
    return [("trunk", trunk, m_bark), ("canopy", canopy, m_pine)]


def _make_boulder_template(m_granite) -> list[tuple[str, MeshData, object]]:
    rock = sphere(0.85, subdivisions=2).scale(1.25, 0.72, 1.0)
    rock = displace(rock, strength=0.22, scale=1.8, kind="worley", seed=88)
    rock = rock.ground(0.0)
    return [("rock", rock, m_granite)]


def build() -> Scene:
    scene = Scene("alpine_river_valley_map")

    # 1. Procedural Alpine Valley Terrain with Hydraulic Erosion, River, Road & Building Pads
    terrain = TerrainField(
        size_x=64.0,
        size_z=64.0,
        resolution=120,
        height_scale=7.5,
        ridge_weight=0.42,
        frequency=0.042,
        octaves=5,
        seed=42,
        valley_bowl=0.45,
    ).erode(iterations=55, strength=0.30)

    # Winding alpine river flowing from west (-X) to east (+X) across center
    river_pts = [(-32.0, 5.5), (-18.0, 3.0), (-6.0, 0.5), (4.0, -1.0), (16.0, -4.5), (32.0, -7.0)]
    terrain.carve_river(river_pts, width=5.6, depth=2.4, bank_width=4.2)

    # Winding village road running south -> north, crossing river right at (0, 0)!
    road_pts = [(-14.0, 26.0), (-7.0, 14.0), (-1.5, 5.5), (0.0, 0.0), (2.0, -7.0), (8.0, -16.0), (18.0, -24.0)]
    terrain.carve_road(road_pts, width=2.8, bank_width=2.2)

    # Flatten 4 architectural pads: 3 cottages + 1 watchtower ridge + village well square
    pad_c1 = (-12.5, 11.5)
    pad_c2 = (11.0, 10.5)
    pad_c3 = (-11.5, -12.5)
    pad_tower = (15.5, -14.0)
    pad_well = (-3.5, 10.5)

    terrain.flatten_pad(*pad_c1, radius=4.6, blend_width=2.6)
    terrain.flatten_pad(*pad_c2, radius=4.4, blend_width=2.6)
    terrain.flatten_pad(*pad_c3, radius=4.6, blend_width=2.6)
    terrain.flatten_pad(*pad_tower, radius=3.8, blend_width=2.6)
    terrain.flatten_pad(*pad_well, radius=2.4, blend_width=1.8)

    # Register terrain + translucent river water plane
    scene.add_terrain(
        terrain,
        name="terrain",
        material=mat_terrain_biome(tiling=(12.0, 12.0)),
        skirt_depth=2.5,
        snow_ratio=0.76,
        add_water=True,
        water_material=mat_water((0.12, 0.42, 0.56), alpha=0.82),
    )

    # Shared PBR architectural materials
    m_stone = mat_stone("granite", tiling=(2.0, 2.0), seed=61)
    m_cobble = mat_stone("cobble", tiling=(3.0, 3.0), seed=67)
    m_plaster = mat_stone("plaster", tiling=(2.0, 2.0), seed=71)
    m_slate = mat_stone("slate_roof", tiling=(3.0, 3.0), seed=79)
    m_terra = mat_stone("terracotta_roof", tiling=(3.0, 3.0), seed=83)
    m_timber = mat_wood("dark_timber", tiling=(2.0, 2.0), seed=19)
    m_glow = mat_emissive("window_warm", color=(1.0, 0.72, 0.28))

    # 2. Stone Arch Bridge spanning cleanly across the river at (0, 0) along Z with sloped road approach ramps!
    wl = terrain.water_level
    bridge_span = 11.0
    bridge_w = 3.8
    deck_y = wl + 1.85
    bridge_body = box(bridge_w, 2.9, bridge_span, bevel=0.06).translate(0.0, deck_y - 1.45, 0.0)
    arch_prof = Profile2D.arch(6.2, 2.25, spring_height=0.35, segments=26)
    arch_prism = extrude(arch_prof, height=bridge_w + 1.2, center_y=True)
    arch_cutter = arch_prism.rotate(-90.0, 0.0, 0.0).rotate(0.0, 90.0, 0.0).translate(0.0, wl - 0.65, 0.0)
    bridge_mesh = csg_subtract(bridge_body, arch_cutter)

    # Sloped stone approach ramps connecting bridge ends cleanly down into the south & north cobblestone roads
    ramps = []
    for sz in (-1.0, 1.0):
        ramp = (
            box(bridge_w - 0.2, 0.9, 2.8, bevel=0.04)
            .rotate(sz * 16.0, 0.0, 0.0)
            .translate(0.0, deck_y - 0.72, sz * (bridge_span * 0.5 + 1.15))
        )
        ramps.append(ramp)

    # Twin stone parapet walls + coping caps + 4 corner bollards
    parapets = []
    for sx in (-1.0, 1.0):
        px = sx * (bridge_w * 0.5 - 0.22)
        parapets.append(box(0.42, 0.92, bridge_span, bevel=0.04).translate(px, deck_y + 0.44, 0.0))
        parapets.append(box(0.54, 0.14, bridge_span + 0.16, bevel=0.03).translate(px, deck_y + 0.94, 0.0))
        for sz in (-1.0, 1.0):
            parapets.append(box(0.66, 1.24, 0.66, bevel=0.04).translate(px, deck_y + 0.60, sz * (bridge_span * 0.5 - 0.30)))
    scene.add(
        "stone_arch_bridge",
        MeshData.combine([bridge_mesh, *ramps, *parapets]),
        material=m_cobble,
        allow_overlap_with={"terrain", "terrain_water"},
    )
    scene.allow_overlap("stone_arch_bridge", "terrain")

    # 3. Three Distinct Alpine Timber-Framed Cottages seated on flattened pads
    _add_alpine_cottage(
        scene, "cottage_west", *pad_c1, yaw_deg=145.0, width=5.2, length=6.2, wall_h=2.9,
        roof_mat=m_terra, m_stone=m_stone, m_plaster=m_plaster, m_timber=m_timber, m_glow=m_glow,
    )
    _add_alpine_cottage(
        scene, "cottage_east", *pad_c2, yaw_deg=-130.0, width=4.8, length=5.6, wall_h=2.7,
        roof_mat=m_slate, m_stone=m_stone, m_plaster=m_plaster, m_timber=m_timber, m_glow=m_glow,
    )
    _add_alpine_cottage(
        scene, "cottage_north", *pad_c3, yaw_deg=32.0, width=5.4, length=6.4, wall_h=3.0,
        roof_mat=m_terra, m_stone=m_stone, m_plaster=m_plaster, m_timber=m_timber, m_glow=m_glow,
    )

    # 4. Stone Ridge Watchtower overlooking the valley
    tw_x, tw_z = pad_tower
    tw_y = terrain.elevation_at(tw_x, tw_z)
    tw_ov = {"terrain", "watchtower_body", "watchtower_battlement", "watchtower_roof", "watchtower_beacon"}
    tower_body = cylinder(2.15, 7.6, radius_top=1.82, segments=10, bevel=0.06, center=False).translate(tw_x, tw_y - 0.65, tw_z)
    scene.add("watchtower_body", tower_body, material=m_stone, allow_overlap_with=tw_ov)

    # Flared stone machicolation gallery + 8 stone merlons
    top_y = tw_y - 0.65 + 7.6
    gallery = cylinder(2.25, 0.95, radius_top=2.35, segments=10, bevel=0.05, center=False).translate(tw_x, top_y - 0.15, tw_z)
    merlons = [gallery]
    for i in range(8):
        a = i * (2.0 * math.pi / 8.0)
        mx = tw_x + 2.05 * math.cos(a)
        mz = tw_z + 2.05 * math.sin(a)
        merlons.append(box(0.68, 0.72, 0.42, bevel=0.03).rotate(0.0, -math.degrees(a) + 90.0, 0.0).translate(mx, top_y + 1.05, mz))
    scene.add("watchtower_battlement", MeshData.combine(merlons), material=m_cobble, parent="watchtower_body", allow_overlap_with=tw_ov)

    tower_roof = cone(2.55, 3.2, segments=10, center=False).translate(tw_x, top_y + 0.95, tw_z)
    scene.add("watchtower_roof", tower_roof, material=m_slate, parent="watchtower_battlement", allow_overlap_with=tw_ov)

    # Warm glowing tower slit windows
    beacons = [
        box(0.32, 0.95, 0.32).translate(tw_x + 1.88 * math.cos(a), top_y - 2.0, tw_z + 1.88 * math.sin(a))
        for a in (0.0, math.pi * 0.5, math.pi, math.pi * 1.5)
    ]
    scene.add("watchtower_beacon", MeshData.combine(beacons), material=m_glow, parent="watchtower_body", allow_overlap_with=tw_ov)

    # 5. Village Cobblestone Well on the south plaza
    wx, wz = pad_well
    wy = terrain.elevation_at(wx, wz)
    well_ov = {"terrain", "village_well_base", "village_well_canopy"}
    well_ring = csg_subtract(
        cylinder(1.05, 1.05, segments=16, bevel=0.04, center=False),
        cylinder(0.75, 1.30, segments=16, center=False),
    ).translate(wx, wy - 0.15, wz)
    scene.add("village_well_base", well_ring, material=m_cobble, allow_overlap_with=well_ov)

    well_posts = MeshData.combine(
        [
            box(0.16, 1.95, 0.16, bevel=0.015).translate(wx - 0.86, wy + 1.35, wz),
            box(0.16, 1.95, 0.16, bevel=0.015).translate(wx + 0.86, wy + 1.35, wz),
            roof_gable(2.1, 1.9, 0.95, overhang=0.22, thickness=0.10).translate(wx, wy + 2.20, wz),
        ]
    )
    scene.add("village_well_canopy", well_posts, material=m_timber, parent="village_well_base", allow_overlap_with=well_ov)

    # 6. GPU-Instanced Alpine Pine Forest & Granite Boulders respecting roads, river, bridge & building pads
    avoid_zones = [
        (0.0, 0.0, 7.5),     # bridge clearing
        (*pad_c1, 6.2),
        (*pad_c2, 6.0),
        (*pad_c3, 6.2),
        (*pad_tower, 5.2),
        (*pad_well, 4.0),
    ]
    pine_tpl = procedural_pine_tree(height=6.8, crown_radius=1.95, seed=108)
    scene.scatter_on_terrain(
        "pine_forest",
        pine_tpl,
        count=58,
        seed=108,
        min_spacing=3.2,
        max_slope_deg=34.0,
        scale_range=(0.78, 1.32),
        sink=0.22,
        align_normal=0.06,
        avoid_zones=avoid_zones,
        margin=2.8,
    )

    oak_tpl = procedural_oak_tree(height=6.2, canopy_radius=2.5, seed=77)
    scene.scatter_on_terrain(
        "village_oaks",
        oak_tpl,
        count=14,
        seed=309,
        min_spacing=4.5,
        max_slope_deg=26.0,
        scale_range=(0.82, 1.18),
        sink=0.20,
        align_normal=0.05,
        avoid_zones=avoid_zones,
        margin=3.5,
    )

    boulder_tpl = _make_boulder_template(mat_stone("rock", tiling=(1.8, 1.8), seed=91))
    scene.scatter_on_terrain(
        "granite_boulders",
        boulder_tpl,
        count=32,
        seed=204,
        min_spacing=3.5,
        max_slope_deg=44.0,
        scale_range=(0.55, 1.45),
        sink=0.25,
        align_normal=0.35,
        avoid_water=False,
        avoid_zones=avoid_zones,
        margin=3.0,
    )

    return scene


if __name__ == "__main__":
    sc = build()
    print(sc.audit().to_compact_text())
