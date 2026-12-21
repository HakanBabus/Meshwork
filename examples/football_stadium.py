"""Showcase 4: UEFA Elite Football Stadium ("Aether Arena") — FIFA 105x68m pitch, 2-tier wrap-around bowl, 10,000+ hardware-instanced colored seats, VIP skyboxes, LED ribbons, goals+3D nets, dugouts, exoskeleton ribs, cantilever trusses, twin mega-arches, floodlights & HD Jumbotrons."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from meshwork import (
    Curve3D,
    MeshData,
    Profile2D,
    Scene,
    box,
    cantilever_truss_beam,
    cylinder,
    decal_plate,
    football_goal_assembly,
    make_football_pitch_material,
    make_led_ribbon_material,
    make_scoreboard_material,
    mat_emissive,
    mat_glass,
    mat_metal,
    mat_paint,
    mat_rubber,
    mat_solid,
    mat_stone,
    plane,
    stadium_seat_mesh,
    strut,
    sweep,
    tube_along_curve,
)
from meshwork.core.math3d import mat4_rotate_euler, mat4_translate


# ---------------------------------------------------------------------------
# Continuous Stadium Rounded-Rectangle Bowl Parameterization (360° wrap)
# ---------------------------------------------------------------------------

STRAIGHT_HX = 42.0   # Straight half-length along X (total straight = 84m)
STRAIGHT_HZ = 22.0   # Straight half-width along Z (total straight = 44m)
BASE_CORNER_R = 19.5  # Base corner radius -> inner bowl wall at X=±61.5m, Z=±41.5m


def _rounded_rect_loop(offset_d: float, n_straight_x: int = 24, n_straight_z: int = 14, n_corner: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Return ordered CCW (points_xz (M,2), outward_normals_xz (M,2)) around the stadium perimeter at radial offset `offset_d`."""
    r = BASE_CORNER_R + float(offset_d)
    hx, hz = STRAIGHT_HX, STRAIGHT_HZ
    pts: list[tuple[float, float]] = []
    nors: list[tuple[float, float]] = []

    def _add_seg(x0: float, z0: float, x1: float, z1: float, nx: float, nz: float, n: int) -> None:
        for i in range(n):
            t = i / n
            pts.append((x0 + (x1 - x0) * t, z0 + (z1 - z0) * t))
            nors.append((nx, nz))

    def _add_arc(cx: float, cz: float, a0: float, a1: float, n: int) -> None:
        for i in range(n):
            a = a0 + (a1 - a0) * (i / n)
            ca, sa = math.cos(a), math.sin(a)
            pts.append((cx + r * ca, cz + r * sa))
            nors.append((ca, sa))

    # South straight (+Z), SE corner, East straight (+X), NE corner, North straight (-Z), NW corner, West straight (-X), SW corner
    _add_seg(-hx, hz + r, hx, hz + r, 0.0, 1.0, n_straight_x)
    _add_arc(hx, hz, math.pi * 0.5, 0.0, n_corner)
    _add_seg(hx + r, hz, hx + r, -hz, 1.0, 0.0, n_straight_z)
    _add_arc(hx, -hz, 0.0, -math.pi * 0.5, n_corner)
    _add_seg(hx, -(hz + r), -hx, -(hz + r), 0.0, -1.0, n_straight_x)
    _add_arc(-hx, -hz, -math.pi * 0.5, -math.pi, n_corner)
    _add_seg(-(hx + r), -hz, -(hx + r), hz, -1.0, 0.0, n_straight_z)
    _add_arc(-hx, hz, math.pi, math.pi * 0.5, n_corner)

    return np.asarray(pts, dtype=np.float64), np.asarray(nors, dtype=np.float64)


def _revolve_profile_along_bowl(
    section_dy: Sequence[tuple[float, float]],
    n_straight_x: int = 24,
    n_straight_z: int = 14,
    n_corner: int = 10,
    closed_section: bool = True,
    wave_amp: float = 0.0,
    crease_angle: float = 36.0,
) -> MeshData:
    """Sweep a 2D (offset_d, y) architectural cross-section cleanly around the full 360° stadium perimeter!"""
    base_pts, base_nors = _rounded_rect_loop(0.0, n_straight_x, n_straight_z, n_corner)
    M = len(base_pts)
    K = len(section_dy)

    verts = np.zeros((M, K, 3), dtype=np.float64)
    uvs = np.zeros((M, K, 2), dtype=np.float32)

    # Compute perimeter arc-length u for clean UV mapping
    closed_b = np.vstack([base_pts, base_pts[0:1]])
    cum_u = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed_b, axis=0), axis=1))])
    perim_len = float(cum_u[-1])

    for i in range(M):
        bx, bz = base_pts[i]
        nx, nz = base_nors[i]
        # Optional subtle architectural wave along roof perimeter (higher over midfield stands!)
        wave = 0.0
        if abs(wave_amp) > 1e-5:
            # Smooth elevation swell along long sidelines
            wave = wave_amp * (1.0 - (bx / 78.0) ** 2) * (abs(bz) / 62.0)
        for j, (d_off, y_val) in enumerate(section_dy):
            x = bx + nx * d_off
            z = bz + nz * d_off
            verts[i, j] = [x, y_val + wave, z]
            uvs[i, j] = [cum_u[i] / 12.0, j / max(K - 1, 1)]

    verts_flat = verts.reshape(-1, 3)
    uvs_flat = uvs.reshape(-1, 2)
    faces: list[list[int]] = []
    j_segs = K if closed_section else (K - 1)
    for i in range(M):
        inext = (i + 1) % M
        for j in range(j_segs):
            jnext = (j + 1) % K
            a = i * K + j
            b = inext * K + j
            c = inext * K + jnext
            d = i * K + jnext
            faces.append([a, b, c])
            faces.append([a, c, d])

    return MeshData(
        vertices=verts_flat,
        faces=np.asarray(faces, dtype=np.int32),
        uvs=uvs_flat,
        crease_angle=crease_angle,
        uv_mode="preserve",
    ).fix_winding()


def _build_dugout(m_frame, m_glass, m_seat_red, m_bench) -> list[tuple[str, MeshData, object]]:
    """Detailed glass-canopy team technical dugout with 8 padded substitute seats."""
    width = 8.4
    depth = 1.65
    height = 2.15
    # Raised platform floor
    base = box(width, 0.14, depth, bevel=0.02).translate(0.0, 0.07, 0.0)
    # Curved aluminum C-ribs
    ribs = []
    for rx in np.linspace(-width * 0.48, width * 0.48, 5):
        c = Curve3D.bezier([(rx, 0.12, -depth * 0.45), (rx, height, -depth * 0.45), (rx, height + 0.15, depth * 0.35)], samples=12)
        ribs.append(tube_along_curve(c, radius=0.045, segments=8))
    ribs.append(strut((-width * 0.48, height, -depth * 0.45), (width * 0.48, height, -depth * 0.45), 0.045))
    ribs.append(strut((-width * 0.48, height + 0.12, depth * 0.32), (width * 0.48, height + 0.12, depth * 0.32), 0.045))
    frame = MeshData.combine([base, *ribs])

    # Curved tinted polycarbonate canopy + rear panel + side glass walls
    glass_back = box(width - 0.08, height - 0.15, 0.04).translate(0.0, height * 0.52, -depth * 0.45)
    glass_top = box(width - 0.08, 0.04, depth * 0.92).rotate(8.0, 0.0, 0.0).translate(0.0, height + 0.06, -0.02)
    glass_l = box(0.04, height - 0.15, depth * 0.85).translate(-width * 0.48, height * 0.52, -0.04)
    glass_r = box(0.04, height - 0.15, depth * 0.85).translate(width * 0.48, height * 0.52, -0.04)
    glass = MeshData.combine([glass_back, glass_top, glass_l, glass_r])

    # 8 padded sport coach/sub chairs inside dugout
    seat_tpl = stadium_seat_mesh(width=0.52, depth=0.48, height=0.78)
    seats = MeshData.combine([seat_tpl.translate(sx, 0.14, -0.10) for sx in np.linspace(-width * 0.40, width * 0.40, 8)])
    return [("frame", frame, m_frame), ("glass", glass, m_glass), ("seats", seats, m_seat_red)]


def _build_corner_flag(m_pole, m_flag) -> list[tuple[str, MeshData, object]]:
    pole = cylinder(0.024, 1.65, segments=10, center=False)
    # Fluttering curved crimson corner pennant
    flag_pts = np.array(
        [
            [0.02, 1.63, 0.0],
            [0.44, 1.50, 0.06],
            [0.02, 1.32, 0.0],
            [0.02, 1.63, 0.025],
            [0.44, 1.50, 0.085],
            [0.02, 1.32, 0.025],
        ],
        dtype=np.float64,
    )
    flag_faces = np.array(
        [[0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2], [2, 5, 3], [2, 3, 0]],
        dtype=np.int32,
    )
    pennant = MeshData(flag_pts, flag_faces, crease_angle=45.0).fix_winding()
    return [("pole", pole, m_pole), ("pennant", pennant, m_flag)]


def _build_floodlight_bank(m_metal, m_led) -> list[tuple[str, MeshData, object]]:
    """Detailed overhead stadium LED floodlight array bank (housing + heatsink fins + 8 bright LED pods)."""
    housing = box(4.6, 0.95, 0.65, bevel=0.06)
    mount = box(0.32, 1.15, 0.32, bevel=0.03).translate(0.0, 0.85, -0.15)
    body = MeshData.combine([housing, mount])
    pods = []
    for px in np.linspace(-1.85, 1.85, 4):
        for py in (-0.20, 0.20):
            pods.append(box(0.82, 0.32, 0.14, bevel=0.02).translate(px, py, 0.32))
    leds = MeshData.combine(pods)
    return [("housing", body, m_metal), ("leds", leds, m_led)]


def build() -> Scene:
    scene = Scene("aether_arena_stadium")

    # -----------------------------------------------------------------------
    # 1. Rich Architectural & Sports PBR Materials
    # -----------------------------------------------------------------------
    m_pitch = make_football_pitch_material(124.0, 86.0, 105.0, 68.0, width_px=2048, height_px=1420)
    m_concrete = mat_stone("granite", tiling=(24.0, 6.0), seed=101)
    m_concrete_dark = mat_solid("concrete_dark", (0.28, 0.30, 0.34), metallic=0.05, roughness=0.82)
    m_plaza = mat_stone("cobble", tiling=(32.0, 26.0), seed=55)
    m_steel = mat_metal("steel", roughness=0.26, tiling=(4.0, 4.0))
    m_titanium = mat_metal("aluminum", roughness=0.22, tiling=(8.0, 4.0))
    m_rib_white = mat_paint("facade_rib", (0.90, 0.92, 0.96), roughness=0.24, metallic=0.20)
    m_glass = mat_glass((0.68, 0.84, 0.96), alpha=0.40)
    m_polycarb = mat_glass((0.78, 0.88, 0.98), alpha=0.52)
    m_white_goal = mat_paint("goal_white", (0.96, 0.97, 0.98), roughness=0.22, metallic=0.12)
    m_net = mat_solid("goal_net", (0.93, 0.95, 0.97), metallic=0.0, roughness=0.55)
    m_led_ad = make_led_ribbon_material()
    m_led_ad.uv_tiling = (0.065, 0.96)
    m_led_mid = make_led_ribbon_material(
        "AETHER ARENA   *   UEFA CHAMPIONS FINAL   *   CAPACITY 48,000   *   ",
        bg=(0.05, 0.11, 0.32),
        accent=(1.0, 0.78, 0.18),
    )
    m_led_mid.uv_tiling = (-0.55, 1.0)
    m_jumbotron = make_scoreboard_material("AETHER", "TITANS", "2 - 1", "88:42", "CHAMPIONS FINAL")
    m_vip_glow = mat_emissive("vip_suite_glow", (1.0, 0.78, 0.44), strength=0.85)
    m_facade_glow = mat_emissive("facade_led", (0.18, 0.62, 1.0), strength=1.10)
    m_flood_led = mat_emissive("floodlight_led", (1.0, 0.98, 0.94), strength=2.6)
    m_seat_base = mat_solid("stadium_seat", (1.0, 1.0, 1.0), metallic=0.05, roughness=0.34)
    m_seat_red = mat_paint("dugout_seat", (0.82, 0.14, 0.16), roughness=0.35, metallic=0.05)
    m_stair = mat_solid("stair_concrete", (0.58, 0.60, 0.62), metallic=0.0, roughness=0.86)
    m_crimson = mat_paint("corner_flag_red", (0.90, 0.14, 0.16), roughness=0.42, metallic=0.0)

    # -----------------------------------------------------------------------
    # 2. Grand Stadium Site Plaza & Regulation FIFA 105m x 68m Pitch
    # -----------------------------------------------------------------------
    plaza = box(216.0, 1.8, 178.0, bevel=0.35).translate(0.0, -0.92, 0.0)
    scene.add("site_plaza", plaza, material=m_plaza, tags={"ground", "terrain"})

    pitch_mesh = plane(124.0, 86.0, segs_x=8, segs_z=8, y=0.04, thickness=0.08)
    scene.add("pitch_surface", pitch_mesh, material=m_pitch, parent="site_plaza", tags={"ground"}, allow_overlap_with={"site_plaza"})

    # Glowing perimeter LED advertising boards around all 4 sides (planar vertical UVs so text is crisp & upright!)
    led_h = 1.05
    led_pieces = [
        box(112.0, led_h, 0.28, bevel=0.03).translate(0.0, led_h * 0.5, -38.2),
        box(112.0, led_h, 0.28, bevel=0.03).translate(0.0, led_h * 0.5, 38.2),
        box(0.28, led_h, 74.0, bevel=0.03).translate(-58.0, led_h * 0.5, 0.0),
        box(0.28, led_h, 74.0, bevel=0.03).translate(58.0, led_h * 0.5, 0.0),
    ]
    led_mesh = MeshData.combine(led_pieces)
    # Fix box UV vertical flip so LED text reads right-side-up around the entire pitch
    scene.add("pitch_led_boards", led_mesh, material=m_led_ad, parent="pitch_surface", allow_overlap_with={"pitch_surface", "site_plaza"})

    # -----------------------------------------------------------------------
    # 3. Regulation FIFA Goals (7.32m x 2.44m) + 3D Nets + 4 Corner Flags + Dugouts + Tunnel
    # -----------------------------------------------------------------------
    goal_frame, goal_net = football_goal_assembly(width=7.32, height=2.44, depth_top=1.05, depth_bot=2.15)
    for gname, gx, gyaw in [("goal_east", 52.5, -90.0), ("goal_west", -52.5, 90.0)]:
        scene.add(
            f"{gname}_frame",
            goal_frame,
            material=m_white_goal,
            pos=(gx, 0.03, 0.0),
            rot=(0.0, gyaw, 0.0),
            parent="pitch_surface",
            allow_overlap_with={"pitch_surface", "site_plaza", f"{gname}_net"},
        )
        scene.add(
            f"{gname}_net",
            goal_net,
            material=m_net,
            pos=(gx, 0.03, 0.0),
            rot=(0.0, gyaw, 0.0),
            parent=f"{gname}_frame",
            tags={"strings"},
            allow_overlap_with={f"{gname}_frame", "pitch_surface", "site_plaza"},
        )

    # 4 Instanced Corner Flags at exact FIFA corners (±52.5, ±34.0)
    flag_tpl = _build_corner_flag(m_white_goal, m_crimson)
    flag_xforms = [
        mat4_translate(sx * 52.5, 0.03, sz * 34.0) @ mat4_rotate_euler(0.0, yaw, 0.0)
        for sx, sz, yaw in [(1, 1, 220), (1, -1, 140), (-1, 1, -40), (-1, -1, 40)]
    ]
    scene.add_instances("corner_flags", flag_tpl, flag_xforms)

    # Twin Glass-Canopy Team Dugouts along South technical touchline (facing pitch -Z)
    dug_tpl = _build_dugout(m_titanium, m_glass, m_seat_red, m_concrete_dark)
    dug_xforms = [
        mat4_translate(-14.5, 0.03, 36.2) @ mat4_rotate_euler(0.0, 180.0, 0.0),
        mat4_translate(14.5, 0.03, 36.2) @ mat4_rotate_euler(0.0, 180.0, 0.0),
    ]
    scene.add_instances("team_dugouts", dug_tpl, dug_xforms)

    # Midfield Player Tunnel Canopy emerging from South stand
    tun_arch = MeshData.combine(
        [
            box(5.6, 3.0, 4.4, bevel=0.18).translate(0.0, 1.5, 41.0),
            box(4.4, 2.5, 0.4).translate(0.0, 1.25, 38.85),
        ]
    )
    scene.add(
        "player_tunnel",
        tun_arch,
        material=m_concrete_dark,
        parent="site_plaza",
        allow_overlap_with={"site_plaza", "pitch_surface", "bowl_lower_concrete", "pitch_led_boards"},
    )

    # -----------------------------------------------------------------------
    # 4. Wrap-Around 2-Tier Stepped Seating Bowl + VIP Skyboxes + Balustrades
    # -----------------------------------------------------------------------
    # Lower tier: front pitch wall + 12 stepped rows (tread=0.90m, rise=0.45m -> 26.6 deg) + concourse + solid outer base
    lower_rows = 12
    lower_tread = 0.90
    lower_rise = 0.45
    lower_y0 = 1.55
    lower_sec: list[tuple[float, float]] = [(0.0, 0.0), (0.0, lower_y0)]
    for r_i in range(lower_rows):
        d0 = r_i * lower_tread
        y0 = lower_y0 + r_i * lower_rise
        lower_sec.append((d0 + lower_tread, y0))
        lower_sec.append((d0 + lower_tread, y0 + lower_rise))
    lower_top_d = lower_rows * lower_tread  # 10.8m
    lower_top_y = lower_y0 + lower_rows * lower_rise  # 6.95m
    lower_sec.extend([(lower_top_d + 3.2, lower_top_y), (lower_top_d + 4.8, lower_top_y), (25.5, 0.0)])

    bowl_lower = _revolve_profile_along_bowl(lower_sec, crease_angle=35.0)
    scene.add(
        "bowl_lower_concrete",
        bowl_lower,
        material=m_concrete,
        parent="site_plaza",
        allow_overlap_with={"site_plaza", "pitch_surface", "player_tunnel", "bowl_lower_balustrade", "vip_skybox_ring", "bowl_upper_concrete", "exterior_ribs", "exterior_cladding"},
    )

    # Front glass safety balustrade around lower tier
    bal_low_sec = [(0.02, lower_y0), (0.14, lower_y0), (0.14, lower_y0 + 0.95), (0.02, lower_y0 + 0.95)]
    scene.add(
        "bowl_lower_balustrade",
        _revolve_profile_along_bowl(bal_low_sec, crease_angle=35.0),
        material=m_glass,
        parent="bowl_lower_concrete",
        allow_overlap_with={"bowl_lower_concrete"},
    )

    # Mid-Level VIP Executive Skybox Ring (glowing interior + tinted panoramic glass + 360 LED fascia!)
    vip_y0 = lower_top_y
    vip_y1 = vip_y0 + 3.85  # 10.80m
    vip_glow_sec = [(lower_top_d + 2.8, vip_y0 + 0.4), (lower_top_d + 3.5, vip_y0 + 0.4), (lower_top_d + 3.5, vip_y1 - 0.5), (lower_top_d + 2.8, vip_y1 - 0.5)]
    scene.add(
        "vip_warm_interior",
        _revolve_profile_along_bowl(vip_glow_sec, crease_angle=40.0),
        material=m_vip_glow,
        parent="bowl_lower_concrete",
        allow_overlap_with={"bowl_lower_concrete", "vip_glass_facade", "bowl_upper_concrete"},
    )
    vip_glass_sec = [(lower_top_d + 2.35, vip_y0), (lower_top_d + 2.55, vip_y0), (lower_top_d + 2.55, vip_y1), (lower_top_d + 2.35, vip_y1)]
    scene.add(
        "vip_glass_facade",
        _revolve_profile_along_bowl(vip_glass_sec, crease_angle=40.0),
        material=m_glass,
        parent="bowl_lower_concrete",
        allow_overlap_with={"bowl_lower_concrete", "vip_warm_interior", "bowl_upper_concrete"},
    )

    # 360-degree Watertight Glowing Mid-Tier LED Fascia Ribbon right under the upper tier overhang
    upper_d0 = lower_top_d + 0.65  # 11.45m
    upper_y0 = vip_y1 + 0.25       # 11.05m
    led_mid_sec = [
        (upper_d0 - 0.14, upper_y0 - 0.98),
        (upper_d0 + 0.04, upper_y0 - 0.98),
        (upper_d0 + 0.04, upper_y0 + 0.12),
        (upper_d0 - 0.14, upper_y0 + 0.12),
    ]
    led_mid_mesh = _revolve_profile_along_bowl(led_mid_sec, closed_section=True, crease_angle=35.0)
    # Assign exact upright [0..1] V on the inward vertical face (j=3 top -> v=1, j=0 bottom -> v=0)
    led_mid_mesh.uvs[:, 1] = np.clip((led_mid_mesh.vertices[:, 1] - (upper_y0 - 0.98)) / 1.10, 0.0, 1.0)
    scene.add(
        "midtier_led_ribbon",
        led_mid_mesh,
        material=m_led_mid,
        parent="bowl_upper_concrete",
        allow_overlap_with={"bowl_upper_concrete", "bowl_upper_balustrade", "vip_glass_facade"},
    )

    # Upper Tier Concrete Terracing (15 steeper rows + full enclosed rear acoustic drum up to roof rim!)
    upper_rows = 15
    upper_tread = 0.85
    upper_rise = 0.62
    upper_sec: list[tuple[float, float]] = [(upper_d0, upper_y0 - 1.05), (upper_d0, upper_y0)]
    for r_i in range(upper_rows):
        d0 = upper_d0 + r_i * upper_tread
        y0 = upper_y0 + r_i * upper_rise
        upper_sec.append((d0 + upper_tread, y0))
        upper_sec.append((d0 + upper_tread, y0 + upper_rise))
    upper_top_d = upper_d0 + upper_rows * upper_tread  # 24.20m
    upper_top_y = upper_y0 + upper_rows * upper_rise   # 20.35m
    upper_sec.extend(
        [
            (upper_top_d + 2.4, upper_top_y),
            (upper_top_d + 2.7, 27.4),   # Full monumental acoustic rear enclosure up to roof rim!
            (upper_top_d + 3.4, 27.4),
            (upper_top_d + 3.4, vip_y0),
            (lower_top_d + 4.4, vip_y0),
            (lower_top_d + 3.2, upper_y0 - 1.05),
        ]
    )
    scene.add(
        "bowl_upper_concrete",
        _revolve_profile_along_bowl(upper_sec, crease_angle=35.0),
        material=m_concrete,
        parent="bowl_lower_concrete",
        allow_overlap_with={"bowl_lower_concrete", "vip_warm_interior", "vip_glass_facade", "midtier_led_ribbon", "bowl_upper_balustrade", "exterior_ribs", "exterior_cladding", "roof_trusses"},
    )

    bal_up_sec = [(upper_d0 + 0.02, upper_y0), (upper_d0 + 0.14, upper_y0), (upper_d0 + 0.14, upper_y0 + 1.05), (upper_d0 + 0.02, upper_y0 + 1.05)]
    scene.add(
        "bowl_upper_balustrade",
        _revolve_profile_along_bowl(bal_up_sec, crease_angle=35.0),
        material=m_glass,
        parent="bowl_upper_concrete",
        allow_overlap_with={"bowl_upper_concrete", "midtier_led_ribbon"},
    )

    # -----------------------------------------------------------------------
    # 5. ~10,500+ Hardware-Instanced Molded 3D Stadium Seats with Team Mosaic Colors!
    # -----------------------------------------------------------------------
    seat_mesh = stadium_seat_mesh(width=0.48, depth=0.44, height=0.58)
    seat_xforms: list[np.ndarray] = []
    seat_colors: list[tuple[float, float, float, float]] = []

    def _populate_tier_seats(n_rows: int, d_start: float, y_start: float, tread: float, rise: float, tier_idx: int) -> None:
        # Sample dense loop at mid-tier to compute consistent radial aisle angles
        for r_i in range(n_rows):
            d_row = d_start + (r_i + 0.52) * tread
            y_row = y_start + r_i * rise
            pts, nors = _rounded_rect_loop(d_row, n_straight_x=36, n_straight_z=20, n_corner=14)
            closed_p = np.vstack([pts, pts[0:1]])
            seg_d = np.linalg.norm(np.diff(closed_p, axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg_d)])
            total_l = float(cum[-1])
            pitch_spacing = 0.88  # ~10,500 crisp individual seats across all 27 rows!
            n_seats = int(total_l / pitch_spacing)
            s_vals = np.linspace(0.0, total_l, n_seats, endpoint=False)

            for s in s_vals:
                # Leave crisp 1.4m radial stair aisles every 19m along perimeter!
                if (s % 19.0) < 1.35:
                    continue
                idx = int(np.searchsorted(cum, s, side="right")) - 1
                idx = max(0, min(idx, len(pts) - 1))
                inext = (idx + 1) % len(pts)
                u = (s - cum[idx]) / max(cum[idx + 1] - cum[idx], 1e-6)
                px = (1 - u) * pts[idx, 0] + u * pts[inext, 0]
                pz = (1 - u) * pts[idx, 1] + u * pts[inext, 1]
                nx = (1 - u) * nors[idx, 0] + u * nors[inext, 0]
                nz = (1 - u) * nors[idx, 1] + u * nors[inext, 1]
                # Skip player tunnel cutout at south lower midfield
                if tier_idx == 0 and r_i < 5 and pz > 35.0 and abs(px) < 3.4:
                    continue
                # Face inward (-nx, -nz): local +Z -> (-nx, -nz)
                yaw_deg = math.degrees(math.atan2(-nx, -nz))
                seat_xforms.append(mat4_translate(px, y_row, pz) @ mat4_rotate_euler(0.0, yaw_deg, 0.0))

                # Club mosaic seat coloring: Royal Navy + Electric Blue + Crisp White club stripe + Gold VIP tribune!
                if tier_idx == 0 and pz > 35.0 and abs(px) < 18.0 and (6 <= r_i <= 10):
                    col = (0.86, 0.68, 0.22, 1.0)  # Gold VIP director's box seats
                elif (tier_idx == 0 and r_i in (5, 6)) or (tier_idx == 1 and r_i in (7, 8)):
                    col = (0.93, 0.95, 0.98, 1.0)  # Crisp white club stripe
                elif (r_i % 3 == 0) or (int(s / 19.0) % 2 == 0 and r_i % 2 == 0):
                    col = (0.09, 0.28, 0.66, 1.0)  # Electric royal blue
                else:
                    col = (0.05, 0.16, 0.44, 1.0)  # Deep stadium navy
                seat_colors.append(col)

    _populate_tier_seats(lower_rows, 0.0, lower_y0, lower_tread, lower_rise, tier_idx=0)
    _populate_tier_seats(upper_rows, upper_d0, upper_y0, upper_tread, upper_rise, tier_idx=1)
    scene.add_instances("stadium_seats", [("seat", seat_mesh, m_seat_base)], seat_xforms, colors=seat_colors)

    # -----------------------------------------------------------------------
    # 6. Sculptural Exterior Exoskeleton Ribs + Illuminated Facade Cladding Bands
    # -----------------------------------------------------------------------
    rib_pts, rib_nors = _rounded_rect_loop(0.0, n_straight_x=14, n_straight_z=8, n_corner=5)
    # Build 48 evenly distributed sweeping exterior structural ribs + upper roof anchor pylons
    n_ribs = len(rib_pts)
    rib_meshes: list[MeshData] = []
    truss_meshes: list[MeshData] = []
    roof_h_outer = 27.6
    roof_h_inner = 29.8

    for i in range(n_ribs):
        bx, bz = rib_pts[i]
        nx, nz = rib_nors[i]
        # Graceful outward-bowing Allianz/Bernabeu structural exoskeleton curve
        p0 = (bx + nx * 26.2, 0.0, bz + nz * 26.2)
        p1 = (bx + nx * 30.8, 9.5, bz + nz * 30.8)
        p2 = (bx + nx * 31.4, 20.5, bz + nz * 31.4)
        p3 = (bx + nx * 27.4, roof_h_outer + 0.6, bz + nz * 27.4)
        rib_c = Curve3D.bezier([p0, p1, p2, p3], samples=16)
        rib_prof = Profile2D.rect(0.95, 1.45, fillet=0.20)
        rib_meshes.append(sweep(rib_prof, rib_c, scale_fn=lambda t: (1.0 - 0.25 * t, 1.0), samples=16, crease_angle=45.0))

        # Every 2nd rib carries a massive 3D cantilevered Warren steel roof truss cleanly tucked UNDERNEATH the roof skin!
        if i % 2 == 0:
            t_back = (bx + nx * 27.2, roof_h_outer - 2.6, bz + nz * 27.2)
            t_front = (bx + nx * (-1.2), roof_h_inner - 1.45, bz + nz * (-1.2))
            truss_meshes.append(
                cantilever_truss_beam(
                    t_back, t_front, depth_back=2.55, depth_front=1.10, width=1.40, bays=6, chord_r=0.20, web_r=0.10, segments=6
                )
            )

    scene.add(
        "exterior_ribs",
        MeshData.combine(rib_meshes),
        material=m_rib_white,
        parent="site_plaza",
        allow_overlap_with={"site_plaza", "bowl_lower_concrete", "bowl_upper_concrete", "exterior_cladding", "exterior_led_rings", "roof_canopy_outer", "roof_trusses"},
    )

    # Sculpted exterior metallic louvre bands + soft blue illuminated architectural rings wrapping the stadium!
    cladding_parts: list[MeshData] = []
    for y_band, d_band, h_band in [(5.2, 29.0, 2.2), (10.5, 30.3, 2.4), (16.2, 30.5, 2.4), (22.0, 29.5, 2.5)]:
        sec = [(d_band - 0.35, y_band), (d_band + 0.25, y_band), (d_band + 0.15, y_band + h_band), (d_band - 0.35, y_band + h_band)]
        cladding_parts.append(_revolve_profile_along_bowl(sec, crease_angle=40.0))
    scene.add(
        "exterior_cladding",
        MeshData.combine(cladding_parts),
        material=m_titanium,
        parent="exterior_ribs",
        allow_overlap_with={"exterior_ribs", "bowl_lower_concrete", "bowl_upper_concrete", "exterior_led_rings"},
    )

    led_ring_parts: list[MeshData] = []
    for y_l, d_l in [(8.2, 30.0), (13.8, 30.6), (19.6, 30.1), (25.5, 28.6)]:
        sec = [(d_l - 0.15, y_l), (d_l + 0.28, y_l), (d_l + 0.28, y_l + 0.55), (d_l - 0.15, y_l + 0.55)]
        led_ring_parts.append(_revolve_profile_along_bowl(sec, crease_angle=45.0))
    scene.add(
        "exterior_led_rings",
        MeshData.combine(led_ring_parts),
        material=m_facade_glow,
        parent="exterior_ribs",
        allow_overlap_with={"exterior_ribs", "exterior_cladding"},
    )

    # -----------------------------------------------------------------------
    # 7. Cantilevered Roof Canopy + Polycarbonate Skylight + Tension Ring + Twin Wembley Mega-Arches
    # -----------------------------------------------------------------------
    # Outer opaque titanium roof shell (from exterior rim d=28.2m inward to d=6.8m)
    roof_out_sec = [
        (28.4, roof_h_outer),
        (28.4, roof_h_outer + 1.15),
        (6.8, roof_h_inner + 0.75),
        (6.8, roof_h_inner - 0.15),
    ]
    scene.add(
        "roof_canopy_outer",
        _revolve_profile_along_bowl(roof_out_sec, wave_amp=2.2, crease_angle=42.0),
        material=m_titanium,
        parent="exterior_ribs",
        allow_overlap_with={"exterior_ribs", "roof_canopy_skylight", "roof_trusses", "roof_mega_arches"},
    )

    # Inner translucent polycarbonate skylight overhang (d=6.8m inward to d=-1.5m over front seats!)
    roof_sky_sec = [
        (7.0, roof_h_inner + 0.45),
        (-1.5, roof_h_inner + 0.15),
        (-1.5, roof_h_inner - 0.18),
        (7.0, roof_h_inner + 0.05),
    ]
    scene.add(
        "roof_canopy_skylight",
        _revolve_profile_along_bowl(roof_sky_sec, wave_amp=2.2, crease_angle=45.0),
        material=m_polycarb,
        parent="roof_canopy_outer",
        allow_overlap_with={"roof_canopy_outer", "roof_tension_ring", "roof_trusses"},
    )

    # Heavy tubular inner oculus steel tension/compression ring framing the open sky above the pitch
    ring_pts, _ = _rounded_rect_loop(-1.5, n_straight_x=24, n_straight_z=14, n_corner=10)
    ring_3d = np.column_stack(
        [
            ring_pts[:, 0],
            np.array([roof_h_inner + 2.2 * (1.0 - (x / 78.0) ** 2) * (abs(z) / 62.0) for x, z in ring_pts]),
            ring_pts[:, 1],
        ]
    )
    ring_curve = Curve3D(ring_3d, closed=True, initial_normal=(0.0, 1.0, 0.0))
    tension_ring = sweep(Profile2D.octagon(1.35, 1.10, chamfer=0.25), ring_curve, samples=len(ring_3d), crease_angle=35.0)
    scene.add(
        "roof_tension_ring",
        tension_ring,
        material=m_steel,
        parent="roof_canopy_outer",
        allow_overlap_with={"roof_canopy_skylight", "roof_trusses", "roof_mega_arches", "jumbotron_east", "jumbotron_west"},
    )

    # 28 Cantilevered 3D Warren Roof Trusses
    scene.add(
        "roof_trusses",
        MeshData.combine(truss_meshes),
        material=m_steel,
        parent="exterior_ribs",
        allow_overlap_with={"exterior_ribs", "bowl_upper_concrete", "roof_canopy_outer", "roof_canopy_skylight", "roof_tension_ring"},
    )

    # Twin Iconic Soaring Over-Stadium Tubular Steel Lattice Mega-Arches clearing outer roof rim completely!
    arch_meshes: list[MeshData] = []
    for sz in (-1.0, 1.0):
        z_base = sz * 70.5
        z_peak = sz * 42.5  # Tilts gracefully inward over the bowl!
        span_hx = 89.0
        n_seg = 24
        xs = np.linspace(-span_hx, span_hx, n_seg + 1)
        chord_top, chord_bl, chord_br = [], [], []
        for x in xs:
            u = x / span_hx
            parab = 1.0 - u * u
            y_c = 17.5 + 33.5 * parab
            z_c = z_base + (z_peak - z_base) * parab
            chord_top.append(np.array([x, y_c + 2.6, z_c]))
            chord_bl.append(np.array([x, y_c, z_c - 1.35]))
            chord_br.append(np.array([x, y_c, z_c + 1.35]))
        # Continuous watertight mega-arch tubular chords (zero coincident internal caps!)
        arch_meshes.append(tube_along_curve(Curve3D(chord_top), radius=0.42, segments=8, cap=True))
        arch_meshes.append(tube_along_curve(Curve3D(chord_bl), radius=0.36, segments=8, cap=True))
        arch_meshes.append(tube_along_curve(Curve3D(chord_br), radius=0.36, segments=8, cap=True))

        def _aweb(pa: np.ndarray, pb: np.ndarray, r_w: float) -> MeshData:
            d = pb - pa
            l = float(np.linalg.norm(d))
            u = d / max(l, 1e-6)
            return strut(pa + u * 0.02, pb - u * 0.02, r_w, 6)

        for i in range(n_seg):
            arch_meshes.append(_aweb(chord_bl[i], chord_br[i], 0.18))
            arch_meshes.append(_aweb(chord_bl[i], chord_top[i], 0.18))
            arch_meshes.append(_aweb(chord_br[i], chord_top[i], 0.18))
            arch_meshes.append(_aweb(chord_bl[i], chord_top[i + 1], 0.16))
            arch_meshes.append(_aweb(chord_br[i], chord_top[i + 1], 0.16))
            if 4 <= i <= n_seg - 4 and i % 2 == 0:
                anchor = np.array([xs[i], roof_h_inner + 1.4, sz * 40.2])
                arch_meshes.append(_aweb(chord_bl[i], anchor, 0.10))
        # Grounded sculpted concrete/steel arch abutment buttresses well outside the exterior facade!
        for sx in (-1.0, 1.0):
            arch_meshes.append(strut((sx * (span_hx + 4.5), 0.0, z_base + sz * 3.5), (sx * span_hx, 18.0, z_base), 1.65, 10))
            arch_meshes.append(box(5.8, 4.6, 5.8, bevel=0.35).translate(sx * (span_hx + 4.5), 2.3, z_base + sz * 3.5))
    scene.add(
        "roof_mega_arches",
        MeshData.combine(arch_meshes),
        material=m_rib_white,
        parent="site_plaza",
        allow_overlap_with={"site_plaza", "exterior_ribs", "roof_canopy_outer", "roof_canopy_skylight", "roof_tension_ring"},
    )

    # -----------------------------------------------------------------------
    # 8. 24 Overhead LED Floodlight Banks + 2 Giant Suspended HD Jumbotrons
    # -----------------------------------------------------------------------
    flood_tpl = _build_floodlight_bank(m_steel, m_flood_led)
    fl_pts, fl_nors = _rounded_rect_loop(-1.5, n_straight_x=6, n_straight_z=4, n_corner=2)
    flood_xforms: list[np.ndarray] = []
    for (fx, fz), (fnx, fnz) in zip(fl_pts, fl_nors):
        fy = roof_h_inner - 1.15 + 2.2 * (1.0 - (fx / 78.0) ** 2) * (abs(fz) / 62.0)
        yaw = math.degrees(math.atan2(-fnx, -fnz))
        # Aim downward ~26 deg toward the pitch!
        flood_xforms.append(mat4_translate(fx, fy, fz) @ mat4_rotate_euler(0.0, yaw, 0.0) @ mat4_rotate_euler(26.0, 0.0, 0.0))
    scene.add_instances("floodlight_banks", flood_tpl, flood_xforms)

    # Giant Suspended HD Jumbotron Scoreboards above West & East goals
    for jname, jx, jyaw in [("jumbotron_east", 60.0, -90.0), ("jumbotron_west", -60.0, 90.0)]:
        # Dark steel housing + suspension struts up to roof ring
        housing = MeshData.combine(
            [
                box(16.4, 7.6, 1.15, bevel=0.14),
                strut((-5.8, 3.6, 0.0), (-5.8, 7.8, 0.0), 0.18),
                strut((5.8, 3.6, 0.0), (5.8, 7.8, 0.0), 0.18),
            ]
        )
        scene.add(
            f"{jname}_housing",
            housing,
            material=m_concrete_dark,
            pos=(jx, 24.4, 0.0),
            rot=(0.0, jyaw, 0.0),
            parent="roof_tension_ring",
            allow_overlap_with={"roof_tension_ring", "roof_trusses", f"{jname}_screen"},
        )
        # Watertight glowing planar HD screen facing inward toward pitch (+Z local -> upright in both preview & GLB!)
        scr = decal_plate(15.2, 6.6, thickness=0.08, facing="+z").translate(0.0, 0.0, 0.58)
        scene.add(
            f"{jname}_screen",
            scr,
            material=m_jumbotron,
            pos=(jx, 24.4, 0.0),
            rot=(0.0, jyaw, 0.0),
            parent=f"{jname}_housing",
            allow_overlap_with={f"{jname}_housing"},
        )

    return scene


if __name__ == "__main__":
    sc = build()
    print(sc.audit().to_compact_text())
