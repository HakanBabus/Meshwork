"""Championship Table Tennis Hall (ITTF / WTT Grand Arena) built with Meshwork.

Architectural & 4-Layer Mastercraft Specification (Y-up, meters, floor at Y=0):
  Layer 1 — Macro Silhouette & Exact Real-World Proportions:
    - 30.0m (X) x 22.0m (Z) clear interior hall, 8.0m eave / 9.8m ridge pitched architectural roof
    - 4 Regulation ITTF Table Tennis Courts (1 Center Show Court 12.2x6.2m + 2 South Competition
      Courts 12.0x5.9m + 1 West Multi-Ball Coaching Bay 6.4x6.2m) + East Reception & Trophy Foyer
    - 4 Regulation ITTF Tables (2.74m x 1.525m x 0.76m, 0.1525m net height, 1.83m net width)
    - 5-Tier North Spectator Bleacher Gallery (24m wide, 3 stair aisles, commentary press desk)

  Layer 2 — Secondary Structural Engineering:
    - Steel H-column perimeter pilasters & 6 custom watertight spanned North-South Warren roof trusses
    - Longitudinal purlins, pitched insulated roof deck with central raised glazed skylight lantern
    - Architectural exterior facade cladding: anthracite plinth band, steel vertical fins, cantilevered
      steel & glass East entrance canopy with tie-rods & glowing fascia sign, lobby glass sidelights
    - CSG-cut clerestory daylight windows with aluminum mullions, recessed East double glass doors
    - Suspended steel lighting truss bridges with 16 anti-glare LED court luminaires, 6 warm bleacher
      pendants & 2 suspended galvanized spiral HVAC ventilation ducts
    - Hardware-instanced warm oak vertical acoustic wall slats above matte dark anti-glare dado
    - Brushed steel & tempered glass spectator guardrails and yellow anti-slip stair nosings

  Layer 3 — Tertiary Hero Micro-Details & Storytelling Props:
    - Sculpted pro tables with twin beveled tops, folding trolley chassis, 4 locking casters,
      leveling feet, cast C-clamps with brass thumbscrews, cotton top tape & 3D mesh net_panel
    - Sculpted 5-ply table tennis paddles (flared lofted handles, red/black rubber) & 40mm 3-star balls
    - Glowing LED Show Court perimeter boards & branded ITTF folding A-frame surround barriers
    - Umpire stations (desk, 5-star swivel chair, spiral flip scoreboard, twin branded towel boxes)
    - High-tech white/crimson Court 4 serving robot with orange-ball hopper, U-shaped ball-catch net
      with blue collector chute, rolling ball trolleys & coach tactical whiteboard
    - East Reception counter with desk lamp & sign, potted indoor ficus tree, illuminated glass trophy
      cabinet with 5 gold/silver cups & plaques, upright 8-bat red/black wall rack, knockout bracket
      board, water cooler, twin broadcast cameras on tripods, arena clock, climate display, 5 North
      championship pennants & illuminated green EXIT signs

  Layer 4 — Rich Procedural PBR, Custom TextureCanvas Graphics & Atmospheric Lighting:
    - 16+ crisp custom TextureCanvas graphics mounted on watertight upright decal_plate solids
    - Seamless procedural wood, metal, stone, and matte Taraflex crimson/burgundy sports flooring
    - 100% watertight topology (open=0, non_manifold=0, inverted=0, zero_area=0 in both audit & GLB)
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from meshwork import *


# =============================================================================
# 1. ARCHITECTURAL & REGULATION CONSTANTS (meters, Y-up, floor Y=0)
# =============================================================================
HALL_W = 30.0          # Interior X: -15.0 .. +15.0
HALL_D = 22.0          # Interior Z: -11.0 .. +11.0
HALF_W = HALL_W * 0.5  # 15.0
HALF_D = HALL_D * 0.5  # 11.0
WALL_T = 0.36
EAVE_H = 8.0
RIDGE_H = 9.8

# ITTF Official Table Dimensions
TT_LEN = 2.74
TT_WID = 1.525
TT_H = 0.76
TT_TOP_T = 0.025
NET_W = 1.83
NET_H = 0.1525

COURT_MAT_H = 0.008    # 8mm Taraflex sports flooring mat height above Y=0 oak floor


# =============================================================================
# 2. CUSTOM TEXTURECANVAS GRAPHIC GENERATORS (All upright, normalized 0..1 UV)
# =============================================================================
def make_table_surface_mat() -> Material:
    c = TextureCanvas(width=2048, height=1024, bg=(0.075, 0.165, 0.355))
    c.add_micro_grain(strength=0.022, freq=48.0, seed=101)
    bu = 0.020 / TT_LEN
    bv = 0.020 / TT_WID
    c.rect(0.0, 0.0, 1.0, bv, fill=(0.95, 0.96, 0.97))
    c.rect(0.0, 1.0 - bv, 1.0, 1.0, fill=(0.95, 0.96, 0.97))
    c.rect(0.0, 0.0, bu, 1.0, fill=(0.95, 0.96, 0.97))
    c.rect(1.0 - bu, 0.0, 1.0, 1.0, fill=(0.95, 0.96, 0.97))
    cv = max(0.003 / TT_WID, 0.003)
    c.rect(bu, 0.5 - cv * 0.5, 1.0 - bu, 0.5 + cv * 0.5, fill=(0.94, 0.95, 0.97))
    c.rect(0.4985, 0.0, 0.5015, 1.0, fill=(0.03, 0.06, 0.14))
    return c.to_material(name="tt_table_surface", roughness=0.56, metallic=0.02)


def make_table_apron_mat() -> Material:
    c = TextureCanvas(width=1024, height=128, bg=(0.08, 0.10, 0.14))
    c.rect(0.0, 0.0, 1.0, 0.14, fill=(0.82, 0.14, 0.18))
    c.rect(0.0, 0.86, 1.0, 1.0, fill=(0.82, 0.14, 0.18))
    c.text(0.18, 0.50, "GRAND PRO 25", color=(0.95, 0.96, 0.98), size_px=40, anchor="mm")
    c.text(0.50, 0.50, "ITTF APPROVED", color=(0.92, 0.78, 0.34), size_px=34, anchor="mm")
    c.text(0.82, 0.50, "GRAND PRO 25", color=(0.95, 0.96, 0.98), size_px=40, anchor="mm")
    return c.to_material(name="tt_table_apron", roughness=0.35, metallic=0.25)


def make_show_court_mat() -> Material:
    c = TextureCanvas(width=2048, height=1024, bg=(0.56, 0.13, 0.16))
    c.add_micro_grain(strength=0.035, freq=56.0, seed=19)
    c.rect(0.0, 0.0, 1.0, 0.07, fill=(0.40, 0.09, 0.12))
    c.rect(0.0, 0.93, 1.0, 1.0, fill=(0.40, 0.09, 0.12))
    c.rect(0.0, 0.0, 0.04, 1.0, fill=(0.40, 0.09, 0.12))
    c.rect(0.96, 0.0, 1.0, 1.0, fill=(0.40, 0.09, 0.12))
    c.rect(0.04, 0.07, 0.96, 0.93, outline=(0.94, 0.94, 0.95), line_px=8)
    # Placed cleanly left & right of center so NO umpire desk ever covers floor typography!
    c.text(0.50, 0.035, "GRAND SMASH ARENA  •  SHOW COURT 1", color=(0.96, 0.93, 0.88), size_px=28, anchor="mm")
    c.text(0.22, 0.965, "SHOW COURT 1", color=(0.96, 0.93, 0.88), size_px=26, anchor="mm")
    c.text(0.78, 0.965, "ITTF PRO SERIES", color=(0.96, 0.93, 0.88), size_px=26, anchor="mm")
    return c.to_material(name="show_court_floor", roughness=0.62, metallic=0.0)


def make_club_court_mat(label_l: str, label_r: str, name_key: str) -> Material:
    c = TextureCanvas(width=1024, height=512, bg=(0.52, 0.16, 0.18))
    c.add_micro_grain(strength=0.035, freq=48.0, seed=23)
    c.rect(0.03, 0.05, 0.97, 0.95, outline=(0.92, 0.92, 0.94), line_px=5)
    c.text(0.22, 0.972, label_l, color=(0.95, 0.93, 0.90), size_px=17, anchor="mm")
    c.text(0.78, 0.972, label_r, color=(0.95, 0.93, 0.90), size_px=17, anchor="mm")
    return c.to_material(name=f"court_floor_{name_key}", roughness=0.64, metallic=0.0)


def make_led_barrier_mat(text_main: str = "GRAND SMASH  •  ITTF PRO SERIES  •  2026") -> Material:
    c = TextureCanvas(width=1024, height=256, bg=(0.04, 0.07, 0.16))
    c.rect(0.0, 0.0, 1.0, 0.12, fill=(0.88, 0.14, 0.22))
    c.rect(0.0, 0.88, 1.0, 1.0, fill=(0.94, 0.76, 0.24))
    c.rect(0.02, 0.22, 0.045, 0.78, fill=(0.14, 0.56, 0.95))
    c.rect(0.955, 0.22, 0.98, 0.78, fill=(0.14, 0.56, 0.95))
    c.text(0.50, 0.50, text_main, color=(0.98, 0.98, 1.0), size_px=34, anchor="mm")
    return c.to_material(
        name="led_barrier_display",
        roughness=0.25,
        metallic=0.1,
        emissive=(0.46, 0.46, 0.50),
    )


def make_surround_banner_mat() -> Material:
    c = TextureCanvas(width=1024, height=256, bg=(0.08, 0.14, 0.28))
    c.add_micro_grain(strength=0.03, freq=36.0, seed=41)
    c.rect(0.0, 0.0, 1.0, 0.10, fill=(0.85, 0.16, 0.20))
    c.rect(0.0, 0.90, 1.0, 1.0, fill=(0.92, 0.93, 0.96))
    c.rect(0.03, 0.16, 0.97, 0.84, outline=(0.24, 0.36, 0.56), line_px=3)
    c.text(0.50, 0.44, "TABLE TENNIS HALL", color=(0.97, 0.98, 1.0), size_px=52, anchor="mm")
    c.text(0.50, 0.72, "CHAMPIONSHIP ARENA  •  PRO TOUR", color=(0.94, 0.78, 0.32), size_px=25, anchor="mm")
    return c.to_material(name="surround_banner", roughness=0.72, metallic=0.0)


def make_towel_box_badge_mat() -> Material:
    c = TextureCanvas(width=256, height=256, bg=(0.09, 0.15, 0.28))
    c.rect(0.08, 0.16, 0.92, 0.84, outline=(0.86, 0.18, 0.22), line_px=6)
    c.text(0.50, 0.42, "ITTF", color=(0.98, 0.98, 1.0), size_px=62, anchor="mm")
    c.text(0.50, 0.68, "TOWEL BOX", color=(0.92, 0.78, 0.34), size_px=26, anchor="mm")
    return c.to_material(name="towel_box_badge", roughness=0.65, metallic=0.0)


def make_main_scoreboard_mat() -> Material:
    c = TextureCanvas(width=2048, height=896, bg=(0.035, 0.055, 0.11))
    c.rect(0.015, 0.025, 0.985, 0.975, outline=(0.24, 0.48, 0.88), line_px=6)
    c.rect(0.02, 0.03, 0.98, 0.18, fill=(0.78, 0.12, 0.18))
    c.text(0.50, 0.105, "GRAND TABLE TENNIS HALL  •  SHOW COURT 1 FINAL", color=(1.0, 1.0, 1.0), size_px=52, anchor="mm")
    c.rect(0.04, 0.23, 0.44, 0.72, fill=(0.06, 0.10, 0.20), outline=(0.25, 0.42, 0.72), line_px=4)
    c.rect(0.56, 0.23, 0.96, 0.72, fill=(0.06, 0.10, 0.20), outline=(0.25, 0.42, 0.72), line_px=4)
    c.rect(0.455, 0.23, 0.545, 0.72, fill=(0.09, 0.13, 0.24), outline=(0.95, 0.76, 0.22), line_px=4)
    c.text(0.50, 0.31, "GAME 5", color=(0.98, 0.80, 0.26), size_px=34, anchor="mm")
    c.text(0.50, 0.50, "3 - 2", color=(1.0, 1.0, 1.0), size_px=54, anchor="mm")
    c.text(0.50, 0.65, "LIVE", color=(0.24, 0.94, 0.46), size_px=32, anchor="mm")
    c.rect(0.06, 0.26, 0.13, 0.34, fill=(0.86, 0.14, 0.16))
    c.text(0.095, 0.30, "CHN", color=(1.0, 0.92, 0.30), size_px=28, anchor="mm")
    c.text(0.28, 0.30, "MA LONG", color=(0.98, 0.98, 1.0), size_px=48, anchor="mm")
    c.text(0.24, 0.54, "10", color=(0.98, 0.84, 0.22), size_px=155, anchor="mm")
    c.ellipse(0.36, 0.51, 0.395, 0.585, fill=(0.98, 0.84, 0.22))
    c.rect(0.87, 0.26, 0.94, 0.34, fill=(0.10, 0.34, 0.72))
    c.text(0.905, 0.30, "SWE", color=(1.0, 0.88, 0.22), size_px=28, anchor="mm")
    c.text(0.72, 0.30, "T. MOREGARD", color=(0.98, 0.98, 1.0), size_px=46, anchor="mm")
    c.text(0.76, 0.54, "09", color=(0.95, 0.97, 1.0), size_px=155, anchor="mm")
    c.rect(0.04, 0.77, 0.96, 0.93, fill=(0.05, 0.08, 0.16), outline=(0.20, 0.32, 0.54), line_px=3)
    c.text(
        0.50,
        0.85,
        "SETS:    G1  11-8    |    G2  9-11    |    G3  11-7    |    G4  8-11    |    G5  10-9",
        color=(0.86, 0.92, 1.0),
        size_px=38,
        anchor="mm",
    )
    return c.to_material(
        name="main_hd_scoreboard",
        roughness=0.22,
        metallic=0.1,
        emissive=(0.45, 0.47, 0.52),
    )


def make_flip_score_mat(pts_l: str, pts_r: str, sets_l: str, sets_r: str, name: str) -> Material:
    c = TextureCanvas(width=512, height=256, bg=(0.07, 0.08, 0.10))
    c.rect(0.04, 0.12, 0.34, 0.90, fill=(0.96, 0.97, 0.98), outline=(0.2, 0.2, 0.22), line_px=3)
    c.text(0.19, 0.53, pts_l, color=(0.08, 0.10, 0.15), size_px=108, anchor="mm")
    c.rect(0.37, 0.22, 0.48, 0.82, fill=(0.84, 0.15, 0.18))
    c.text(0.425, 0.53, sets_l, color=(1.0, 1.0, 1.0), size_px=62, anchor="mm")
    c.rect(0.52, 0.22, 0.63, 0.82, fill=(0.12, 0.32, 0.72))
    c.text(0.575, 0.53, sets_r, color=(1.0, 1.0, 1.0), size_px=62, anchor="mm")
    c.rect(0.66, 0.12, 0.96, 0.90, fill=(0.96, 0.97, 0.98), outline=(0.2, 0.2, 0.22), line_px=3)
    c.text(0.81, 0.53, pts_r, color=(0.08, 0.10, 0.15), size_px=108, anchor="mm")
    return c.to_material(name=name, roughness=0.42, metallic=0.0)


def make_wall_clock_mat() -> Material:
    # Dark anthracite outer field matching square architectural bezel housing + crisp white circular dial!
    c = TextureCanvas(width=512, height=512, bg=(0.13, 0.15, 0.19))
    c.rect(0.02, 0.02, 0.98, 0.98, outline=(0.35, 0.40, 0.48), line_px=6)
    c.ellipse(0.07, 0.07, 0.93, 0.93, fill=(0.96, 0.96, 0.94), outline=(0.82, 0.15, 0.18), width_px=10)
    for i in range(12):
        ang = math.radians(i * 30.0 - 90.0)
        r0 = 0.33 if i % 3 == 0 else 0.36
        r1 = 0.40
        c.line(
            0.5 + r0 * math.cos(ang),
            0.5 + r0 * math.sin(ang),
            0.5 + r1 * math.cos(ang),
            0.5 + r1 * math.sin(ang),
            color=(0.10, 0.12, 0.16),
            width_px=8 if i % 3 == 0 else 4,
        )
    c.text(0.50, 0.25, "12", color=(0.10, 0.12, 0.16), size_px=34, anchor="mm")
    c.text(0.75, 0.50, "3", color=(0.10, 0.12, 0.16), size_px=34, anchor="mm")
    c.text(0.50, 0.75, "6", color=(0.10, 0.12, 0.16), size_px=34, anchor="mm")
    c.text(0.25, 0.50, "9", color=(0.10, 0.12, 0.16), size_px=34, anchor="mm")
    c.text(0.50, 0.37, "ARENA TIME", color=(0.40, 0.44, 0.50), size_px=16, anchor="mm")
    c.line(0.50, 0.50, 0.34, 0.39, color=(0.08, 0.10, 0.14), width_px=10)
    c.line(0.50, 0.50, 0.70, 0.35, color=(0.08, 0.10, 0.14), width_px=6)
    c.line(0.50, 0.50, 0.54, 0.78, color=(0.85, 0.14, 0.16), width_px=3)
    c.ellipse(0.47, 0.47, 0.53, 0.53, fill=(0.85, 0.14, 0.16))
    return c.to_material(name="hall_wall_clock", roughness=0.28, metallic=0.05)


def make_climate_board_mat() -> Material:
    c = TextureCanvas(width=512, height=512, bg=(0.05, 0.08, 0.14))
    c.rect(0.03, 0.03, 0.97, 0.97, outline=(0.24, 0.52, 0.88), line_px=6)
    c.rect(0.04, 0.05, 0.96, 0.22, fill=(0.10, 0.22, 0.44))
    c.text(0.50, 0.135, "ARENA STATUS", color=(1.0, 1.0, 1.0), size_px=34, anchor="mm")
    c.text(0.50, 0.38, "21.0 C", color=(0.98, 0.82, 0.26), size_px=76, anchor="mm")
    c.text(0.50, 0.56, "HUMIDITY  45%", color=(0.66, 0.88, 1.0), size_px=32, anchor="mm")
    c.rect(0.12, 0.68, 0.88, 0.88, fill=(0.08, 0.36, 0.18), outline=(0.26, 0.92, 0.46), line_px=3)
    c.text(0.50, 0.78, "4 COURTS LIVE", color=(0.96, 1.0, 0.96), size_px=34, anchor="mm")
    return c.to_material(name="arena_climate_display", roughness=0.25, metallic=0.08, emissive=(0.35, 0.40, 0.46))


def make_pennant_mat(year: str, title: str, accent: tuple[float, float, float], name: str) -> Material:
    c = TextureCanvas(width=384, height=640, bg=(0.08, 0.13, 0.26))
    c.rect(0.05, 0.03, 0.95, 0.97, outline=(0.90, 0.74, 0.28), line_px=8)
    c.rect(0.08, 0.06, 0.92, 0.22, fill=accent)
    c.text(0.50, 0.14, year, color=(1.0, 1.0, 1.0), size_px=54, anchor="mm")
    c.ellipse(0.32, 0.32, 0.68, 0.54, fill=accent, outline=(0.95, 0.95, 0.97), width_px=5)
    c.rect(0.46, 0.53, 0.54, 0.65, fill=(0.76, 0.58, 0.34))
    c.text(0.50, 0.76, title, color=(0.98, 0.98, 1.0), size_px=40, anchor="mm")
    c.text(0.50, 0.88, "CHAMPIONS", color=(0.94, 0.78, 0.30), size_px=30, anchor="mm")
    return c.to_material(name=name, roughness=0.68, metallic=0.02)


def make_bracket_board_mat() -> Material:
    c = TextureCanvas(width=1024, height=640, bg=(0.94, 0.95, 0.97))
    c.rect(0.0, 0.0, 1.0, 0.16, fill=(0.08, 0.15, 0.30))
    c.text(0.50, 0.08, "CHAMPIONSHIP KNOCKOUT BRACKET  •  2026", color=(1.0, 1.0, 1.0), size_px=34, anchor="mm")
    c.text(0.18, 0.22, "QUARTERFINALS", color=(0.16, 0.24, 0.40), size_px=22, anchor="mm")
    c.text(0.50, 0.22, "SEMIFINALS", color=(0.16, 0.24, 0.40), size_px=22, anchor="mm")
    c.text(0.82, 0.22, "GRAND FINAL", color=(0.76, 0.14, 0.18), size_px=24, anchor="mm")
    qf_names = ["MA LONG (CHN)", "BOLL (GER)", "FAN Z. (CHN)", "HARIMOTO (JPN)",
                "MOREGARD (SWE)", "CALDERANO (BRA)", "LEBRUN (FRA)", "LIN Y. (TPE)"]
    ys = [0.30, 0.38, 0.48, 0.56, 0.66, 0.74, 0.84, 0.92]
    for y, nm in zip(ys, qf_names):
        c.rect(0.04, y - 0.03, 0.30, y + 0.03, fill=(0.88, 0.90, 0.94), outline=(0.3, 0.36, 0.48), line_px=2)
        c.text(0.17, y, nm, color=(0.10, 0.14, 0.22), size_px=18, anchor="mm")
    sf_ys = [0.34, 0.52, 0.70, 0.88]
    sf_names = ["MA LONG (4-1)", "FAN Z. (4-2)", "MOREGARD (4-3)", "LEBRUN (4-2)"]
    for y, nm in zip(sf_ys, sf_names):
        c.line(0.30, y, 0.38, y, color=(0.24, 0.30, 0.42), width_px=3)
        c.rect(0.38, y - 0.035, 0.64, y + 0.035, fill=(0.10, 0.20, 0.38), outline=(0.82, 0.18, 0.22), line_px=2)
        c.text(0.51, y, nm, color=(1.0, 1.0, 1.0), size_px=20, anchor="mm")
    c.line(0.64, 0.43, 0.70, 0.43, color=(0.76, 0.14, 0.18), width_px=4)
    c.line(0.64, 0.79, 0.70, 0.79, color=(0.76, 0.14, 0.18), width_px=4)
    c.line(0.70, 0.43, 0.70, 0.79, color=(0.76, 0.14, 0.18), width_px=4)
    c.rect(0.72, 0.52, 0.96, 0.70, fill=(0.78, 0.14, 0.18), outline=(0.95, 0.78, 0.24), line_px=4)
    c.text(0.84, 0.57, "MA LONG vs", color=(1.0, 1.0, 1.0), size_px=22, anchor="mm")
    c.text(0.84, 0.65, "T. MOREGARD", color=(1.0, 0.88, 0.34), size_px=22, anchor="mm")
    return c.to_material(name="tournament_bracket_board", roughness=0.35, metallic=0.05)


def make_coach_whiteboard_mat() -> Material:
    c = TextureCanvas(width=1024, height=640, bg=(0.96, 0.97, 0.98))
    c.text(0.50, 0.08, "COACH TACTICAL BOARD  —  3RD BALL FOREHAND LOOP", color=(0.10, 0.16, 0.28), size_px=28, anchor="mm")
    c.rect(0.18, 0.20, 0.82, 0.80, fill=(0.10, 0.24, 0.48), outline=(0.95, 0.96, 0.98), line_px=6)
    c.line(0.18, 0.50, 0.82, 0.50, color=(0.95, 0.96, 0.98), width_px=3)
    c.line(0.50, 0.16, 0.50, 0.84, color=(0.10, 0.10, 0.12), width_px=7)
    c.line(0.22, 0.70, 0.62, 0.34, color=(0.92, 0.22, 0.20), width_px=6)
    c.ellipse(0.60, 0.31, 0.64, 0.37, fill=(0.95, 0.82, 0.20))
    c.line(0.62, 0.34, 0.32, 0.68, color=(0.18, 0.72, 0.32), width_px=5)
    c.line(0.32, 0.68, 0.78, 0.26, color=(0.98, 0.52, 0.12), width_px=7)
    c.text(0.24, 0.88, "1. SHORT PENDULUM SERVE", color=(0.82, 0.16, 0.16), size_px=22, anchor="mm")
    c.text(0.74, 0.88, "2. PIVOT TOPSPIN CROSS-COURT", color=(0.14, 0.48, 0.22), size_px=22, anchor="mm")
    return c.to_material(name="coach_whiteboard_face", roughness=0.20, metallic=0.02)


def make_exit_sign_mat() -> Material:
    c = TextureCanvas(width=512, height=256, bg=(0.04, 0.54, 0.24))
    c.rect(0.04, 0.08, 0.96, 0.92, outline=(0.95, 1.0, 0.96), line_px=6)
    c.text(0.50, 0.50, "EXIT  >", color=(0.98, 1.0, 0.98), size_px=92, anchor="mm")
    return c.to_material(name="exit_sign_glow", roughness=0.25, metallic=0.0, emissive=(0.10, 0.75, 0.32))


def make_west_mural_mat() -> Material:
    c = TextureCanvas(width=2048, height=768, bg=(0.07, 0.11, 0.20))
    c.rect(0.02, 0.05, 0.98, 0.95, outline=(0.86, 0.70, 0.28), line_px=8)
    c.rect(0.035, 0.08, 0.965, 0.92, outline=(0.80, 0.15, 0.20), line_px=4)
    for cx in (0.14, 0.86):
        c.ellipse(cx - 0.055, 0.26, cx + 0.055, 0.56, fill=(0.84, 0.16, 0.20), outline=(0.96, 0.96, 0.98), width_px=5)
        c.rect(cx - 0.012, 0.55, cx + 0.012, 0.76, fill=(0.76, 0.58, 0.34))
        c.ellipse(cx + 0.04, 0.20, cx + 0.068, 0.28, fill=(0.98, 0.98, 0.99))
    c.text(0.50, 0.36, "GRAND TABLE TENNIS HALL", color=(0.98, 0.98, 1.0), size_px=92, anchor="mm")
    c.text(0.50, 0.60, "INTERNATIONAL CHAMPIONSHIP & TRAINING CENTER", color=(0.94, 0.78, 0.34), size_px=40, anchor="mm")
    c.text(0.50, 0.78, "PRECISION  •  SPEED  •  SPIN  •  EXCELLENCE", color=(0.72, 0.78, 0.88), size_px=30, anchor="mm")
    return c.to_material(name="west_hall_mural", roughness=0.52, metallic=0.05)


def make_exterior_canopy_sign_mat() -> Material:
    c = TextureCanvas(width=1536, height=256, bg=(0.08, 0.11, 0.18))
    c.rect(0.0, 0.0, 1.0, 0.12, fill=(0.84, 0.15, 0.20))
    c.rect(0.0, 0.88, 1.0, 1.0, fill=(0.92, 0.76, 0.28))
    c.text(0.50, 0.50, "GRAND TABLE TENNIS HALL  •  ARENA", color=(0.98, 0.98, 1.0), size_px=64, anchor="mm")
    return c.to_material(name="exterior_canopy_sign", roughness=0.28, metallic=0.15, emissive=(0.30, 0.32, 0.36))


def make_reception_plaque_mat() -> Material:
    c = TextureCanvas(width=1024, height=256, bg=(0.09, 0.12, 0.18))
    c.rect(0.02, 0.08, 0.98, 0.92, outline=(0.90, 0.74, 0.30), line_px=5)
    c.text(0.50, 0.44, "RECEPTION  •  CHECK-IN", color=(0.98, 0.98, 1.0), size_px=56, anchor="mm")
    c.text(0.50, 0.76, "COURTS 1-4  |  PRO SHOP  |  COACHING", color=(0.90, 0.76, 0.34), size_px=28, anchor="mm")
    return c.to_material(name="reception_front_plaque", roughness=0.32, metallic=0.12, emissive=(0.14, 0.14, 0.16))


def make_commentary_screen_mat() -> Material:
    c = TextureCanvas(width=512, height=320, bg=(0.05, 0.08, 0.14))
    c.rect(0.03, 0.04, 0.97, 0.22, fill=(0.76, 0.14, 0.18))
    c.text(0.50, 0.13, "BROADCAST FEED  •  COURT 1", color=(1.0, 1.0, 1.0), size_px=24, anchor="mm")
    c.rect(0.05, 0.28, 0.56, 0.88, fill=(0.12, 0.22, 0.38), outline=(0.4, 0.6, 0.9), line_px=3)
    c.text(0.33, 0.58, "BALL SPIN: 132 RPS", color=(0.98, 0.84, 0.26), size_px=22, anchor="mm")
    c.rect(0.64, 0.28, 0.95, 0.88, fill=(0.08, 0.12, 0.20), outline=(0.3, 0.45, 0.65), line_px=2)
    c.text(0.80, 0.46, "10 - 09", color=(1.0, 1.0, 1.0), size_px=30, anchor="mm")
    c.text(0.80, 0.70, "RALLY: 14", color=(0.34, 0.94, 0.52), size_px=20, anchor="mm")
    return c.to_material(name="commentary_monitor", roughness=0.22, metallic=0.1, emissive=(0.38, 0.42, 0.48))


# =============================================================================
# 3. 100% WATERTIGHT STRUCTURAL & HERO ASSET BUILDERS (0 non-manifold edges!)
# =============================================================================
def build_watertight_roof_truss() -> MeshData:
    """Custom engineered 21.5m North-South Warren steel roof truss with 0 non-manifold edges.

    Continuous chords + inset web struts ensure zero shared coplanar endcap vertices.
    """
    parts: list[MeshData] = []
    half_span = 10.75
    y_bot = 7.35
    y_eave = 8.05
    y_ridge = 9.65

    # Continuous bottom chord beam (Z = -10.75 .. +10.75)
    parts.append(box(0.12, 0.12, half_span * 2.0, bevel=0.008).translate(0.0, y_bot, 0.0))
    # Ridge steel gusset box at Z = 0
    parts.append(box(0.15, 0.28, 0.32, bevel=0.008).translate(0.0, y_ridge - 0.04, 0.0))
    # Two continuous pitched top-chord rafters ending cleanly inside the ridge gusset (zero shared vertices!)
    parts.append(strut((0.0, y_eave, -half_span), (0.0, y_ridge - 0.02, -0.10), radius=0.068, segments=10))
    parts.append(strut((0.0, y_eave, +half_span), (0.0, y_ridge - 0.02, +0.10), radius=0.068, segments=10))

    # 10 bays of vertical & alternating Warren diagonal web members (inset along member so zero endcaps touch!)
    n_bays = 10
    z_pts = np.linspace(-half_span, +half_span, n_bays + 1)

    def top_y(z: float) -> float:
        return y_eave + (1.0 - abs(z) / half_span) * (y_ridge - y_eave)

    def inset_strut(p0: tuple[float, float, float], p1: tuple[float, float, float], r: float, inset: float) -> MeshData:
        a = np.array(p0, dtype=float)
        b = np.array(p1, dtype=float)
        v = b - a
        u = v / np.linalg.norm(v)
        return strut(tuple(a + u * inset), tuple(b - u * inset), radius=r, segments=8)

    for i, z in enumerate(z_pts):
        zf = float(z)
        yt = top_y(zf)
        # Vertical web post (slightly narrower radius than chord, cleanly inset!)
        parts.append(inset_strut((0.0, y_bot, zf), (0.0, yt, zf), r=0.044, inset=0.03))

    for i in range(n_bays):
        z0, z1 = float(z_pts[i]), float(z_pts[i + 1])
        # Slight X offset (+0.004 / -0.004) guarantees diagonal caps NEVER touch vertical caps
        if i % 2 == 0:
            parts.append(inset_strut((0.004, y_bot, z0), (0.004, top_y(z1), z1), r=0.038, inset=0.14))
        else:
            parts.append(inset_strut((-0.004, y_bot, z1), (-0.004, top_y(z0), z0), r=0.038, inset=0.14))

    return MeshData.combine(parts)


def build_pro_table_pieces(
    mat_surface: Material,
    mat_apron: Material,
    mat_top_edge: Material,
    mat_steel: Material,
    mat_chrome: Material,
    mat_brass: Material,
    mat_red: Material,
    mat_rubber_dark: Material,
    mat_net_mesh: Material,
    mat_white: Material,
) -> list[tuple[str, MeshData, Material]]:
    """Builds an ultra-detailed ITTF regulation 2.74 x 1.525 x 0.76m tournament table."""
    pieces: list[tuple[str, MeshData, Material]] = []

    half_len = TT_LEN * 0.5 - 0.002
    slab_h = TT_TOP_T - 0.002
    slab_y = TT_H - 0.002 - slab_h * 0.5
    top_slabs = [
        box(half_len, slab_h, TT_WID, bevel=0.0025).translate(-(half_len * 0.5 + 0.002), slab_y, 0.0),
        box(half_len, slab_h, TT_WID, bevel=0.0025).translate(+(half_len * 0.5 + 0.002), slab_y, 0.0),
    ]
    pieces.append(("tabletop_base", MeshData.combine(top_slabs), mat_top_edge))

    surf_plate = decal_plate(TT_LEN - 0.004, TT_WID - 0.004, thickness=0.002, facing="+y").translate(0.0, TT_H - 0.001, 0.0)
    pieces.append(("tabletop_surface", surf_plate, mat_surface))

    apron_h = 0.056
    apron_y = 0.735 - apron_h * 0.5
    apron_w = TT_LEN - 0.06
    apron_d = TT_WID - 0.06
    apron_bars = [
        box(apron_w, apron_h, 0.028, bevel=0.002).translate(0.0, apron_y, +(apron_d * 0.5 - 0.014)),
        box(apron_w, apron_h, 0.028, bevel=0.002).translate(0.0, apron_y, -(apron_d * 0.5 - 0.014)),
        box(0.028, apron_h, apron_d - 0.068, bevel=0.002).translate(-(apron_w * 0.5 - 0.014), apron_y, 0.0),
        box(0.028, apron_h, apron_d - 0.068, bevel=0.002).translate(+(apron_w * 0.5 - 0.014), apron_y, 0.0),
    ]
    pieces.append(("apron_frame", MeshData.combine(apron_bars), mat_steel))

    apron_decals = [
        decal_plate(apron_w - 0.10, apron_h - 0.008, thickness=0.002, facing="+z").translate(0.0, apron_y, apron_d * 0.5 + 0.0015),
        decal_plate(apron_w - 0.10, apron_h - 0.008, thickness=0.002, facing="-z").translate(0.0, apron_y, -(apron_d * 0.5 + 0.0015)),
    ]
    pieces.append(("apron_decals", MeshData.combine(apron_decals), mat_apron))

    steel_parts: list[MeshData] = []
    chrome_parts: list[MeshData] = []
    rubber_parts: list[MeshData] = []
    red_parts: list[MeshData] = []

    leg_x = 1.04
    leg_z = 0.58
    for sx in (-1.0, 1.0):
        steel_parts.append(box(0.048, 0.048, leg_z * 2.0 - 0.072, bevel=0.004).translate(sx * leg_x, 0.22, 0.0))
        steel_parts.append(strut((sx * (leg_x - 0.02), 0.24, +leg_z), (sx * 0.24, 0.64, +0.48), radius=0.016, segments=8))
        steel_parts.append(strut((sx * (leg_x - 0.02), 0.24, -leg_z), (sx * 0.24, 0.64, -0.48), radius=0.016, segments=8))
        red_parts.append(strut((sx * (leg_x - 0.02), 0.48, +leg_z * 0.92), (sx * 0.42, 0.68, +leg_z * 0.92), radius=0.010, segments=8))
        red_parts.append(strut((sx * (leg_x - 0.02), 0.48, -leg_z * 0.92), (sx * 0.42, 0.68, -leg_z * 0.92), radius=0.010, segments=8))
        for sz in (-1.0, 1.0):
            lx, lz = sx * leg_x, sz * leg_z
            rubber_parts.append(cylinder(0.036, 0.022, radius_top=0.030, segments=16, bevel=0.002).translate(lx, 0.011, lz))
            chrome_parts.append(cylinder(0.011, 0.034, segments=12).translate(lx, 0.039, lz))
            chrome_parts.append(prism(6, 0.018, 0.012).translate(lx, 0.034, lz))
            steel_parts.append(box(0.064, 0.622, 0.064, bevel=0.006).translate(lx, 0.367, lz))

    trolley_x = 0.20
    trolley_z = 0.48
    steel_parts.append(box(trolley_x * 2.0 + 0.08, 0.045, 0.055, bevel=0.004).translate(0.0, 0.145, +trolley_z))
    steel_parts.append(box(trolley_x * 2.0 + 0.08, 0.045, 0.055, bevel=0.004).translate(0.0, 0.145, -trolley_z))
    steel_parts.append(box(0.046, 0.041, trolley_z * 2.0 - 0.068, bevel=0.004).translate(0.0, 0.145, 0.0))
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            cx, cz = sx * trolley_x, sz * trolley_z
            steel_parts.append(box(0.048, 0.510, 0.048, bevel=0.005).translate(cx, 0.425, cz))
            wheel = cylinder(0.048, 0.028, segments=20, bevel=0.004).rotate(90.0, 0.0, 0.0).translate(cx, 0.048, cz)
            rubber_parts.append(wheel)
            chrome_parts.append(cylinder(0.020, 0.034, segments=14).rotate(90.0, 0.0, 0.0).translate(cx, 0.048, cz))
            chrome_parts.append(box(0.032, 0.058, 0.042, bevel=0.003).translate(cx, 0.097, cz))
            red_parts.append(box(0.034, 0.012, 0.018, bevel=0.002).translate(cx + sx * 0.044, 0.084, cz))

    red_parts.append(box(0.024, 0.024, 0.24, bevel=0.004).translate(0.0, 0.62, +0.62))
    red_parts.append(box(0.024, 0.024, 0.24, bevel=0.004).translate(0.0, 0.62, -0.62))

    brass_parts: list[MeshData] = []
    post_z = NET_W * 0.5
    table_edge_z = TT_WID * 0.5
    for sz in (-1.0, 1.0):
        steel_parts.append(box(0.044, 0.011, 0.064, bevel=0.002).translate(0.0, 0.767, sz * (table_edge_z - 0.016)))
        steel_parts.append(box(0.040, 0.088, 0.016, bevel=0.002).translate(0.0, 0.728, sz * (table_edge_z + 0.020)))
        steel_parts.append(box(0.044, 0.012, 0.064, bevel=0.002).translate(0.0, 0.690, sz * (table_edge_z - 0.016)))
        brass_parts.append(cylinder(0.006, 0.058, segments=10).translate(0.0, 0.708, sz * (table_edge_z - 0.024)))
        brass_parts.append(cylinder(0.016, 0.012, segments=14, bevel=0.002).translate(0.0, 0.674, sz * (table_edge_z - 0.024)))
        arm_mid_z = sz * (table_edge_z + post_z) * 0.5
        arm_len = post_z - table_edge_z + 0.01
        steel_parts.append(box(0.022, 0.018, arm_len, bevel=0.002).translate(0.0, 0.752, arm_mid_z))
        steel_parts.append(cylinder(0.0105, 0.174, segments=14, bevel=0.002).translate(0.0, 0.829, sz * post_z))
        brass_parts.append(cylinder(0.013, 0.012, segments=14, bevel=0.002).translate(0.0, 0.920, sz * post_z))

    pieces.append(("undercarriage_steel", MeshData.combine(steel_parts), mat_steel))
    pieces.append(("hardware_chrome", MeshData.combine(chrome_parts), mat_chrome))
    pieces.append(("hardware_brass", MeshData.combine(brass_parts), mat_brass))
    pieces.append(("feet_and_wheels", MeshData.combine(rubber_parts), mat_rubber_dark))
    pieces.append(("safety_accents_red", MeshData.combine(red_parts), mat_red))

    net_half_z = post_z - 0.014
    top_tape_h = 0.015
    top_tape_y = TT_H + NET_H - top_tape_h * 0.5
    net_top_tape = box(0.0045, top_tape_h, net_half_z * 2.0, bevel=0.0008).translate(0.0, top_tape_y, 0.0)
    pieces.append(("net_top_tape", net_top_tape, mat_white))

    net_bot_y = TT_H + 0.005
    net_top_y = TT_H + NET_H - top_tape_h - 0.001
    mesh_net = net_panel(
        (0.0, net_bot_y, -net_half_z),
        (0.0, net_bot_y, +net_half_z),
        (0.0, net_top_y, +net_half_z),
        (0.0, net_top_y, -net_half_z),
        cols=38,
        rows=5,
        cord_radius=0.0017,
        sag=0.0,
        skip_borders=("top",),
    )
    pieces.append(("net_mesh", mesh_net, mat_net_mesh))
    return pieces


def build_paddle_pieces(
    mat_blade_wood: Material,
    mat_handle_dark: Material,
    mat_red_rubber: Material,
    mat_black_rubber: Material,
    mat_white_tape: Material,
) -> list[tuple[str, MeshData, Material]]:
    """Sculpted ITTF table tennis bat lying flat on Y=0 (blade +X, handle -X, red rubber +Y)."""
    blade_prof = Profile2D.ellipse(0.078, 0.075, segments=32)
    blade = extrude(blade_prof, height=0.006, bevel=0.001, center_y=True)
    rubber_prof = Profile2D.ellipse(0.076, 0.073, segments=32)
    red_sheet = extrude(rubber_prof, height=0.0022, bevel=0.0005, center_y=True).translate(0.0, +0.0042, 0.0)
    blk_sheet = extrude(rubber_prof, height=0.0022, bevel=0.0005, center_y=True).translate(0.0, -0.0042, 0.0)
    neck = box(0.036, 0.0056, 0.034, bevel=0.001).translate(-0.080, 0.0, 0.0)
    handle_sections = [
        (Profile2D.ellipse(0.014, 0.010, segments=20), 0.00),
        (Profile2D.ellipse(0.013, 0.0105, segments=20), 0.03),
        (Profile2D.ellipse(0.0155, 0.0115, segments=20), 0.075),
        (Profile2D.ellipse(0.0185, 0.0125, segments=20), 0.102),
    ]
    handle = loft(handle_sections, cap=True).rotate(0.0, 0.0, 90.0).translate(-0.075, 0.0, 0.0)
    stripe = box(0.098, 0.023, 0.0045, bevel=0.0008).translate(-0.126, 0.0, 0.0)
    dy = 0.0126
    return [
        ("blade_wood", MeshData.combine([blade, neck]).translate(0.0, dy, 0.0), mat_blade_wood),
        ("handle_fl", handle.translate(0.0, dy, 0.0), mat_handle_dark),
        ("handle_inlay", stripe.translate(0.0, dy, 0.0), mat_white_tape),
        ("rubber_red", red_sheet.translate(0.0, dy, 0.0), mat_red_rubber),
        ("rubber_black", blk_sheet.translate(0.0, dy, 0.0), mat_black_rubber),
    ]


def build_surround_barrier_pieces(
    mat_banner: Material,
    mat_frame: Material,
    mat_navy: Material,
    width: float = 2.30,
    height: float = 0.74,
) -> list[tuple[str, MeshData, Material]]:
    """Watertight branded folding A-frame ITTF surround barrier (0 non-manifold edges!)."""
    steel: list[MeshData] = []
    # Top & bottom rails (distinct radius 0.011 vs uprights 0.012 -> zero coplanar welds!)
    steel.append(cylinder(0.011, width - 0.03, segments=12).rotate(0.0, 0.0, 90.0).translate(0.0, height - 0.012, 0.0))
    steel.append(cylinder(0.011, width - 0.03, segments=12).rotate(0.0, 0.0, 90.0).translate(0.0, 0.075, 0.0))
    for sx in (-1.0, 1.0):
        px = sx * (width * 0.5 - 0.014)
        steel.append(cylinder(0.012, height - 0.028, segments=12).translate(px, 0.024 + (height - 0.028) * 0.5, 0.0))
        steel.append(cylinder(0.012, 0.44, segments=12).rotate(90.0, 0.0, 0.0).translate(px, 0.012, 0.0))
        # Offset diagonal A-frame struts slightly in Y & Z so their caps never touch!
        steel.append(strut((px, 0.020, +0.19), (px, 0.32, +0.012), radius=0.0085, segments=8))
        steel.append(strut((px, 0.020, -0.19), (px, 0.35, -0.012), radius=0.0085, segments=8))

    core_h = height - 0.11
    core_y = 0.085 + core_h * 0.5
    core = box(width - 0.05, core_h, 0.022, bevel=0.003).translate(0.0, core_y, 0.0)
    decals = [
        decal_plate(width - 0.08, core_h - 0.02, thickness=0.002, facing="+z").translate(0.0, core_y, +0.0125),
        decal_plate(width - 0.08, core_h - 0.02, thickness=0.002, facing="-z").translate(0.0, core_y, -0.0125),
    ]
    return [
        ("barrier_frame", MeshData.combine(steel), mat_frame),
        ("barrier_core", core, mat_navy),
        ("barrier_graphic", MeshData.combine(decals), mat_banner),
    ]


def build_led_barrier_pieces(
    mat_led_display: Material,
    mat_cabinet: Material,
    width: float = 2.20,
    height: float = 0.72,
) -> list[tuple[str, MeshData, Material]]:
    """Sleek broadcast LED perimeter ad cabinet for Show Court 1, resting at Y=0."""
    cab_h = height - 0.02
    body = box(width, cab_h, 0.13, bevel=0.010).translate(0.0, 0.02 + cab_h * 0.5, 0.0)
    feet = [
        box(0.14, 0.022, 0.30, bevel=0.003).translate(-width * 0.36, 0.011, 0.0),
        box(0.14, 0.022, 0.30, bevel=0.003).translate(+width * 0.36, 0.011, 0.0),
    ]
    screens = [
        decal_plate(width - 0.06, cab_h - 0.06, thickness=0.003, facing="+z").translate(0.0, 0.02 + cab_h * 0.5, +0.067),
        decal_plate(width - 0.06, cab_h - 0.06, thickness=0.003, facing="-z").translate(0.0, 0.02 + cab_h * 0.5, -0.067),
    ]
    return [
        ("led_cabinet", MeshData.combine([body] + feet), mat_cabinet),
        ("led_screens", MeshData.combine(screens), mat_led_display),
    ]


def build_umpire_station_pieces(
    mat_desk_top: Material,
    mat_steel: Material,
    mat_chrome: Material,
    mat_seat_navy: Material,
    mat_flip_score: Material,
    mat_towel_bin: Material,
    mat_towel_badge: Material,
    mat_towel_white: Material,
    mat_towel_red: Material,
) -> list[tuple[str, MeshData, Material]]:
    """Complete ITTF umpire desk, crisp unclipped flip scoreboard, swivel chair & branded towel bins."""
    steel: list[MeshData] = []
    chrome: list[MeshData] = []

    desk_top = box(0.86, 0.032, 0.50, bevel=0.005).translate(0.0, 0.724, 0.0)
    modesty = box(0.74, 0.38, 0.022, bevel=0.003).translate(0.0, 0.50, -0.20)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            steel.append(cylinder(0.015, 0.708, segments=12).translate(sx * 0.37, 0.354, sz * 0.19))
        steel.append(box(0.024, 0.024, 0.36, bevel=0.003).translate(sx * 0.37, 0.18, 0.0))

    # Mechanical Flip Scoreboard with exact outward normal offset -> 100% unclipped digits!
    sb_w, sb_h, sb_bot_d, sb_top_d = 0.44, 0.22, 0.14, 0.024
    sb_z = -0.06
    sb_base = wedge(sb_bot_d, sb_h, sb_w, top_width=sb_top_d).rotate(0.0, 90.0, 0.0).translate(0.0, 0.740 + sb_h * 0.5, sb_z)
    for rx in (-0.14, -0.05, 0.05, 0.14):
        chrome.append(torus(0.014, 0.0028, major_segs=16, minor_segs=8, plane="yz").translate(rx, 0.740 + sb_h + 0.007, sb_z))

    # Compute exact face slope angle & perpendicular outward clearance (+0.006m outside wedge surface!)
    slope_rad = math.atan2((sb_bot_d - sb_top_d) * 0.5, sb_h)
    slope_deg = math.degrees(slope_rad)
    mid_z_half = (sb_bot_d + sb_top_d) * 0.25  # 0.041m
    clear_out = 0.006
    dz_face = mid_z_half + clear_out * math.cos(slope_rad)
    dy_face = 0.740 + sb_h * 0.49 + clear_out * math.sin(slope_rad)
    card_h = sb_h * 0.84
    score_decals = [
        # Front face facing -Z (toward table & spectators): top tilts toward +Z => rotate X by +slope_deg!
        decal_plate(sb_w - 0.03, card_h, thickness=0.003, facing="-z")
        .rotate(+slope_deg, 0.0, 0.0)
        .translate(0.0, dy_face, sb_z - dz_face),
        # Rear face facing +Z (toward umpire): top tilts toward -Z => rotate X by -slope_deg!
        decal_plate(sb_w - 0.03, card_h, thickness=0.003, facing="+z")
        .rotate(-slope_deg, 0.0, 0.0)
        .translate(0.0, dy_face, sb_z + dz_face),
    ]

    # Ergonomic Swivel Umpire Chair at Z = +0.52 facing -Z (with distinct strut start offsets -> 0 nm!)
    cz = 0.52
    for i in range(5):
        ang = math.radians(i * 72.0)
        c_a, s_a = math.cos(ang), math.sin(ang)
        sx0, sz0 = 0.026 * c_a, cz + 0.026 * s_a
        ex, ez = 0.25 * c_a, cz + 0.25 * s_a
        chrome.append(strut((sx0, 0.09, sz0), (ex, 0.048, ez), radius=0.012, segments=8))
        steel.append(cylinder(0.022, 0.044, segments=12).translate(ex, 0.022, ez))
    chrome.append(cylinder(0.024, 0.36, segments=16).translate(0.0, 0.27, cz))
    chair_shell = stadium_seat_mesh(width=0.46, depth=0.44, height=0.52).rotate(0.0, 180.0, 0.0).translate(0.0, 0.44, cz)

    # Twin Branded Court-Side Towel Boxes with layered folded player towels
    bin_outer = box(0.40, 0.46, 0.34, bevel=0.008).translate(0.0, 0.23, 0.0)
    bin_inner = box(0.34, 0.42, 0.28).translate(0.0, 0.27, 0.0)
    bin_hollow = csg_subtract(bin_outer, bin_inner)
    bins = [bin_hollow.translate(-0.98, 0.0, 0.05), bin_hollow.translate(+0.98, 0.0, 0.05)]
    bin_badges = [
        decal_plate(0.28, 0.28, thickness=0.002, facing="-z").translate(-0.98, 0.23, 0.05 - 0.172),
        decal_plate(0.28, 0.28, thickness=0.002, facing="-z").translate(+0.98, 0.23, 0.05 - 0.172),
        decal_plate(0.28, 0.28, thickness=0.002, facing="+z").translate(-0.98, 0.23, 0.05 + 0.172),
        decal_plate(0.28, 0.28, thickness=0.002, facing="+z").translate(+0.98, 0.23, 0.05 + 0.172),
    ]
    towel_l = MeshData.combine([
        box(0.28, 0.045, 0.22, bevel=0.015).translate(-0.98, 0.405, 0.04),
        box(0.26, 0.040, 0.20, bevel=0.014).translate(-0.97, 0.452, 0.045),
    ])
    towel_r = MeshData.combine([
        box(0.28, 0.045, 0.22, bevel=0.015).translate(+0.98, 0.405, 0.04),
        box(0.26, 0.040, 0.20, bevel=0.014).translate(+0.97, 0.452, 0.045),
    ])

    return [
        ("umpire_desk_top", MeshData.combine([desk_top, modesty]), mat_desk_top),
        ("umpire_frame_steel", MeshData.combine(steel + [sb_base]), mat_steel),
        ("umpire_chrome", MeshData.combine(chrome), mat_chrome),
        ("umpire_chair_shell", chair_shell, mat_seat_navy),
        ("umpire_flip_cards", MeshData.combine(score_decals), mat_flip_score),
        ("towel_bins", MeshData.combine(bins), mat_towel_bin),
        ("towel_bin_badges", MeshData.combine(bin_badges), mat_towel_badge),
        ("towel_white", towel_l, mat_towel_white),
        ("towel_red", towel_r, mat_towel_red),
    ]


def build_player_bench_pieces(
    mat_oak: Material,
    mat_steel: Material,
    mat_bottle_blue: Material,
    mat_cap_white: Material,
) -> list[tuple[str, MeshData, Material]]:
    """Modern 2-seat oak-slat & anthracite steel court-side player bench + water bottle (Y=0)."""
    steel: list[MeshData] = []
    slats: list[MeshData] = []
    for sx in (-1.0, 1.0):
        px = sx * 0.58
        # Slight width contrast (0.042 vs 0.038) ensures zero coplanar edge welds in loop legs!
        steel.append(box(0.042, 0.356, 0.042, bevel=0.004).translate(px, 0.214, -0.18))
        steel.append(box(0.042, 0.356, 0.042, bevel=0.004).translate(px, 0.214, +0.18))
        steel.append(box(0.040, 0.036, 0.40, bevel=0.004).translate(px, 0.018, 0.0))
        steel.append(box(0.040, 0.036, 0.40, bevel=0.004).translate(px, 0.410, 0.0))
    steel.append(box(1.11, 0.036, 0.040, bevel=0.004).translate(0.0, 0.39, 0.0))
    for sz in (-0.15, -0.05, +0.05, +0.15):
        slats.append(box(1.48, 0.032, 0.084, bevel=0.005).translate(0.0, 0.444, sz))
    bottle_prof = [
        (0.000, 0.000), (0.034, 0.000), (0.036, 0.015), (0.036, 0.145),
        (0.031, 0.160), (0.036, 0.175), (0.022, 0.205), (0.000, 0.205),
    ]
    bottle = revolve(bottle_prof, segments=20).translate(0.56, 0.460, -0.04)
    cap = cylinder(0.022, 0.022, radius_top=0.015, segments=16, bevel=0.003).translate(0.56, 0.674, -0.04)
    return [
        ("bench_steel", MeshData.combine(steel), mat_steel),
        ("bench_oak", MeshData.combine(slats), mat_oak),
        ("water_bottle", bottle, mat_bottle_blue),
        ("bottle_cap", cap, mat_cap_white),
    ]


def build_ball_trolley_pieces(
    mat_chrome: Material,
    mat_basket_navy: Material,
    mat_ball_white: Material,
    mat_ball_orange: Material,
) -> list[tuple[str, MeshData, Material]]:
    """Watertight rolling multi-ball training basket filled with 40mm table tennis balls (0 nm!)."""
    chrome: list[MeshData] = []
    # 4 legs starting at radial offset 0.020m from stem (zero shared vertex at center!)
    for i in range(4):
        ang = math.radians(i * 90.0 + 45.0)
        c_a, s_a = math.cos(ang), math.sin(ang)
        sx, sz = 0.020 * c_a, 0.020 * s_a
        ex, ez = 0.24 * c_a, 0.24 * s_a
        chrome.append(strut((sx, 0.085, sz), (ex, 0.046, ez), radius=0.011, segments=8))
        chrome.append(cylinder(0.021, 0.042, segments=12).translate(ex, 0.021, ez))
    chrome.append(cylinder(0.018, 0.48, segments=14).translate(0.0, 0.30, 0.0))
    outer = cylinder(0.21, 0.28, radius_top=0.24, segments=24, bevel=0.006).translate(0.0, 0.68, 0.0)
    inner = cylinder(0.185, 0.25, radius_top=0.215, segments=24).translate(0.0, 0.70, 0.0)
    basin = csg_subtract(outer, inner)
    rng = np.random.default_rng(77)
    w_balls: list[MeshData] = []
    o_balls: list[MeshData] = []
    for k in range(22):
        r = float(rng.uniform(0.0, 0.165))
        th = float(rng.uniform(0.0, 2.0 * math.pi))
        by = 0.745 + float(rng.uniform(0.0, 0.042))
        bm = sphere(0.020, subdivisions=2).translate(r * math.cos(th), by, r * math.sin(th))
        if k % 3 == 0:
            o_balls.append(bm)
        else:
            w_balls.append(bm)
    return [
        ("trolley_chrome", MeshData.combine(chrome), mat_chrome),
        ("trolley_basin", basin, mat_basket_navy),
        ("trolley_balls_white", MeshData.combine(w_balls), mat_ball_white),
        ("trolley_balls_orange", MeshData.combine(o_balls), mat_ball_orange),
    ]


def build_robot_catch_station_pieces(
    mat_white: Material,
    mat_red: Material,
    mat_chrome: Material,
    mat_steel: Material,
    mat_navy: Material,
    mat_glass: Material,
    mat_ball_orange: Material,
    mat_green_led: Material,
) -> list[tuple[str, MeshData, Material]]:
    """High-tech tabletop serving robot + U-shaped ball-catch net station grounded at Y=0.

    Local origin sits at the North edge center of Court 4's table (facing +Z along table!).
    """
    # 1. U-shaped aluminum/steel catch net frame standing behind table edge (Z = -0.26)
    frame_parts = [
        cylinder(0.013, 1.44, segments=10).translate(-0.88, 0.72, -0.26),
        cylinder(0.013, 1.44, segments=10).translate(+0.88, 0.72, -0.26),
        # Floor stabilizer feet resting cleanly on Y=0
        box(0.06, 0.024, 0.36, bevel=0.004).translate(-0.88, 0.012, -0.26),
        box(0.06, 0.024, 0.36, bevel=0.004).translate(+0.88, 0.012, -0.26),
        # Upper crossbar + side return wing arms
        cylinder(0.011, 1.72, segments=10).rotate(0.0, 0.0, 90.0).translate(0.0, 1.425, -0.26),
        cylinder(0.010, 0.62, segments=10).rotate(90.0, 0.0, 0.0).translate(-0.88, 1.425, +0.06),
        cylinder(0.010, 0.62, segments=10).rotate(90.0, 0.0, 0.0).translate(+0.88, 1.425, +0.06),
        # Lower collector trough bar
        cylinder(0.010, 1.72, segments=10).rotate(0.0, 0.0, 90.0).translate(0.0, 0.72, -0.26),
    ]
    # Crisp white top tape strip across catch net
    catch_top_tape = box(1.74, 0.028, 0.012, bevel=0.002).translate(0.0, 1.425, -0.245)
    # 3D mesh catch net + angled blue collector apron
    catch_net = net_panel(
        (-0.85, 0.74, -0.26),
        (+0.85, 0.74, -0.26),
        (+0.85, 1.40, -0.26),
        (-0.85, 1.40, -0.26),
        cols=18, rows=7, cord_radius=0.0038, skip_borders=("top",),
    )
    collector_apron = box(1.68, 0.016, 0.26, bevel=0.003).rotate(-22.0, 0.0, 0.0).translate(0.0, 0.72, -0.14)

    # 2. High-Contrast Matte-White & Crimson Pro Serving Robot sitting on tabletop (Y = TT_H = 0.76m!)
    robot_white = MeshData.combine([
        box(0.28, 0.16, 0.22, bevel=0.018).translate(0.0, TT_H + 0.08, +0.14),
        cylinder(0.044, 0.24, segments=18).translate(0.0, TT_H + 0.25, +0.14),
    ])
    robot_red = MeshData.combine([
        # Angled control panel console + oscillating dual-wheel launcher cowl
        box(0.22, 0.055, 0.03, bevel=0.005).rotate(-25.0, 0.0, 0.0).translate(0.0, TT_H + 0.10, +0.255),
        cylinder(0.058, 0.16, radius_top=0.046, segments=20, bevel=0.006).rotate(78.0, 0.0, 0.0).translate(0.0, TT_H + 0.36, +0.22),
    ])
    robot_chrome = cylinder(0.026, 0.12, segments=16).rotate(78.0, 0.0, 0.0).translate(0.0, TT_H + 0.38, +0.30)
    status_led = box(0.036, 0.014, 0.010, bevel=0.002).translate(0.07, TT_H + 0.115, +0.265)

    # Clear conical ball hopper packed with 16 bright orange 40mm balls!
    hopper_outer = cylinder(0.085, 0.22, radius_top=0.175, segments=22, bevel=0.005).translate(0.0, TT_H + 0.29, +0.02)
    hopper_inner = cylinder(0.072, 0.20, radius_top=0.160, segments=22).translate(0.0, TT_H + 0.31, +0.02)
    hopper = csg_subtract(hopper_outer, hopper_inner)
    rng = np.random.default_rng(109)
    balls = []
    for k in range(16):
        r = float(rng.uniform(0.0, 0.115))
        th = float(rng.uniform(0.0, 2.0 * math.pi))
        by = TT_H + 0.27 + float(rng.uniform(0.0, 0.095))
        balls.append(sphere(0.020, subdivisions=2).translate(r * math.cos(th), by, +0.02 + r * math.sin(th)))

    return [
        ("catch_frame", MeshData.combine(frame_parts), mat_steel),
        ("catch_net", MeshData.combine([catch_net, collector_apron]), mat_navy),
        ("robot_white", MeshData.combine([robot_white, catch_top_tape]), mat_white),
        ("robot_red", robot_red, mat_red),
        ("robot_chrome", robot_chrome, mat_chrome),
        ("robot_status_led", status_led, mat_green_led),
        ("robot_hopper", hopper, mat_glass),
        ("robot_balls", MeshData.combine(balls), mat_ball_orange),
    ]


def build_broadcast_camera_pieces(
    mat_steel: Material,
    mat_body: Material,
    mat_chrome: Material,
    mat_lens_glass: Material,
    mat_tally_red: Material,
) -> list[tuple[str, MeshData, Material]]:
    """Watertight broadcast cinema camera on 3-leg aluminum tripod (facing +Z, Y=0)."""
    tripod: list[MeshData] = []
    head_y = 1.48
    for i in range(3):
        ang = math.radians(i * 120.0 + 30.0)
        c_a, s_a = math.cos(ang), math.sin(ang)
        fx, fz = 0.44 * c_a, 0.44 * s_a
        tripod.append(strut((fx, 0.032, fz), (0.065 * c_a, head_y - 0.01, 0.065 * s_a), radius=0.014, segments=8))
        tripod.append(cylinder(0.022, 0.030, segments=12).translate(fx, 0.015, fz))
        # Mid-level spreader starting cleanly at radial offset 0.02m from center
        tripod.append(strut((0.02 * c_a, 0.62, 0.02 * s_a), (fx * 0.56, 0.62, fz * 0.56), radius=0.009, segments=8))
    tripod.append(cylinder(0.026, 0.05, segments=12).translate(0.0, 0.62, 0.0))
    tripod.append(cylinder(0.058, 0.08, segments=16, bevel=0.004).translate(0.0, head_y + 0.02, 0.0))
    tripod.append(strut((0.06, head_y + 0.03, -0.04), (0.14, head_y - 0.14, -0.36), radius=0.009, segments=8))

    cam_y = head_y + 0.16
    cam_body = [
        box(0.18, 0.20, 0.36, bevel=0.014).translate(0.0, cam_y, 0.0),
        box(0.04, 0.03, 0.24, bevel=0.006).translate(0.0, cam_y + 0.14, -0.02),
        box(0.03, 0.044, 0.03, bevel=0.004).translate(0.0, cam_y + 0.112, -0.10),
        box(0.03, 0.044, 0.03, bevel=0.004).translate(0.0, cam_y + 0.112, +0.07),
        box(0.19, 0.14, 0.08, bevel=0.008).translate(0.0, cam_y, +0.39),
        cylinder(0.032, 0.11, segments=16).rotate(90.0, 0.0, 0.0).translate(0.0, cam_y + 0.05, -0.23),
    ]
    lens_barrel = cylinder(0.058, 0.24, radius_top=0.064, segments=22, bevel=0.004).rotate(90.0, 0.0, 0.0).translate(0.0, cam_y, +0.26)
    lens_glass = cylinder(0.054, 0.012, segments=22).rotate(90.0, 0.0, 0.0).translate(0.0, cam_y, +0.39)
    tally_led = box(0.040, 0.020, 0.018, bevel=0.003).translate(0.0, cam_y + 0.165, +0.06)

    return [
        ("tripod_legs", MeshData.combine(tripod), mat_steel),
        ("camera_body", MeshData.combine(cam_body), mat_body),
        ("camera_lens", lens_barrel, mat_chrome),
        ("camera_glass", lens_glass, mat_lens_glass),
        ("camera_tally", tally_led, mat_tally_red),
    ]


def build_potted_ficus_pieces(
    mat_planter: Material,
    mat_soil: Material,
    mat_trunk: Material,
    mat_foliage_oak: Material,
) -> list[tuple[str, MeshData, Material]]:
    """Architectural indoor lobby potted ficus tree (revolved ceramic planter + sculpted canopy, Y=0)."""
    pot_rz = [
        (0.000, 0.000), (0.165, 0.000), (0.195, 0.12), (0.225, 0.36),
        (0.235, 0.44), (0.215, 0.45), (0.190, 0.38), (0.000, 0.38),
    ]
    pot = revolve(pot_rz, segments=24)
    soil = cylinder(0.198, 0.04, segments=20).translate(0.0, 0.385, 0.0)
    trunk = MeshData.combine([
        tube_along_curve(Curve3D.bezier([(0.0, 0.38, 0.0), (0.03, 0.78, 0.02), (-0.02, 1.32, -0.02)], samples=14), radius=0.030, radius_end=0.012, segments=10),
        tube_along_curve(Curve3D.bezier([(0.01, 0.86, 0.01), (0.18, 1.18, 0.12)], samples=10), radius=0.015, radius_end=0.007, segments=8),
        tube_along_curve(Curve3D.bezier([(-0.01, 0.94, -0.01), (-0.19, 1.24, -0.10)], samples=10), radius=0.014, radius_end=0.007, segments=8),
        tube_along_curve(Curve3D.bezier([(0.00, 1.02, 0.01), (-0.12, 1.34, +0.16)], samples=10), radius=0.012, radius_end=0.006, segments=8),
        tube_along_curve(Curve3D.bezier([(0.01, 1.06, -0.01), (+0.14, 1.36, -0.15)], samples=10), radius=0.012, radius_end=0.006, segments=8),
    ])
    # Sculpted multi-tuft organic botanical foliage crown (18 varied leaf clusters!)
    rng = np.random.default_rng(314)
    leaves: list[MeshData] = []
    crown_pts = [
        (0.00, 1.56, 0.00, 0.15), (0.08, 1.48, 0.06, 0.14), (-0.09, 1.49, -0.05, 0.14),
        (0.18, 1.28, 0.14, 0.15), (-0.20, 1.30, -0.12, 0.15), (-0.15, 1.38, 0.16, 0.14),
        (0.16, 1.40, -0.16, 0.14), (0.24, 1.16, 0.04, 0.13), (-0.24, 1.18, 0.06, 0.13),
        (0.04, 1.24, 0.24, 0.13), (-0.05, 1.22, -0.23, 0.13), (0.14, 1.14, -0.18, 0.12),
        (-0.16, 1.15, 0.18, 0.12), (0.00, 1.36, 0.00, 0.16), (0.10, 1.32, -0.06, 0.13),
        (-0.10, 1.34, 0.05, 0.13), (0.02, 1.66, -0.02, 0.11), (-0.06, 1.58, 0.10, 0.11),
    ]
    for idx, (x, y, z, r) in enumerate(crown_pts):
        m_leaf = displace(sphere(r, subdivisions=2), strength=0.036, scale=7.0, kind="fbm", seed=idx + 31)
        m_leaf = m_leaf.scale(1.12, 0.84, 1.06).rotate(float(rng.uniform(-25, 25)), float(rng.uniform(0, 360)), float(rng.uniform(-25, 25)))
        leaves.append(m_leaf.translate(x, y, z))
    return [
        ("planter", pot, mat_planter),
        ("soil", soil, mat_soil),
        ("trunk", trunk, mat_trunk),
        ("foliage", MeshData.combine(leaves), mat_foliage_oak),
    ]


def build_trophy_cup(scale: float, mat_metal_cup: Material, mat_marble: Material) -> list[tuple[str, MeshData, Material]]:
    """Sculpted championship trophy cup with revolved chalice, swept handles & marble plinth (Y=0)."""
    plinth = box(0.11 * scale, 0.08 * scale, 0.11 * scale, bevel=0.005 * scale).translate(0.0, 0.04 * scale, 0.0)
    cup_rz = [
        (0.000, 0.000), (0.048, 0.000), (0.044, 0.018), (0.016, 0.035),
        (0.013, 0.095), (0.022, 0.112), (0.015, 0.125), (0.064, 0.165),
        (0.072, 0.255), (0.080, 0.280), (0.070, 0.285), (0.058, 0.245),
        (0.042, 0.175), (0.000, 0.165),
    ]
    chalice = revolve([(r * scale, y * scale) for r, y in cup_rz], segments=28).translate(0.0, 0.08 * scale, 0.0)
    handles: list[MeshData] = []
    for sx in (-1.0, 1.0):
        c_pts = [
            (sx * 0.062 * scale, 0.245 * scale, 0.0),
            (sx * 0.118 * scale, 0.258 * scale, 0.0),
            (sx * 0.112 * scale, 0.185 * scale, 0.0),
            (sx * 0.048 * scale, 0.145 * scale, 0.0),
        ]
        handles.append(tube_along_curve(Curve3D.bezier(c_pts, samples=18), radius=0.007 * scale, segments=10, cap=True).translate(0.0, 0.08 * scale, 0.0))
    return [
        ("plinth", plinth, mat_marble),
        ("chalice", MeshData.combine([chalice] + handles), mat_metal_cup),
    ]


# =============================================================================
# 4. MAIN SCENE BUILDER
# =============================================================================
def build() -> Scene:
    scene = Scene("championship_table_tennis_hall")

    # -------------------------------------------------------------------------
    # A. SHARED PBR MATERIAL PALETTE
    # -------------------------------------------------------------------------
    mat_concrete = mat_solid("concrete_plinth", (0.28, 0.30, 0.33), roughness=0.86)
    mat_oak_floor = mat_wood("oak", roughness=0.38, rings=10.0, tiling=(8.0, 6.0), seed=14)
    mat_oak_slat = mat_wood("oak", roughness=0.48, rings=9.0, tiling=(1.5, 4.0), seed=29)
    mat_walnut = mat_wood("walnut", roughness=0.40, rings=12.0, tiling=(2.0, 2.0), seed=18)
    mat_ash_blade = mat_wood("ash", roughness=0.46, rings=14.0, tiling=(1.0, 1.0), seed=7)

    mat_steel_dark = mat_solid("anthracite_steel", (0.14, 0.16, 0.19), metallic=0.72, roughness=0.34)
    mat_steel_truss = mat_solid("truss_steel", (0.22, 0.25, 0.29), metallic=0.68, roughness=0.38)
    mat_facade_cladding = mat_solid("facade_anthracite", (0.17, 0.19, 0.23), metallic=0.38, roughness=0.46)
    mat_aluminum = mat_metal("aluminum", roughness=0.28, tiling=(2.0, 2.0))
    mat_chrome = mat_metal("chrome", roughness=0.14, tiling=(1.0, 1.0))
    mat_brass = mat_metal("brass", roughness=0.24, tiling=(1.0, 1.0))
    mat_gold = mat_metal("gold", roughness=0.18, tiling=(1.0, 1.0))
    mat_galv_duct = mat_solid("galv_hvac", (0.64, 0.67, 0.70), metallic=0.76, roughness=0.36)

    mat_wall_ext = mat_stone("plaster", tiling=(6.0, 3.0), seed=52)
    mat_wall_dado = mat_solid("wall_navy_acoustic", (0.10, 0.14, 0.22), roughness=0.82)
    mat_acoustic_felt = mat_solid("acoustic_felt_dark", (0.09, 0.10, 0.13), roughness=0.92)
    mat_bleacher_conc = mat_solid("bleacher_concrete", (0.36, 0.38, 0.42), roughness=0.78)
    mat_roof_ext = mat_solid("roof_exterior_slate", (0.20, 0.23, 0.28), metallic=0.42, roughness=0.46)
    mat_glass_clear = mat_glass((0.76, 0.88, 0.96), alpha=0.36)
    mat_glass_skylight = mat_glass((0.88, 0.94, 0.99), alpha=0.30)

    mat_taraflex_edge = mat_solid("taraflex_border", (0.36, 0.08, 0.11), roughness=0.68)
    mat_tt_edge = mat_solid("tt_table_edge", (0.07, 0.14, 0.30), roughness=0.52)
    mat_red_accent = mat_paint("crimson_accent", (0.84, 0.14, 0.18), roughness=0.28, metallic=0.10)
    mat_yellow_safety = mat_solid("safety_yellow", (0.94, 0.76, 0.14), roughness=0.48)
    mat_navy_fabric = mat_solid("navy_fabric", (0.09, 0.15, 0.28), roughness=0.78)
    mat_white_matte = mat_solid("matte_white", (0.95, 0.96, 0.97), roughness=0.50)
    mat_ball_white = mat_solid("ball_white", (0.97, 0.97, 0.96), roughness=0.34)
    mat_ball_orange = mat_solid("ball_orange", (0.98, 0.48, 0.10), roughness=0.34)
    mat_rubber_dark = mat_rubber((0.10, 0.10, 0.11))
    mat_rubber_red = mat_solid("paddle_red_rubber", (0.82, 0.11, 0.13), roughness=0.34)
    mat_rubber_black = mat_solid("paddle_black_rubber", (0.07, 0.07, 0.08), roughness=0.34)
    mat_net_mesh = mat_solid("net_mesh_cord", (0.08, 0.09, 0.12), roughness=0.72)
    mat_seat_white_tint = mat_solid("seat_tint_base", (0.96, 0.96, 0.98), roughness=0.34)
    mat_bottle_blue = mat_glass((0.20, 0.62, 0.92), alpha=0.62)
    mat_marble = mat_stone("granite", tiling=(1.0, 1.0), seed=33)
    mat_soil = mat_solid("planter_soil", (0.18, 0.14, 0.10), roughness=0.92)
    mat_foliage_ficus = mat_foliage("oak", tiling=(2.0, 2.0))
    mat_bark_trunk = mat_bark(tiling=(1.5, 2.0))

    mat_led_sports = mat_emissive("sports_led_light", (1.0, 0.98, 0.94), strength=2.6)
    mat_led_warm = mat_emissive("warm_gallery_led", (1.0, 0.90, 0.72), strength=2.1)
    mat_tally_red = mat_emissive("camera_tally_glow", (1.0, 0.12, 0.10), strength=2.2)
    mat_status_green = mat_emissive("robot_green_led", (0.15, 0.96, 0.36), strength=2.0)

    # Custom TextureCanvas Materials
    mat_tt_surface = make_table_surface_mat()
    mat_tt_apron = make_table_apron_mat()
    mat_show_floor = make_show_court_mat()
    mat_court2_floor = make_club_court_mat("COURT 2", "COMPETITION", "c2")
    mat_court3_floor = make_club_court_mat("COURT 3", "COMPETITION", "c3")
    mat_court4_floor = make_club_court_mat("COURT 4", "COACHING BAY", "c4")
    mat_led_banner = make_led_barrier_mat()
    mat_surround_banner = make_surround_banner_mat()
    mat_towel_badge = make_towel_box_badge_mat()
    mat_scoreboard = make_main_scoreboard_mat()
    mat_flip_c1 = make_flip_score_mat("10", "09", "3", "2", "flip_score_c1")
    mat_flip_c2 = make_flip_score_mat("07", "05", "1", "1", "flip_score_c2")
    mat_flip_c3 = make_flip_score_mat("11", "08", "2", "0", "flip_score_c3")
    mat_clock_face = make_wall_clock_mat()
    mat_climate_face = make_climate_board_mat()
    mat_bracket = make_bracket_board_mat()
    mat_whiteboard = make_coach_whiteboard_mat()
    mat_exit_glow = make_exit_sign_mat()
    mat_west_mural = make_west_mural_mat()
    mat_ext_canopy_sign = make_exterior_canopy_sign_mat()
    mat_rec_plaque = make_reception_plaque_mat()
    mat_comm_screen = make_commentary_screen_mat()

    # -------------------------------------------------------------------------
    # B. LAYER 1: SUBDIVIDED FOUNDATION, HARDWOOD HALL FLOOR & 4 TARAFLEX COURTS
    # -------------------------------------------------------------------------
    # Creased subdivision preserves exact 90-deg watertight edges while providing clean contact grid!
    scene.add(
        "foundation_plinth",
        subdivide(box(HALL_W + WALL_T * 2.0 + 0.8, 0.26, HALL_D + WALL_T * 2.0 + 0.8), levels=3, crease_angle=45.0),
        mat_concrete,
        pos=(0.0, -0.15, 0.0),
    )
    scene.add(
        "hall_oak_floor",
        subdivide(box(HALL_W + 0.04, 0.02, HALL_D + 0.04), levels=4, crease_angle=45.0),
        mat_oak_floor,
        pos=(0.0, -0.01, 0.0),
        parent="foundation_plinth",
    )

    court_specs = [
        ("court1_show", 0.0, -0.80, 12.20, 6.20, mat_show_floor),
        ("court2_sw", -7.40, +6.70, 12.00, 5.90, mat_court2_floor),
        ("court3_se", +7.40, +6.70, 12.00, 5.90, mat_court3_floor),
        ("court4_coach", -10.80, -0.80, 6.40, 6.20, mat_court4_floor),
    ]
    for cname, cx, cz, cw, cd, cmat in court_specs:
        scene.add(
            f"{cname}_base",
            box(cw + 0.12, 0.006, cd + 0.12, bevel=0.002),
            mat_taraflex_edge,
            pos=(cx, 0.003, cz),
            parent="hall_oak_floor",
        )
        scene.add(
            f"{cname}_mat",
            decal_plate(cw, cd, thickness=0.002, facing="+y"),
            cmat,
            pos=(cx, 0.007, cz),
            parent=f"{cname}_base",
        )

    # Exterior East entrance landing platform
    scene.add(
        "east_entry_landing",
        box(2.10, 0.24, 4.80, bevel=0.02),
        mat_concrete,
        pos=(HALF_W + WALL_T + 1.05, -0.14, -0.80),
        parent="foundation_plinth",
        allow_overlap_with=("foundation_plinth",),
    )

    # -------------------------------------------------------------------------
    # C. LAYER 2: ARCHITECTURAL WALLS (CSG WINDOWS/DOORS), EXTERIOR CLADDING
    # -------------------------------------------------------------------------
    # 1. North Wall (Z = -11.36 .. -11.00; +0.008m wider X avoids shared vertical corner edge with W/E walls!)
    scene.add(
        "wall_north_shell",
        subdivide(box(HALL_W + WALL_T * 2.0 + 0.008, EAVE_H, WALL_T), levels=3, crease_angle=45.0),
        mat_wall_ext,
        pos=(0.0, EAVE_H * 0.5, -(HALF_D + WALL_T * 0.5)),
        parent="foundation_plinth",
    )
    scene.add(
        "wall_north_acoustic",
        subdivide(box(HALL_W - 0.10, EAVE_H - 0.15, 0.04), levels=3, crease_angle=45.0),
        mat_wall_dado,
        pos=(0.0, (EAVE_H - 0.15) * 0.5, -(HALF_D - 0.02)),
        parent="wall_north_shell",
    )

    # 2. South Wall (Z = +11.00 .. +11.36; +0.008m wider X avoids shared vertical corner edge!)
    south_raw = box(HALL_W + WALL_T * 2.0 + 0.008, EAVE_H, WALL_T).translate(0.0, EAVE_H * 0.5, HALF_D + WALL_T * 0.5)
    south_cutters = [
        box(4.20, 1.80, WALL_T + 0.20).translate(wx, 6.45, HALF_D + WALL_T * 0.5)
        for wx in (-10.0, -5.0, +5.0, +10.0)
    ]
    scene.add("wall_south_shell", csg_subtract(south_raw, *south_cutters), mat_wall_ext, parent="foundation_plinth")
    scene.add("wall_south_dado", box(HALL_W - 0.10, 2.796, 0.04), mat_wall_dado, pos=(0.0, 1.398, HALF_D - 0.02), parent="wall_south_shell")
    scene.add("wall_south_felt", box(HALL_W - 0.10, 2.596, 0.03), mat_acoustic_felt, pos=(0.0, 4.102, HALF_D - 0.015), parent="wall_south_shell")
    scene.add("wall_south_rail", box(HALL_W - 0.10, 0.06, 0.07, bevel=0.008), mat_aluminum, pos=(0.0, 2.82, HALF_D - 0.035), parent="wall_south_dado", allow_overlap_with=("wall_south_felt", "wall_south_shell"))

    # Watertight South clerestory frames (mullions inset in depth 0.124 vs 0.140 & trimmed height -> 0 nm!)
    s_mullions: list[MeshData] = []
    s_glass: list[MeshData] = []
    for wx in (-10.0, -5.0, +5.0, +10.0):
        wz = HALF_D + WALL_T * 0.5
        s_glass.append(box(4.06, 1.66, 0.024).translate(wx, 6.45, wz))
        s_mullions.append(box(4.20, 0.07, 0.14).translate(wx, 5.585, wz))
        s_mullions.append(box(4.20, 0.07, 0.14).translate(wx, 7.315, wz))
        for mx in (-2.065, -0.70, +0.70, +2.065):
            s_mullions.append(box(0.066, 1.656, 0.124).translate(wx + mx, 6.45, wz))
    scene.add("wall_south_win_frames", MeshData.combine(s_mullions), mat_steel_dark, parent="wall_south_shell", allow_overlap_with=("wall_south_shell",))
    scene.add("wall_south_win_glass", MeshData.combine(s_glass), mat_glass_clear, parent="wall_south_win_frames", allow_overlap_with=("wall_south_win_frames",))

    # 3. West Wall (X = -15.36 .. -15.00) with CSG clerestory windows + Emergency Exit Door (Z = +3.0)
    west_raw = box(WALL_T, EAVE_H, HALL_D).translate(-(HALF_W + WALL_T * 0.5), EAVE_H * 0.5, 0.0)
    west_cutters = [
        box(WALL_T + 0.20, 1.75, 4.00).translate(-(HALF_W + WALL_T * 0.5), 6.45, wz)
        for wz in (-7.5, -2.5, +2.5, +7.5)
    ] + [
        box(WALL_T + 0.20, 2.35, 1.70).translate(-(HALF_W + WALL_T * 0.5), 1.175, +3.0),
    ]
    scene.add("wall_west_shell", csg_subtract(west_raw, *west_cutters), mat_wall_ext, parent="foundation_plinth")
    west_dado_raw = box(0.04, 2.796, HALL_D - 0.10).translate(-(HALF_W - 0.02), 1.398, 0.0)
    west_dado_cut = box(0.20, 2.40, 1.82).translate(-(HALF_W - 0.02), 1.20, +3.0)
    scene.add("wall_west_dado", csg_subtract(west_dado_raw, west_dado_cut), mat_wall_dado, parent="wall_west_shell")
    scene.add("wall_west_felt", box(0.03, 2.596, HALL_D - 0.10), mat_acoustic_felt, pos=(-(HALF_W - 0.015), 4.102, 0.0), parent="wall_west_shell")
    scene.add("wall_west_rail", box(0.07, 0.06, HALL_D - 0.10, bevel=0.008), mat_aluminum, pos=(-(HALF_W - 0.035), 2.82, 0.0), parent="wall_west_dado", allow_overlap_with=("wall_west_felt", "wall_west_shell"))

    # Watertight West emergency exit door (trimmed heights & inset depth -> 0 nm!)
    wx_door = -(HALF_W + WALL_T * 0.5)
    w_door_parts = [
        box(0.144, 2.266, 0.08).translate(wx_door, 1.133, +2.19),
        box(0.144, 2.266, 0.08).translate(wx_door, 1.133, +3.81),
        box(0.16, 0.08, 1.70).translate(wx_door, 2.31, +3.00),
        box(0.06, 2.24, 0.74, bevel=0.005).translate(wx_door, 1.13, +2.61),
        box(0.06, 2.24, 0.74, bevel=0.005).translate(wx_door, 1.13, +3.39),
    ]
    scene.add("west_exit_door", MeshData.combine(w_door_parts), mat_steel_dark, parent="wall_west_shell", allow_overlap_with=("wall_west_shell",))
    scene.add(
        "west_exit_pushbars",
        MeshData.combine([
            box(0.05, 0.06, 0.58, bevel=0.008).translate(wx_door + 0.06, 1.02, +2.61),
            box(0.05, 0.06, 0.58, bevel=0.008).translate(wx_door + 0.06, 1.02, +3.39),
        ]),
        mat_aluminum,
        parent="west_exit_door",
    )
    w_mull: list[MeshData] = []
    w_gls: list[MeshData] = []
    for wz in (-7.5, -2.5, +2.5, +7.5):
        w_gls.append(box(0.024, 1.62, 3.86).translate(wx_door, 6.45, wz))
        w_mull.append(box(0.14, 0.07, 4.00).translate(wx_door, 5.61, wz))
        w_mull.append(box(0.14, 0.07, 4.00).translate(wx_door, 7.29, wz))
        for mz in (-1.965, -0.65, +0.65, +1.965):
            w_mull.append(box(0.124, 1.606, 0.066).translate(wx_door, 6.45, wz + mz))
    scene.add("wall_west_win_frames", MeshData.combine(w_mull), mat_steel_dark, parent="wall_west_shell", allow_overlap_with=("wall_west_shell",))
    scene.add("wall_west_win_glass", MeshData.combine(w_gls), mat_glass_clear, parent="wall_west_win_frames", allow_overlap_with=("wall_west_win_frames",))

    # 4. East Wall (X = +15.00 .. +15.36) with Recessed Double Glass Doors + Tall Lobby Glass Sidelights!
    east_raw = box(WALL_T, EAVE_H, HALL_D).translate(HALF_W + WALL_T * 0.5, EAVE_H * 0.5, 0.0)
    east_cutters = [
        box(WALL_T + 0.20, 1.75, 4.00).translate(HALF_W + WALL_T * 0.5, 6.45, wz)
        for wz in (-7.5, -2.5, +2.5, +7.5)
    ] + [
        # Main architectural glazed lobby portal (Z = -2.05 .. +0.45, Y = 0..2.65)
        box(WALL_T + 0.20, 2.65, 2.50).translate(HALF_W + WALL_T * 0.5, 1.325, -0.80),
        # Tall vertical glass sidelights flanking the entrance (Z = -2.80..-2.20 and +0.60..+1.20)
        box(WALL_T + 0.20, 2.35, 0.58).translate(HALF_W + WALL_T * 0.5, 1.475, -2.50),
        box(WALL_T + 0.20, 2.35, 0.58).translate(HALF_W + WALL_T * 0.5, 1.475, +0.90),
    ]
    scene.add("wall_east_shell", csg_subtract(east_raw, *east_cutters), mat_wall_ext, parent="foundation_plinth")
    east_dado_raw = box(0.04, 2.796, HALL_D - 0.10).translate(HALF_W - 0.02, 1.398, 0.0)
    east_dado_cuts = [
        box(0.20, 2.70, 2.62).translate(HALF_W - 0.02, 1.35, -0.80),
        box(0.20, 2.40, 0.64).translate(HALF_W - 0.02, 1.475, -2.50),
        box(0.20, 2.40, 0.64).translate(HALF_W - 0.02, 1.475, +0.90),
    ]
    scene.add("wall_east_dado", csg_subtract(east_dado_raw, *east_dado_cuts), mat_wall_dado, parent="wall_east_shell")
    scene.add("wall_east_felt", box(0.03, 2.596, HALL_D - 0.10), mat_acoustic_felt, pos=(HALF_W - 0.015, 4.102, 0.0), parent="wall_east_shell")
    scene.add("wall_east_rail", box(0.07, 0.06, HALL_D - 0.10, bevel=0.008), mat_aluminum, pos=(HALF_W - 0.035, 2.82, 0.0), parent="wall_east_dado", allow_overlap_with=("wall_east_felt", "wall_east_shell"))

    # Watertight East Entrance Frames & Glass (inset depths & trimmed heights -> 0 nm!)
    ex_door = HALF_W + WALL_T * 0.5
    e_door_frame = [
        box(0.204, 2.556, 0.09).translate(ex_door, 1.278, -2.005),
        box(0.204, 2.556, 0.09).translate(ex_door, 1.278, +0.405),
        box(0.22, 0.09, 2.50).translate(ex_door, 2.605, -0.80),
        box(0.068, 0.14, 1.08).translate(ex_door, 0.08, -1.42),
        box(0.068, 0.14, 1.08).translate(ex_door, 0.08, -0.18),
        box(0.068, 0.10, 1.08).translate(ex_door, 2.48, -1.42),
        box(0.068, 0.10, 1.08).translate(ex_door, 2.48, -0.18),
        box(0.076, 2.48, 0.072).translate(ex_door, 1.28, -0.845),
        box(0.076, 2.48, 0.072).translate(ex_door, 1.28, -0.755),
        # Sidelight perimeter frames
        box(0.14, 0.07, 0.58).translate(ex_door, 0.335, -2.50),
        box(0.14, 0.07, 0.58).translate(ex_door, 2.615, -2.50),
        box(0.14, 0.07, 0.58).translate(ex_door, 0.335, +0.90),
        box(0.14, 0.07, 0.58).translate(ex_door, 2.615, +0.90),
    ]
    scene.add("east_entry_frame", MeshData.combine(e_door_frame), mat_steel_dark, parent="wall_east_shell", allow_overlap_with=("wall_east_shell",))
    scene.add(
        "east_entry_glass",
        MeshData.combine([
            box(0.022, 2.28, 1.04).translate(ex_door, 1.29, -1.40),
            box(0.022, 2.28, 1.04).translate(ex_door, 1.29, -0.20),
            box(0.022, 2.20, 0.52).translate(ex_door, 1.475, -2.50),
            box(0.022, 2.20, 0.52).translate(ex_door, 1.475, +0.90),
        ]),
        mat_glass_clear,
        parent="east_entry_frame",
        allow_overlap_with=("east_entry_frame",),
    )
    handles = []
    for dx in (-0.075, +0.075):
        for dz in (-0.92, -0.68):
            handles.append(cylinder(0.014, 0.72, segments=12, bevel=0.003).translate(ex_door + dx, 1.15, dz))
            handles.append(cylinder(0.010, 0.068, segments=10).rotate(0.0, 0.0, 90.0).translate(ex_door + dx * 0.5, 1.44, dz))
            handles.append(cylinder(0.010, 0.068, segments=10).rotate(0.0, 0.0, 90.0).translate(ex_door + dx * 0.5, 0.86, dz))
    scene.add("east_entry_handles", MeshData.combine(handles), mat_chrome, parent="east_entry_frame", allow_overlap_with=("east_entry_frame",))

    e_mull: list[MeshData] = []
    e_gls: list[MeshData] = []
    for wz in (-7.5, -2.5, +2.5, +7.5):
        e_gls.append(box(0.024, 1.62, 3.86).translate(ex_door, 6.45, wz))
        e_mull.append(box(0.14, 0.07, 4.00).translate(ex_door, 5.61, wz))
        e_mull.append(box(0.14, 0.07, 4.00).translate(ex_door, 7.29, wz))
        for mz in (-1.965, -0.65, +0.65, +1.965):
            e_mull.append(box(0.124, 1.606, 0.066).translate(ex_door, 6.45, wz + mz))
    scene.add("wall_east_win_frames", MeshData.combine(e_mull), mat_steel_dark, parent="wall_east_shell", allow_overlap_with=("wall_east_shell",))
    scene.add("wall_east_win_glass", MeshData.combine(e_gls), mat_glass_clear, parent="wall_east_win_frames", allow_overlap_with=("wall_east_win_frames",))

    # 5. CONTEMPORARY ARCHITECTURAL EXTERIOR FACADE CLADDING, FINS & CANTILEVERED ENTRANCE CANOPY!
    # Exterior anthracite lower plinth band & horizontal crimson architectural stripe around N/W/E walls
    ext_cladding: list[MeshData] = [
        # North exterior plinth & cornice reveal
        box(HALL_W + WALL_T * 2.0 + 0.10, 1.05, 0.05, bevel=0.008).translate(0.0, 0.525, -(HALF_D + WALL_T + 0.025)),
        box(HALL_W + WALL_T * 2.0 + 0.14, 0.14, 0.08, bevel=0.008).translate(0.0, 5.38, -(HALF_D + WALL_T + 0.04)),
        # West exterior plinth (split cleanly around emergency exit Z = +2.10..+3.90)
        box(0.05, 1.05, 13.30, bevel=0.008).translate(-(HALF_W + WALL_T + 0.025), 0.525, -4.55),
        box(0.05, 1.05, 7.30, bevel=0.008).translate(-(HALF_W + WALL_T + 0.025), 0.525, +7.55),
        box(0.08, 0.14, HALL_D + WALL_T * 2.0 + 0.10, bevel=0.008).translate(-(HALF_W + WALL_T + 0.04), 5.38, 0.0),
        # East exterior plinth (split cleanly around glazed entrance Z = -2.90..+1.30)
        box(0.05, 1.05, 8.30, bevel=0.008).translate(+(HALF_W + WALL_T + 0.025), 0.525, -7.05),
        box(0.05, 1.05, 9.90, bevel=0.008).translate(+(HALF_W + WALL_T + 0.025), 0.525, +6.25),
        box(0.08, 0.14, HALL_D + WALL_T * 2.0 + 0.10, bevel=0.008).translate(+(HALF_W + WALL_T + 0.04), 5.38, 0.0),
    ]
    # Architectural exterior vertical fins every 5m along North, West, and East walls
    for fx in (-12.5, -7.5, -2.5, +2.5, +7.5, +12.5):
        ext_cladding.append(box(0.16, 6.75, 0.24, bevel=0.012).translate(fx, 4.50, -(HALF_D + WALL_T + 0.12)))
    for fz in (-10.0, -5.0, 0.0, +5.0, +10.0):
        ext_cladding.append(box(0.24, 6.75, 0.16, bevel=0.012).translate(-(HALF_W + WALL_T + 0.12), 4.50, fz))
        if fz != 0.0:  # clear of entrance doorway
            ext_cladding.append(box(0.24, 6.75, 0.16, bevel=0.012).translate(+(HALF_W + WALL_T + 0.12), 4.50, fz))
    scene.add("facade_cladding_nwe", MeshData.combine(ext_cladding), mat_facade_cladding, parent="wall_north_shell", allow_overlap_with=("wall_north_shell", "wall_west_shell", "wall_east_shell", "foundation_plinth"))

    # South exterior cladding & fins prefixed `wall_south_*` so cutaway peels them cleanly!
    south_ext_fins = [
        box(HALL_W + WALL_T * 2.0 + 0.10, 1.05, 0.05, bevel=0.008).translate(0.0, 0.525, +(HALF_D + WALL_T + 0.025)),
        box(HALL_W + WALL_T * 2.0 + 0.14, 0.14, 0.08, bevel=0.008).translate(0.0, 5.38, +(HALF_D + WALL_T + 0.04)),
    ] + [
        box(0.16, 6.75, 0.24, bevel=0.012).translate(fx, 4.50, +(HALF_D + WALL_T + 0.12))
        for fx in (-12.5, -7.5, -2.5, +2.5, +7.5, +12.5)
    ]
    scene.add("wall_south_facade_cladding", MeshData.combine(south_ext_fins), mat_facade_cladding, parent="wall_south_shell", allow_overlap_with=("wall_south_shell", "foundation_plinth"))
    # South exterior architectural crimson accent stripe & arena emblem fascia
    scene.add("wall_south_facade_stripe", box(HALL_W + WALL_T * 2.0 + 0.16, 0.10, 0.05), mat_red_accent, pos=(0.0, 1.12, HALF_D + WALL_T + 0.03), parent="wall_south_facade_cladding")
    scene.add("wall_south_ext_sign", decal_plate(6.20, 0.96, thickness=0.008, facing="+z"), mat_ext_canopy_sign, pos=(0.0, 4.30, HALF_D + WALL_T + 0.04), parent="wall_south_shell")

    # Cantilevered Steel & Glass Main Entrance Canopy over East Doors (X = +15.36..+17.56, Z = -3.10..+1.50, Y = 3.05m)
    cx_can = HALF_W + WALL_T + 1.10
    canopy_frame = MeshData.combine([
        # Outer perimeter fascia beams (width 4.80m in Z, projection 2.20m in X)
        box(2.20, 0.38, 0.12, bevel=0.010).translate(cx_can, 3.08, -3.14),
        box(2.20, 0.38, 0.12, bevel=0.010).translate(cx_can, 3.08, +1.54),
        box(0.14, 0.42, 4.80, bevel=0.012).translate(HALF_W + WALL_T + 2.15, 3.08, -0.80),
        box(0.14, 0.38, 4.68, bevel=0.010).translate(HALF_W + WALL_T + 0.07, 3.08, -0.80),
        # Internal steel ribs
        box(1.94, 0.14, 0.08).translate(cx_can, 3.08, -1.96),
        box(1.94, 0.14, 0.08).translate(cx_can, 3.08, -0.80),
        box(1.94, 0.14, 0.08).translate(cx_can, 3.08, +0.36),
        # Diagonal stainless steel tension tie-rods anchored up to East wall at Y = 4.95m
        strut((HALF_W + WALL_T - 0.02, 4.95, -2.80), (HALF_W + WALL_T + 2.15, 3.27, -2.80), radius=0.018, segments=10),
        strut((HALF_W + WALL_T - 0.02, 4.95, +1.20), (HALF_W + WALL_T + 2.15, 3.27, +1.20), radius=0.018, segments=10),
    ])
    scene.add("east_entrance_canopy", canopy_frame, mat_steel_dark, parent="wall_east_shell", allow_overlap_with=("wall_east_shell", "facade_cladding_nwe"))
    scene.add("east_canopy_glass", box(1.96, 0.03, 4.54), mat_glass_skylight, pos=(cx_can, 3.22, -0.80), parent="east_entrance_canopy", allow_overlap_with=("east_entrance_canopy",))
    scene.add("east_canopy_soffit_led", box(0.12, 0.03, 3.80), mat_led_warm, pos=(cx_can - 0.15, 2.996, -0.80), parent="east_entrance_canopy")
    scene.add("east_canopy_sign", decal_plate(4.56, 0.34, thickness=0.006, facing="+x"), mat_ext_canopy_sign, pos=(HALF_W + WALL_T + 2.226, 3.08, -0.80), parent="east_entrance_canopy")

    # 6. Hardware-Instanced Warm Oak Vertical Acoustic Wall Slats (Y = 2.86 .. 5.36m)
    slat_mesh = box(0.055, 2.50, 0.055, bevel=0.005).ground(0.0)
    slat_xforms: list[np.ndarray] = []
    for sx in np.arange(-14.4, 14.5, 0.28):
        if any(abs(sx - cx) < 0.26 for cx in (-12.5, -7.5, -2.5, 2.5, 7.5, 12.5)):
            continue
        slat_xforms.append(mat4_trs((float(sx), 2.849, -(HALF_D - 0.07)), (0, 0, 0), 1.0))
    for sz in np.arange(-10.4, 10.5, 0.28):
        if -4.5 < sz < 4.5 or any(abs(sz - cz) < 0.26 for cz in (-5.0, 0.0, 5.0)):
            continue
        slat_xforms.append(mat4_trs((-(HALF_W - 0.07), 2.849, float(sz)), (0, 0, 0), 1.0))
    for sz in np.arange(-10.4, 10.5, 0.28):
        if any(abs(sz - cz) < 0.26 for cz in (-5.0, 0.0, 5.0)):
            continue
        slat_xforms.append(mat4_trs((+(HALF_W - 0.07), 2.849, float(sz)), (0, 0, 0), 1.0))
    scene.add_instances("acoustic_oak_slats", [("slat", slat_mesh, mat_oak_slat)], slat_xforms)

    south_slat_xforms = [
        mat4_trs((float(sx), 2.849, +(HALF_D - 0.07)), (0, 0, 0), 1.0)
        for sx in np.arange(-14.4, 14.5, 0.28)
        if not (-3.4 < sx < 3.4 or any(abs(sx - cx) < 0.26 for cx in (-12.5, -7.5, -2.5, 2.5, 7.5, 12.5)))
    ]
    scene.add_instances("wall_south_slats", [("slat", slat_mesh, mat_oak_slat)], south_slat_xforms)

    # 7. Structural Steel H-Columns
    h_profile = Profile2D.polygon([
        (-0.14, -0.16), (+0.14, -0.16), (+0.14, -0.12), (+0.03, -0.12),
        (+0.03, +0.12), (+0.14, +0.12), (+0.14, +0.16), (-0.14, +0.16),
        (-0.14, +0.12), (-0.03, +0.12), (-0.03, -0.12), (-0.14, -0.12),
    ])
    col_mesh = extrude(h_profile, height=EAVE_H - 0.02, bevel=0.004, center_y=False)
    col_base = box(0.40, 0.06, 0.42, bevel=0.006).translate(0.0, 0.03, 0.0)
    col_full = MeshData.combine([col_mesh, col_base])

    truss_xs = (-12.5, -7.5, -2.5, +2.5, +7.5, +12.5)
    north_cols = [mat4_trs((cx, 0.0, -(HALF_D - 0.22)), (0, 0, 0), 1.0) for cx in truss_xs]
    ew_cols = (
        [mat4_trs((-(HALF_W - 0.22), 0.0, cz), (0, 90, 0), 1.0) for cz in (-5.0, 0.0, +5.0)]
        + [mat4_trs((+(HALF_W - 0.22), 0.0, cz), (0, 90, 0), 1.0) for cz in (-5.0, +5.0)]
    )
    scene.add_instances("structural_columns", [("h_col", col_full, mat_steel_dark)], north_cols + ew_cols)
    south_cols = [mat4_trs((cx, 0.0, +(HALF_D - 0.22)), (0, 0, 0), 1.0) for cx in truss_xs]
    scene.add_instances("wall_south_columns", [("h_col", col_full, mat_steel_dark)], south_cols)

    # -------------------------------------------------------------------------
    # D. LAYER 2: 100% WATERTIGHT ROOF TRUSSES, DECK, SKYLIGHT, LIGHTS & HVAC
    # -------------------------------------------------------------------------
    truss_template = build_watertight_roof_truss()
    scene.add_instances(
        "truss_roof_frames",
        [("truss", truss_template, mat_steel_truss)],
        [mat4_trs((cx, 0.0, 0.0), (0, 0, 0), 1.0) for cx in truss_xs],
    )

    purlins: list[MeshData] = []
    for pz in (-9.2, -6.2, -3.2, -1.85, +1.85, +3.2, +6.2, +9.2):
        py = 8.05 + (1.0 - abs(pz) / 10.75) * 1.60 + 0.07
        purlins.append(box(HALL_W + 0.20, 0.11, 0.11, bevel=0.008).translate(0.0, py, pz))
    scene.add("roof_purlins", MeshData.combine(purlins), mat_steel_truss, parent="wall_north_shell", allow_overlap_with=("wall_north_shell", "wall_south_shell", "wall_west_shell", "wall_east_shell"))

    roof_slope_deg = math.degrees(math.atan2(1.60, 10.75))
    half_deck_len = math.hypot(9.85, 1.466)
    z_mid_deck = 6.75
    y_mid_deck = 8.05 + (1.0 - z_mid_deck / 10.75) * 1.60 + 0.24
    roof_north = box(HALL_W + 1.20, 0.20, half_deck_len, bevel=0.02).rotate(-roof_slope_deg, 0.0, 0.0).translate(0.0, y_mid_deck, -z_mid_deck)
    roof_south = box(HALL_W + 1.20, 0.20, half_deck_len, bevel=0.02).rotate(+roof_slope_deg, 0.0, 0.0).translate(0.0, y_mid_deck, +z_mid_deck)
    scene.add("roof_deck_north", roof_north, mat_roof_ext, parent="roof_purlins", allow_overlap_with=("roof_purlins", "wall_north_shell", "wall_west_shell", "wall_east_shell"))
    scene.add("roof_deck_south", roof_south, mat_roof_ext, parent="roof_purlins", allow_overlap_with=("roof_purlins", "wall_south_shell", "wall_west_shell", "wall_east_shell"))

    # Watertight Central Raised Skylight Lantern (trimmed end curbs & inset rafters -> 0 nm!)
    sky_curbs = [
        box(HALL_W + 0.40, 0.48, 0.14).translate(0.0, 9.65, -1.85),
        box(HALL_W + 0.40, 0.48, 0.14).translate(0.0, 9.65, +1.85),
        box(0.14, 0.46, 3.54).translate(-(HALF_W + 0.13), 9.65, 0.0),
        box(0.14, 0.46, 3.54).translate(+(HALF_W + 0.13), 9.65, 0.0),
        box(HALL_W + 0.40, 0.12, 0.12).translate(0.0, 10.22, 0.0),
    ]
    for rx in np.arange(-12.5, 12.6, 2.5):
        sky_curbs.append(box(0.072, 0.082, 1.88).rotate(-16.0, 0.0, 0.0).translate(float(rx), 10.02, -0.96))
        sky_curbs.append(box(0.072, 0.082, 1.88).rotate(+16.0, 0.0, 0.0).translate(float(rx), 10.02, +0.96))
    scene.add("roof_skylight_frame", MeshData.combine(sky_curbs), mat_steel_dark, parent="roof_deck_north", allow_overlap_with=("roof_deck_north", "roof_deck_south", "roof_purlins"))
    sky_glass = [
        box(HALL_W - 0.10, 0.03, 1.96).rotate(-16.0, 0.0, 0.0).translate(0.0, 10.05, -0.94),
        box(HALL_W - 0.10, 0.03, 1.96).rotate(+16.0, 0.0, 0.0).translate(0.0, 10.05, +0.94),
    ]
    scene.add("roof_skylight_glass", MeshData.combine(sky_glass), mat_glass_skylight, parent="roof_skylight_frame", allow_overlap_with=("roof_skylight_frame",))

    gable_shape = wedge(HALL_D + WALL_T * 2.0, RIDGE_H - EAVE_H, WALL_T, top_width=0.12).rotate(0.0, 90.0, 0.0)
    scene.add("roof_gable_west", gable_shape, mat_wall_ext, pos=(-(HALF_W + WALL_T * 0.5), EAVE_H + (RIDGE_H - EAVE_H) * 0.5, 0.0), parent="wall_west_shell", allow_overlap_with=("roof_deck_north", "roof_deck_south", "roof_skylight_frame"))
    scene.add("roof_gable_east", gable_shape, mat_wall_ext, pos=(+(HALF_W + WALL_T * 0.5), EAVE_H + (RIDGE_H - EAVE_H) * 0.5, 0.0), parent="wall_east_shell", allow_overlap_with=("roof_deck_north", "roof_deck_south", "roof_skylight_frame"))

    # Suspended Lighting Rig Bridges reaching up cleanly to roof purlin level (Y = 8.40 -> connected in audit!)
    rig_steel: list[MeshData] = []
    for rz in (-0.80, +6.70):
        rig_steel.append(box(27.0, 0.07, 0.07, bevel=0.005).translate(0.0, 6.18, rz - 0.30))
        rig_steel.append(box(27.0, 0.07, 0.07, bevel=0.005).translate(0.0, 6.18, rz + 0.30))
        y_top_rod = 8.05 + (1.0 - abs(rz) / 10.75) * 1.60 + 0.04
        rod_h = y_top_rod - 6.18
        for tx in truss_xs:
            rig_steel.append(cylinder(0.014, rod_h, segments=8).translate(tx, 6.18 + rod_h * 0.5, rz - 0.30))
            rig_steel.append(cylinder(0.014, rod_h, segments=8).translate(tx, 6.18 + rod_h * 0.5, rz + 0.30))
            rig_steel.append(box(0.045, 0.045, 0.56).translate(tx, 6.18, rz))
    rig_steel.append(box(24.0, 0.06, 0.06).translate(0.0, 6.45, -7.80))
    for tx in truss_xs:
        rig_steel.append(cylinder(0.012, 2.02, segments=8).translate(tx, 7.46, -7.80))
    scene.add("light_rig_frame", MeshData.combine(rig_steel), mat_steel_dark, parent="roof_purlins", allow_overlap_with=("roof_purlins", "roof_deck_north", "roof_deck_south"))

    lum_housing = box(1.75, 0.10, 0.56, bevel=0.014).translate(0.0, 0.05, 0.0)
    lum_diffuser = box(1.62, 0.025, 0.44, bevel=0.004).translate(0.0, -0.004, 0.0)
    lum_xforms = (
        [mat4_trs((lx, 6.06, -0.80), (0, 0, 0), 1.0) for lx in (-12.2, -9.4, -4.4, -1.6, +1.6, +4.4, +9.4, +12.2)]
        + [mat4_trs((lx, 6.06, +6.70), (0, 0, 0), 1.0) for lx in (-11.0, -8.6, -6.2, -3.8, +3.8, +6.2, +8.6, +11.0)]
    )
    scene.add_instances("light_rig_luminaires", [("housing", lum_housing, mat_aluminum), ("led_panel", lum_diffuser, mat_led_sports)], lum_xforms)

    gal_housing = box(1.40, 0.08, 0.36, bevel=0.010).translate(0.0, 0.04, 0.0)
    gal_lens = box(1.30, 0.02, 0.28, bevel=0.003).translate(0.0, -0.003, 0.0)
    scene.add_instances(
        "light_rig_bleachers",
        [("housing", gal_housing, mat_steel_dark), ("led_warm", gal_lens, mat_led_warm)],
        [mat4_trs((lx, 6.36, -7.80), (0, 0, 0), 1.0) for lx in (-10.0, -6.0, -2.0, +2.0, +6.0, +10.0)],
    )

    # 2 Suspended Galvanized Spiral HVAC Ducts with hangers reaching up to roof purlins at Z = ±9.20!
    hvac_parts: list[MeshData] = []
    for dz in (-9.20, +9.20):
        hvac_parts.append(cylinder(0.32, 26.8, segments=22, bevel=0.02).rotate(0.0, 0.0, 90.0).translate(0.0, 6.82, dz))
        for dx in np.arange(-12.0, 12.1, 4.0):
            hvac_parts.append(torus(0.335, 0.020, major_segs=22, minor_segs=8, plane="yz").translate(float(dx), 6.82, dz))
            hvac_parts.append(box(0.04, 1.30, 0.04).translate(float(dx), 7.72, dz))
    scene.add("roof_hvac_ducts", MeshData.combine(hvac_parts), mat_galv_duct, parent="roof_purlins", allow_overlap_with=("roof_purlins", "roof_deck_north", "roof_deck_south"))

    # -------------------------------------------------------------------------
    # E. LAYER 2 & 3: NORTH 5-TIER SPECTATOR BLEACHERS, AISLES & 131 SEATS
    # -------------------------------------------------------------------------
    tier_defs = [
        (-6.65, -5.80, 0.45),
        (-7.55, -6.65, 0.90),
        (-8.45, -7.55, 1.35),
        (-9.35, -8.45, 1.80),
        (-10.75, -9.35, 2.25),
    ]
    bleacher_blocks = [
        box(24.0, h, z1 - z0, bevel=0.006).translate(0.0, h * 0.5, (z0 + z1) * 0.5)
        for z0, z1, h in tier_defs
    ]
    bleacher_solid = csg_union(bleacher_blocks[0], *bleacher_blocks[1:])
    scene.add("bleacher_structure", bleacher_solid, mat_bleacher_conc, parent="hall_oak_floor")

    aisle_xs = (-8.0, 0.0, +8.0)
    step_blocks: list[MeshData] = []
    nosing_bars: list[MeshData] = []
    for ax in aisle_xs:
        step_blocks.append(box(1.16, 0.225, 0.38, bevel=0.004).translate(ax, 0.1125, -5.61))
        nosing_bars.append(box(1.16, 0.016, 0.055, bevel=0.002).translate(ax, 0.233, -5.44))
        nosing_bars.append(box(1.16, 0.016, 0.055, bevel=0.002).translate(ax, 0.458, -5.82))
        for idx in range(4):
            z_front = tier_defs[idx + 1][1]
            y_lo, y_hi = tier_defs[idx][2], tier_defs[idx + 1][2]
            y_mid = (y_lo + y_hi) * 0.5
            step_blocks.append(box(1.16, y_mid - y_lo, 0.42, bevel=0.004).translate(ax, (y_lo + y_mid) * 0.5, z_front + 0.21))
            nosing_bars.append(box(1.16, 0.016, 0.055, bevel=0.002).translate(ax, y_mid + 0.008, z_front + 0.39))
            nosing_bars.append(box(1.16, 0.016, 0.055, bevel=0.002).translate(ax, y_hi + 0.008, z_front - 0.03))
    scene.add("bleacher_stair_steps", MeshData.combine(step_blocks), mat_steel_dark, parent="bleacher_structure", allow_overlap_with=("bleacher_structure", "hall_oak_floor"))
    scene.add("bleacher_step_nosings", MeshData.combine(nosing_bars), mat_yellow_safety, parent="bleacher_stair_steps", allow_overlap_with=("bleacher_structure", "bleacher_stair_steps"))

    rail_spans = [(-11.90, -8.65), (-7.35, -0.65), (+0.65, +7.35), (+8.65, +11.90)]
    rail_metal: list[MeshData] = []
    rail_glass: list[MeshData] = []
    ry0, rz_guard = 0.45, -5.86
    for x0, x1 in rail_spans:
        span_len, xc = x1 - x0, (x0 + x1) * 0.5
        rail_metal.append(cylinder(0.024, span_len + 0.04, segments=14).rotate(0.0, 0.0, 90.0).translate(xc, ry0 + 0.96, rz_guard))
        rail_metal.append(box(span_len, 0.045, 0.045, bevel=0.004).translate(xc, ry0 + 0.08, rz_guard))
        rail_glass.append(box(span_len - 0.08, 0.80, 0.018).translate(xc, ry0 + 0.50, rz_guard))
        n_posts = max(2, int(round(span_len / 1.75)) + 1)
        for px in np.linspace(x0, x1, n_posts):
            rail_metal.append(cylinder(0.020, 0.96, segments=12).translate(float(px), ry0 + 0.48, rz_guard))
    for sx in (-1.0, 1.0):
        px = sx * 11.94
        rail_metal.append(strut((px, 1.41, -5.86), (px, 3.21, -10.65), radius=0.022, segments=10))
        for z0, z1, th in tier_defs:
            rail_metal.append(cylinder(0.018, 0.96, segments=10).translate(px, th + 0.48, (z0 + z1) * 0.5))
    scene.add("bleacher_rail_metal", MeshData.combine(rail_metal), mat_aluminum, parent="bleacher_structure", allow_overlap_with=("bleacher_structure",))
    scene.add("bleacher_rail_glass", MeshData.combine(rail_glass), mat_glass_clear, parent="bleacher_rail_metal", allow_overlap_with=("bleacher_rail_metal",))

    # Contoured Stadium Seats in Championship Navy/Crimson/White Mosaic!
    seat_template = stadium_seat_mesh(width=0.44, depth=0.42, height=0.52)
    seat_xforms: list[np.ndarray] = []
    seat_colors: list[tuple[float, float, float, float]] = []
    c_navy = (0.10, 0.20, 0.42, 1.0)
    c_crimson = (0.78, 0.14, 0.19, 1.0)
    c_white = (0.92, 0.93, 0.95, 1.0)
    for row_idx in range(1, 5):
        z0, z1, ty = tier_defs[row_idx]
        sz = (z0 + z1) * 0.5 - 0.08 if row_idx < 4 else -9.85
        for sx in np.arange(-11.45, 11.46, 0.54):
            if any(abs(sx - ax) < 0.85 for ax in aisle_xs):
                continue
            if row_idx == 4 and abs(sx) < 2.25:
                continue
            seat_xforms.append(mat4_trs((float(sx), ty, sz), (0.0, 0.0, 0.0), 1.0))
            if abs(sx) < 4.5 and row_idx in (2, 3):
                seat_colors.append(c_crimson)
            elif row_idx == 1 and abs(sx) < 7.0:
                seat_colors.append(c_white if int(round(sx * 2)) % 3 == 0 else c_navy)
            else:
                seat_colors.append(c_navy)
    scene.add_instances("bleacher_seats", [("seat", seat_template, mat_seat_white_tint)], seat_xforms, colors=seat_colors)

    # Top-Row Broadcast Commentary Desk (Tier 4, Y = 2.25)
    ty4 = 2.25
    comm_desk = MeshData.combine([
        box(3.40, 0.05, 0.72, bevel=0.008).translate(0.0, ty4 + 0.75, -10.05),
        box(3.22, 0.725, 0.05, bevel=0.006).translate(0.0, ty4 + 0.3625, -9.72),
        box(0.05, 0.725, 0.66, bevel=0.005).translate(-1.64, ty4 + 0.3625, -10.05),
        box(0.05, 0.725, 0.66, bevel=0.005).translate(+1.64, ty4 + 0.3625, -10.05),
    ])
    scene.add("commentary_desk", comm_desk, mat_walnut, parent="bleacher_structure", allow_overlap_with=("bleacher_structure",))
    mon_frames: list[MeshData] = []
    mon_screens: list[MeshData] = []
    for mx in (-0.72, +0.72):
        mon_frames.append(box(0.56, 0.34, 0.035, bevel=0.006).translate(mx, ty4 + 1.00, -9.96))
        mon_frames.append(box(0.10, 0.09, 0.05).translate(mx, ty4 + 0.81, -9.96))
        mon_frames.append(box(0.24, 0.018, 0.16, bevel=0.003).translate(mx, ty4 + 0.784, -9.96))
        mon_screens.append(decal_plate(0.51, 0.29, thickness=0.003, facing="-z").translate(mx, ty4 + 1.00, -9.98))
        mic_curve = Curve3D.bezier([(mx + 0.34, ty4 + 0.775, -9.90), (mx + 0.34, ty4 + 0.96, -9.92), (mx + 0.30, ty4 + 1.02, -10.08)], samples=14)
        mon_frames.append(tube_along_curve(mic_curve, radius=0.005, segments=8))
        mon_frames.append(capsule(0.016, 0.045, segments=12).rotate(60.0, 0.0, 0.0).translate(mx + 0.30, ty4 + 1.02, -10.09))
    scene.add("commentary_monitors", MeshData.combine(mon_frames), mat_steel_dark, parent="commentary_desk", allow_overlap_with=("commentary_desk",))
    scene.add("commentary_screens", MeshData.combine(mon_screens), mat_comm_screen, parent="commentary_monitors", allow_overlap_with=("commentary_monitors",))

    # -------------------------------------------------------------------------
    # F. LAYER 3: 4 REGULATION ITTF TABLES, PADDLES (UPRIGHT WALL RACK!), BALLS
    # -------------------------------------------------------------------------
    pro_table_pieces = build_pro_table_pieces(
        mat_tt_surface, mat_tt_apron, mat_tt_edge, mat_steel_dark, mat_chrome,
        mat_brass, mat_red_accent, mat_rubber_dark, mat_net_mesh, mat_white_matte,
    )
    scene.add_instances(
        "tt_tables",
        pro_table_pieces,
        [
            mat4_trs((0.0, COURT_MAT_H, -0.80), (0.0, 0.0, 0.0), 1.0),
            mat4_trs((-7.40, COURT_MAT_H, +6.70), (0.0, 0.0, 0.0), 1.0),
            mat4_trs((+7.40, COURT_MAT_H, +6.70), (0.0, 0.0, 0.0), 1.0),
            mat4_trs((-10.80, COURT_MAT_H, -0.80), (0.0, 90.0, 0.0), 1.0),
        ],
    )

    paddle_pieces = build_paddle_pieces(mat_ash_blade, mat_walnut, mat_rubber_red, mat_rubber_black, mat_white_matte)
    table_top_y = COURT_MAT_H + TT_H
    paddle_xforms = [
        # Show Court 1 hero paddles resting on tabletop ends
        mat4_trs((-1.02, table_top_y, -0.42), (0.0, 28.0, 0.0), 1.0),
        mat4_trs((+1.04, table_top_y, -1.16), (0.0, 205.0, 0.0), 1.0),
        # Court 2 & Court 3 tabletop paddles
        mat4_trs((-8.35, table_top_y, +6.38), (0.0, 18.0, 0.0), 1.0),
        mat4_trs((-6.45, table_top_y, +7.02), (0.0, 195.0, 0.0), 1.0),
        mat4_trs((+6.45, table_top_y, +6.42), (0.0, 32.0, 0.0), 1.0),
        mat4_trs((+8.38, table_top_y, +6.98), (0.0, 212.0, 0.0), 1.0),
        # Court 4 coaching paddle
        mat4_trs((-10.52, table_top_y, +0.28), (0.0, -70.0, 0.0), 1.0),
    ]
    # 8 UPRIGHT wall-rack paddles on East Wall (rot=(0, 0, +90) puts blade UP +Y, handle DOWN -Y, red rubber facing -X into hall!)
    for k in range(8):
        pz = -4.60 + k * 0.195
        if k % 2 == 0:
            paddle_xforms.append(mat4_trs((HALF_W - 0.105, 1.56, pz), (0.0, 0.0, +90.0), 1.0))
        else:
            # Alternating black rubber face facing -X into hall!
            paddle_xforms.append(mat4_trs((HALF_W - 0.125, 1.56, pz), (180.0, 0.0, +90.0), 1.0))
    scene.add_instances("tt_paddles", paddle_pieces, paddle_xforms)

    ball_mesh = sphere(0.020, subdivisions=3).ground(0.0)
    scene.add_instances(
        "tt_match_balls",
        [("ball", ball_mesh, mat_ball_white)],
        [
            mat4_trs((-0.62, table_top_y, -0.68), (0, 0, 0), 1.0),
            mat4_trs((-0.92, table_top_y, -0.60), (0, 0, 0), 1.0),
            mat4_trs((+0.78, table_top_y, -0.94), (0, 0, 0), 1.0),
            mat4_trs((-7.80, table_top_y, +6.62), (0, 0, 0), 1.0),
            mat4_trs((+7.10, table_top_y, +6.84), (0, 0, 0), 1.0),
            mat4_trs((-10.80, table_top_y, -0.25), (0, 0, 0), 1.0),
        ],
    )

    # -------------------------------------------------------------------------
    # G. LAYER 3: GLOWING SHOW COURT LED BOARDS & BRANDED SURROUND BARRIERS
    # -------------------------------------------------------------------------
    led_pieces = build_led_barrier_pieces(mat_led_banner, mat_steel_dark, width=2.20, height=0.72)
    led_xforms = (
        [mat4_trs((lx, COURT_MAT_H, -3.95), (0.0, 0.0, 0.0), 1.0) for lx in (-4.60, -2.30, 0.0, +2.30, +4.60)]
        + [mat4_trs((lx, COURT_MAT_H, +2.35), (0.0, 0.0, 0.0), 1.0) for lx in (-2.30, 0.0, +2.30)]
        + [mat4_trs((-6.15, COURT_MAT_H, lz), (0.0, 90.0, 0.0), 1.0) for lz in (-2.05, +0.45)]
        + [mat4_trs((+6.15, COURT_MAT_H, lz), (0.0, 90.0, 0.0), 1.0) for lz in (-2.05, +0.45)]
    )
    scene.add_instances("show_court_led_boards", led_pieces, led_xforms)

    barrier_pieces = build_surround_barrier_pieces(mat_surround_banner, mat_steel_dark, mat_navy_fabric, width=2.30, height=0.74)
    bar_xforms: list[np.ndarray] = []
    for cx in (-7.40, +7.40):
        for dx in (-4.65, -2.32, +2.32, +4.65):
            bar_xforms.append(mat4_trs((cx + dx, COURT_MAT_H, +3.72), (0.0, 0.0, 0.0), 1.0))
            bar_xforms.append(mat4_trs((cx + dx, COURT_MAT_H, +9.68), (0.0, 0.0, 0.0), 1.0))
        for sz in (+5.45, +7.95):
            bar_xforms.append(mat4_trs((cx - 6.02, COURT_MAT_H, sz), (0.0, 90.0, 0.0), 1.0))
            bar_xforms.append(mat4_trs((cx + 6.02, COURT_MAT_H, sz), (0.0, 90.0, 0.0), 1.0))
    for lx in (-12.00, -9.60):
        bar_xforms.append(mat4_trs((lx, COURT_MAT_H, -3.92), (0.0, 0.0, 0.0), 1.0))
        bar_xforms.append(mat4_trs((lx, COURT_MAT_H, +2.32), (0.0, 0.0, 0.0), 1.0))
    for lz in (-2.05, +0.45):
        bar_xforms.append(mat4_trs((-7.56, COURT_MAT_H, lz), (0.0, 90.0, 0.0), 1.0))
    scene.add_instances("court_surround_barriers", barrier_pieces, bar_xforms)

    # -------------------------------------------------------------------------
    # H. LAYER 3: UMPIRE STATIONS, BENCHES, TROLLEYS, ROBOT BAY & CAMERAS
    # -------------------------------------------------------------------------
    ump_c1 = build_umpire_station_pieces(mat_walnut, mat_steel_dark, mat_chrome, mat_navy_fabric, mat_flip_c1, mat_navy_fabric, mat_towel_badge, mat_white_matte, mat_red_accent)
    scene.add_instances("umpire_station_show", ump_c1, [mat4_trs((0.0, COURT_MAT_H, +1.48), (0.0, 0.0, 0.0), 1.0)])
    ump_c2 = build_umpire_station_pieces(mat_walnut, mat_steel_dark, mat_chrome, mat_navy_fabric, mat_flip_c2, mat_navy_fabric, mat_towel_badge, mat_white_matte, mat_red_accent)
    scene.add_instances("umpire_station_c2", ump_c2, [mat4_trs((-7.40, COURT_MAT_H, +8.86), (0.0, 0.0, 0.0), 1.0)])
    ump_c3 = build_umpire_station_pieces(mat_walnut, mat_steel_dark, mat_chrome, mat_navy_fabric, mat_flip_c3, mat_navy_fabric, mat_towel_badge, mat_white_matte, mat_red_accent)
    scene.add_instances("umpire_station_c3", ump_c3, [mat4_trs((+7.40, COURT_MAT_H, +8.86), (0.0, 0.0, 0.0), 1.0)])

    bench_pieces = build_player_bench_pieces(mat_oak_slat, mat_steel_dark, mat_bottle_blue, mat_white_matte)
    scene.add_instances(
        "player_benches",
        bench_pieces,
        [
            mat4_trs((-3.40, COURT_MAT_H, +1.66), (0.0, 0.0, 0.0), 1.0),
            mat4_trs((+3.40, COURT_MAT_H, +1.66), (0.0, 0.0, 0.0), 1.0),
            mat4_trs((-10.80, COURT_MAT_H, +9.02), (0.0, 0.0, 0.0), 1.0),
            mat4_trs((-4.00, COURT_MAT_H, +9.02), (0.0, 0.0, 0.0), 1.0),
            mat4_trs((+4.00, COURT_MAT_H, +9.02), (0.0, 0.0, 0.0), 1.0),
            mat4_trs((+10.80, COURT_MAT_H, +9.02), (0.0, 0.0, 0.0), 1.0),
            mat4_trs((+9.30, 0.0, +1.55), (0.0, 0.0, 0.0), 1.0),
            mat4_trs((+11.50, 0.0, +1.55), (0.0, 0.0, 0.0), 1.0),
        ],
    )

    trolley_pieces = build_ball_trolley_pieces(mat_chrome, mat_navy_fabric, mat_ball_white, mat_ball_orange)
    scene.add_instances(
        "ball_trolleys",
        trolley_pieces,
        [
            mat4_trs((-9.25, COURT_MAT_H, +0.95), (0.0, 0.0, 0.0), 1.0),
            mat4_trs((-12.40, COURT_MAT_H, +4.45), (0.0, 40.0, 0.0), 1.0),
            mat4_trs((+12.40, COURT_MAT_H, +4.45), (0.0, -35.0, 0.0), 1.0),
        ],
    )

    # High-Tech Serving Robot & U-Shaped Catch Net Station on Court 4 (also featured in HD Catalog!)
    robot_station_pieces = build_robot_catch_station_pieces(
        mat_white_matte, mat_red_accent, mat_chrome, mat_steel_dark,
        mat_navy_fabric, mat_glass_clear, mat_ball_orange, mat_status_green,
    )
    scene.add_instances(
        "court4_robot_station",
        robot_station_pieces,
        [mat4_trs((-10.80, COURT_MAT_H, -2.18), (0.0, 0.0, 0.0), 1.0)],
    )

    # Coach Tactical Mobile Whiteboard in Court 4
    wb_x, wb_z = -13.45, -0.80
    wb_stand = MeshData.combine([
        box(0.56, 0.04, 0.04, bevel=0.004).translate(wb_x, COURT_MAT_H + 0.05, wb_z - 0.68),
        box(0.56, 0.04, 0.04, bevel=0.004).translate(wb_x, COURT_MAT_H + 0.05, wb_z + 0.68),
        cylinder(0.024, 0.03, segments=12).rotate(90.0, 0.0, 0.0).translate(wb_x - 0.24, COURT_MAT_H + 0.024, wb_z - 0.68),
        cylinder(0.024, 0.03, segments=12).rotate(90.0, 0.0, 0.0).translate(wb_x + 0.24, COURT_MAT_H + 0.024, wb_z - 0.68),
        cylinder(0.024, 0.03, segments=12).rotate(90.0, 0.0, 0.0).translate(wb_x - 0.24, COURT_MAT_H + 0.024, wb_z + 0.68),
        cylinder(0.024, 0.03, segments=12).rotate(90.0, 0.0, 0.0).translate(wb_x + 0.24, COURT_MAT_H + 0.024, wb_z + 0.68),
        cylinder(0.018, 1.72, segments=12).translate(wb_x, COURT_MAT_H + 0.92, wb_z - 0.68),
        cylinder(0.018, 1.72, segments=12).translate(wb_x, COURT_MAT_H + 0.92, wb_z + 0.68),
        box(0.045, 0.96, 1.38, bevel=0.006).translate(wb_x, COURT_MAT_H + 1.36, wb_z),
        box(0.09, 0.022, 1.30, bevel=0.003).translate(wb_x + 0.055, COURT_MAT_H + 0.88, wb_z),
    ])
    scene.add("coach_whiteboard_frame", wb_stand, mat_aluminum, parent="court4_coach_mat")
    scene.add(
        "coach_whiteboard_face",
        decal_plate(1.30, 0.88, thickness=0.003, facing="+x"),
        mat_whiteboard,
        pos=(wb_x + 0.025, COURT_MAT_H + 1.36, wb_z),
        parent="coach_whiteboard_frame",
        allow_overlap_with=("coach_whiteboard_frame",),
    )

    cam_pieces = build_broadcast_camera_pieces(mat_steel_dark, mat_rubber_dark, mat_chrome, mat_glass_clear, mat_tally_red)
    scene.add_instances(
        "broadcast_cameras",
        cam_pieces,
        [
            mat4_trs((-4.75, COURT_MAT_H, -2.85), (0.0, 62.0, 0.0), 1.0),
            mat4_trs((+4.75, COURT_MAT_H, -2.85), (0.0, -62.0, 0.0), 1.0),
        ],
    )

    # -------------------------------------------------------------------------
    # I. LAYER 3: EAST RECEPTION FOYER, TROPHY CASE, POTTED FICUS & WALL RACK
    # -------------------------------------------------------------------------
    rec_x, rec_z = +9.45, -3.15
    rec_base = box(2.50, 1.00, 0.72, bevel=0.015).translate(rec_x, 0.50, rec_z)
    rec_top = box(2.64, 0.06, 0.84, bevel=0.012).translate(rec_x, 1.03, rec_z)
    rec_slats = [box(0.06, 0.84, 0.03, bevel=0.004).translate(rec_x + dx, 0.50, rec_z + 0.37) for dx in np.arange(-1.12, 1.13, 0.16)]
    scene.add("reception_counter_base", rec_base, mat_steel_dark, parent="hall_oak_floor")
    scene.add("reception_counter_top", MeshData.combine([rec_top] + rec_slats), mat_oak_slat, parent="reception_counter_base", allow_overlap_with=("reception_counter_base",))
    scene.add(
        "reception_front_plaque",
        decal_plate(1.56, 0.34, thickness=0.006, facing="+z"),
        mat_rec_plaque,
        pos=(rec_x, 0.64, rec_z + 0.392),
        parent="reception_counter_top",
        allow_overlap_with=("reception_counter_top",),
    )
    # Reception desk monitor + warm architectural brass desk lamp
    rec_mon = MeshData.combine([
        box(0.50, 0.30, 0.03, bevel=0.005).translate(rec_x - 0.52, 1.28, rec_z - 0.08),
        box(0.08, 0.12, 0.04).translate(rec_x - 0.52, 1.12, rec_z - 0.08),
        box(0.20, 0.015, 0.14).translate(rec_x - 0.52, 1.068, rec_z - 0.08),
    ])
    scene.add("reception_monitor", rec_mon, mat_steel_dark, parent="reception_counter_top", allow_overlap_with=("reception_counter_top",))
    scene.add("reception_monitor_screen", decal_plate(0.46, 0.26, thickness=0.003, facing="-z"), mat_comm_screen, pos=(rec_x - 0.52, 1.28, rec_z - 0.098), parent="reception_monitor", allow_overlap_with=("reception_monitor",))
    # Brass desk lamp on right end of reception counter
    lamp_body = MeshData.combine([
        cylinder(0.085, 0.022, segments=20, bevel=0.004).translate(rec_x + 0.85, 1.071, rec_z + 0.05),
        cylinder(0.012, 0.34, segments=12).translate(rec_x + 0.85, 1.24, rec_z + 0.05),
        cylinder(0.11, 0.12, radius_top=0.055, segments=20, bevel=0.005).translate(rec_x + 0.85, 1.43, rec_z + 0.05),
    ])
    scene.add("reception_desk_lamp", lamp_body, mat_brass, parent="reception_counter_top", allow_overlap_with=("reception_counter_top",))
    scene.add("reception_lamp_glow", sphere(0.042, subdivisions=2), mat_led_warm, pos=(rec_x + 0.85, 1.38, rec_z + 0.05), parent="reception_desk_lamp", allow_overlap_with=("reception_desk_lamp",))

    # Potted Architectural Ficus Trees flanking the Lobby (between reception & trophy case + by lounge)
    ficus_pieces = build_potted_ficus_pieces(mat_facade_cladding, mat_soil, mat_bark_trunk, mat_foliage_ficus)
    scene.add_instances(
        "lobby_potted_trees",
        ficus_pieces,
        [
            mat4_trs((+11.25, 0.0, -3.35), (0.0, 25.0, 0.0), 1.0),
            mat4_trs((+13.90, 0.0, +0.20), (0.0, -40.0, 0.0), 0.92),
        ],
    )

    # Illuminated Glass Trophy Showcase Cabinet at (X = +13.00, Z = -3.65), facing +Z!
    tr_x, tr_z = +13.00, -3.65
    cab_base = box(2.10, 0.56, 0.58, bevel=0.012).translate(tr_x, 0.28, tr_z)
    cab_crown = box(2.14, 0.14, 0.62, bevel=0.012).translate(tr_x, 2.13, tr_z)
    cab_back = box(2.06, 1.49, 0.04).translate(tr_x, 1.31, tr_z - 0.26)
    cab_posts = [
        box(0.048, 1.49, 0.048).translate(tr_x - 1.01, 1.31, tr_z + 0.25),
        box(0.048, 1.49, 0.048).translate(tr_x + 1.01, 1.31, tr_z + 0.25),
        box(0.048, 1.49, 0.048).translate(tr_x - 1.01, 1.31, tr_z - 0.25),
        box(0.048, 1.49, 0.048).translate(tr_x + 1.01, 1.31, tr_z - 0.25),
    ]
    scene.add("trophy_cabinet_wood", MeshData.combine([cab_base, cab_crown, cab_back] + cab_posts), mat_walnut, parent="hall_oak_floor")
    scene.add("trophy_cabinet_light", box(1.86, 0.025, 0.08), mat_led_warm, pos=(tr_x, 2.045, tr_z), parent="trophy_cabinet_wood", allow_overlap_with=("trophy_cabinet_wood",))
    tr_glass = [
        box(1.96, 0.016, 0.46).translate(tr_x, 1.06, tr_z),
        box(1.96, 0.016, 0.46).translate(tr_x, 1.56, tr_z),
        box(1.96, 1.48, 0.014).translate(tr_x, 1.31, tr_z + 0.265),
        box(0.014, 1.48, 0.48).translate(tr_x - 1.01, 1.31, tr_z),
        box(0.014, 1.48, 0.48).translate(tr_x + 1.01, 1.31, tr_z),
    ]
    scene.add("trophy_cabinet_glass", MeshData.combine(tr_glass), mat_glass_clear, parent="trophy_cabinet_wood", allow_overlap_with=("trophy_cabinet_wood",))
    trophy_plinths: list[MeshData] = []
    trophy_gold_cups: list[MeshData] = []
    trophy_silver_cups: list[MeshData] = []
    for tx, ty, tz, sc, is_gold in [
        (tr_x, 1.568, tr_z, 1.22, True),
        (tr_x - 0.58, 1.568, tr_z, 0.94, False),
        (tr_x + 0.58, 1.568, tr_z, 0.94, False),
        (tr_x - 0.44, 1.068, tr_z, 1.02, True),
        (tr_x + 0.44, 1.068, tr_z, 1.02, False),
    ]:
        parts = build_trophy_cup(sc, mat_gold if is_gold else mat_chrome, mat_marble)
        trophy_plinths.append(parts[0][1].translate(tx, ty, tz))
        (trophy_gold_cups if is_gold else trophy_silver_cups).append(parts[1][1].translate(tx, ty, tz))
    # 3 tilted golden award plaques on bottom shelf (Y = 0.56..0.82)
    for px in (-0.56, 0.0, +0.56):
        trophy_plinths.append(box(0.24, 0.30, 0.025, bevel=0.004).rotate(-16.0, 0.0, 0.0).translate(tr_x + px, 0.71, tr_z))
        trophy_gold_cups.append(box(0.18, 0.22, 0.010, bevel=0.002).rotate(-16.0, 0.0, 0.0).translate(tr_x + px, 0.71, tr_z + 0.016))
    scene.add("trophy_plinths", MeshData.combine(trophy_plinths), mat_marble, parent="trophy_cabinet_glass", allow_overlap_with=("trophy_cabinet_glass", "trophy_cabinet_wood"))
    scene.add("trophy_cups_gold", MeshData.combine(trophy_gold_cups), mat_gold, parent="trophy_plinths", allow_overlap_with=("trophy_plinths", "trophy_cabinet_glass"))
    scene.add("trophy_cups_silver", MeshData.combine(trophy_silver_cups), mat_chrome, parent="trophy_plinths", allow_overlap_with=("trophy_plinths", "trophy_cabinet_glass"))

    # Wall-Mounted Oak Paddle Rack on East Wall (shifted cleanly North of sidelight: Z = -4.75..-3.10!)
    rack_z = -3.92
    rack_pegs = [
        box(0.08, 0.024, 0.024, bevel=0.003).translate(HALF_W - 0.11, 1.48, -4.60 + k * 0.195 - 0.036)
        for k in range(8)
    ] + [
        box(0.08, 0.024, 0.024, bevel=0.003).translate(HALF_W - 0.11, 1.48, -4.60 + k * 0.195 + 0.036)
        for k in range(8)
    ]
    scene.add(
        "east_paddle_rack",
        MeshData.combine([box(0.045, 0.34, 1.78, bevel=0.008).translate(HALF_W - 0.062, 1.54, rack_z)] + rack_pegs),
        mat_oak_slat,
        parent="wall_east_dado",
        allow_overlap_with=("wall_east_dado",),
    )

    # Tournament Knockout Bracket Board on East Wall South of Sidelight (Z = +2.35, clear of everything!)
    scene.add("east_bracket_frame", box(0.05, 1.24, 1.94, bevel=0.008), mat_aluminum, pos=(HALF_W - 0.065, 1.68, +2.35), parent="wall_east_dado", allow_overlap_with=("wall_east_dado",))
    scene.add("east_bracket_face", decal_plate(1.84, 1.14, thickness=0.003, facing="-x"), mat_bracket, pos=(HALF_W - 0.092, 1.68, +2.35), parent="east_bracket_frame", allow_overlap_with=("east_bracket_frame",))

    # Water Dispenser Cooler in Reception Lounge (X = +13.65, Z = +1.85)
    wc_x, wc_z = +13.65, +1.85
    scene.add(
        "water_cooler_body",
        MeshData.combine([
            box(0.36, 0.96, 0.36, bevel=0.015).translate(wc_x, 0.48, wc_z),
            box(0.28, 0.04, 0.08, bevel=0.004).translate(wc_x, 0.66, wc_z - 0.19),
        ]),
        mat_white_matte,
        parent="hall_oak_floor",
    )
    jug_prof = [(0.000, 0.000), (0.042, 0.000), (0.042, 0.05), (0.135, 0.11), (0.140, 0.34), (0.125, 0.40), (0.000, 0.40)]
    scene.add("water_cooler_jug", revolve(jug_prof, segments=20).translate(wc_x, 0.955, wc_z), mat_bottle_blue, parent="water_cooler_body", allow_overlap_with=("water_cooler_body",))

    # -------------------------------------------------------------------------
    # J. LAYER 4: HD SOUTH SCOREBOARD, WEST MURAL, NORTH PENNANTS, CLOCK & EXITS
    # -------------------------------------------------------------------------
    scene.add(
        "wall_south_scoreboard_frame",
        MeshData.combine([
            box(6.24, 2.74, 0.16, bevel=0.020).translate(0.0, 4.30, HALF_D - 0.14),
            box(0.14, 0.14, 0.12).translate(-2.60, 5.20, HALF_D - 0.06),
            box(0.14, 0.14, 0.12).translate(+2.60, 5.20, HALF_D - 0.06),
            box(0.14, 0.14, 0.12).translate(-2.60, 3.40, HALF_D - 0.06),
            box(0.14, 0.14, 0.12).translate(+2.60, 3.40, HALF_D - 0.06),
        ]),
        mat_steel_dark,
        parent="wall_south_shell",
        allow_overlap_with=("wall_south_shell", "wall_south_felt"),
    )
    scene.add(
        "wall_south_scoreboard_screen",
        decal_plate(5.96, 2.48, thickness=0.004, facing="-z"),
        mat_scoreboard,
        pos=(0.0, 4.30, HALF_D - 0.223),
        parent="wall_south_scoreboard_frame",
        allow_overlap_with=("wall_south_scoreboard_frame",),
    )

    scene.add("west_mural_frame", box(0.08, 2.34, 8.20, bevel=0.015), mat_steel_dark, pos=(-(HALF_W - 0.08), 4.08, 0.0), parent="wall_west_felt", allow_overlap_with=("wall_west_felt",))
    scene.add("west_mural_graphic", decal_plate(8.00, 2.16, thickness=0.004, facing="+x"), mat_west_mural, pos=(-(HALF_W - 0.123), 4.08, 0.0), parent="west_mural_frame", allow_overlap_with=("west_mural_frame",))

    # North Wall Architectural Arena Clock (left, X = -10.0) & Symmetrical Arena Climate Status Board (right, X = +10.0)
    scene.add(
        "north_wall_clock_bezel",
        box(1.06, 1.06, 0.10, bevel=0.028),
        mat_steel_dark,
        pos=(-10.0, 6.20, -(HALF_D - 0.08)),
        parent="wall_north_acoustic",
        allow_overlap_with=("wall_north_acoustic",),
    )
    scene.add(
        "north_wall_clock_face",
        decal_plate(0.96, 0.96, thickness=0.004, facing="+z"),
        mat_clock_face,
        pos=(-10.0, 6.20, -(HALF_D - 0.132)),
        parent="north_wall_clock_bezel",
        allow_overlap_with=("north_wall_clock_bezel",),
    )
    scene.add(
        "north_climate_bezel",
        box(1.06, 1.06, 0.10, bevel=0.028),
        mat_steel_dark,
        pos=(+10.0, 6.20, -(HALF_D - 0.08)),
        parent="wall_north_acoustic",
        allow_overlap_with=("wall_north_acoustic",),
    )
    scene.add(
        "north_climate_face",
        decal_plate(0.96, 0.96, thickness=0.004, facing="+z"),
        mat_climate_face,
        pos=(+10.0, 6.20, -(HALF_D - 0.132)),
        parent="north_climate_bezel",
        allow_overlap_with=("north_climate_bezel",),
    )

    # 3 Championship Banner Pennants hung along upper North Wall (X = -5.0, 0.0, +5.0, Y = 6.25m)
    pennant_specs = [
        (-5.0, "2024", "PRO OPEN", (0.14, 0.36, 0.72), "pennant_2024"),
        (0.0, "2025", "WORLD CUP", (0.80, 0.14, 0.18), "pennant_2025"),
        (+5.0, "2026", "GRAND SMASH", (0.14, 0.36, 0.72), "pennant_2026"),
    ]
    for px, yr, ttl, acc, pkey in pennant_specs:
        pmat = make_pennant_mat(yr, ttl, acc, pkey)
        rod = cylinder(0.018, 1.24, segments=12).rotate(0.0, 0.0, 90.0).translate(px, 7.12, -(HALF_D - 0.12))
        brackets = [cylinder(0.010, 0.09, segments=10).rotate(90.0, 0.0, 0.0).translate(px + bx, 7.12, -(HALF_D - 0.075)) for bx in (-0.57, 0.57)]
        scene.add(f"{pkey}_rod", MeshData.combine([rod, *brackets]), mat_brass, parent="wall_north_acoustic", allow_overlap_with=("wall_north_acoustic",))
        scene.add(
            f"{pkey}_banner",
            decal_plate(1.08, 1.76, thickness=0.006, facing="+z"),
            pmat,
            pos=(px, 6.23, -(HALF_D - 0.11)),
            parent=f"{pkey}_rod",
            allow_overlap_with=(f"{pkey}_rod", "wall_north_acoustic"),
        )

    # Illuminated Green Safety EXIT Signs above East Main Entrance & West Emergency Door
    scene.add("east_exit_housing", box(0.08, 0.28, 0.56, bevel=0.008), mat_aluminum, pos=(HALF_W - 0.06, 2.94, -0.80), parent="wall_east_felt", allow_overlap_with=("wall_east_felt",))
    scene.add("east_exit_face", decal_plate(0.50, 0.22, thickness=0.003, facing="-x"), mat_exit_glow, pos=(HALF_W - 0.103, 2.94, -0.80), parent="east_exit_housing", allow_overlap_with=("east_exit_housing",))
    scene.add("west_exit_housing", box(0.08, 0.28, 0.56, bevel=0.008), mat_aluminum, pos=(-(HALF_W - 0.06), 2.66, +3.00), parent="wall_west_dado", allow_overlap_with=("wall_west_dado",))
    scene.add("west_exit_face", decal_plate(0.50, 0.22, thickness=0.003, facing="+x"), mat_exit_glow, pos=(-(HALF_W - 0.103), 2.66, +3.00), parent="west_exit_housing", allow_overlap_with=("west_exit_housing",))

    return scene


# =============================================================================
# 5. STANDALONE VERIFICATION, MULTI-SCALE RENDERS & EXPORT
# =============================================================================
def main() -> None:
    out_dir = Path("output")
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = build()

    # Gate 1: Mathematical Audit, Instance Diagnostics & Sightline Verification
    print("=== GATE 1: AUDIT & SIGHTLINES ===")
    rep = scene.audit(check_grounding=False)
    print(rep.to_compact_text(include_contacts=False))

    for grp in ("tt_tables", "bleacher_seats", "show_court_led_boards", "court_surround_barriers", "tt_paddles", "court4_robot_station", "lobby_potted_trees"):
        print(f"INSTANCES[{grp}]:", scene.inspect_instances(grp))

    # Verify unobstructed spectator sightline clearance over glass guardrail (Z=-5.86, Y=1.41) & LED board (Z=-3.95, Y=0.73)!
    for label, eye in [
        ("Bleacher Row 4 Center -> Show Table", (3.2, 3.25, -9.85)),
        ("Bleacher Row 1 Center -> Show Table", (0.0, 1.90, -7.10)),
    ]:
        target = np.array([0.0, 0.78, -0.80])
        origin = np.array(eye)
        d = target - origin
        t_guard = (-5.86 - origin[2]) / d[2]
        y_guard = origin[1] + t_guard * d[1]
        t_led = (-3.95 - origin[2]) / d[2]
        y_led = origin[1] + t_led * d[1]
        d_norm = d / np.linalg.norm(d)
        hit = scene.raycast(origin=tuple(origin), direction=tuple(d_norm))
        print(f"SIGHTLINE [{label}]: y@guardrail={y_guard:.2f}m (rail=1.41m), y@LED={y_led:.2f}m (LED=0.73m), ray_hit={hit}")

    # Gate 2: Macro Structure (3x2 overview + Top-Down Metric Minimap)
    print("\n=== GATE 2: MACRO RENDERS ===")
    scene.render(str(out_dir / "tt_overview_3x2.png"), mode="pbr", layout="3x2", lighting="daylight")
    scene.render(str(out_dir / "tt_minimap.png"), mode="minimap", lighting="daylight", hide=["roof_*", "truss_*", "light_rig_*"])

    # Gate 3: Isolated Asset QA (Catalog Board + HD Isolated Table & Umpire Turntables)
    print("\n=== GATE 3: ISOLATED ASSET QA ===")
    scene.render(str(out_dir / "tt_catalog.png"), mode="catalog", lighting="studio")
    scene.render(str(out_dir / "tt_isolate_table.png"), mode="isolate", focus="tt_tables", lighting="studio")
    scene.render(str(out_dir / "tt_isolate_umpire.png"), mode="isolate", focus="umpire_station_show", lighting="studio")

    # Gate 4: Interior Architectural Cutaway & Cross-Section Slice
    print("\n=== GATE 4: INTERIOR CUTAWAY & SLICE ===")
    scene.render(
        str(out_dir / "tt_cutaway_2x2.png"),
        mode="pbr",
        layout="2x2",
        lighting="studio",
        hide=["roof_*", "truss_*", "light_rig_*", "wall_south*"],
    )
    scene.render(str(out_dir / "tt_slice.png"), mode="slice", slice_axis="x", lighting="studio")

    # Gate 5: Human-Eye Interior POV Tour (WITH ROOF ON!) + Dedicated Macro Inspection Board
    print("\n=== GATE 5: HUMAN-EYE POV TOUR & MACRO CLOSE-UPS ===")
    scene.render_tour(
        str(out_dir / "tt_tour.png"),
        shots=[
            {
                "label": "1. Spectator Bleacher POV (Roof ON)",
                "eye": (3.2, 3.2, -9.4),
                "target": (0.0, 1.4, 2.0),
                "fov": 56.0,
            },
            {
                "label": "2. Show Court 1 Hero Table Macro",
                "eye": (-2.4, 1.55, 1.05),
                "target": (0.0, 0.78, -0.80),
                "fov": 42.0,
            },
            {
                "label": "3. Full Arena Interior Wide (from SE)",
                "eye": (13.4, 3.8, 9.6),
                "target": (-2.5, 1.8, -2.8),
                "fov": 58.0,
            },
            {
                "label": "4. Coaching Bay, White/Red Robot & Whiteboard",
                "eye": (-8.2, 1.85, 1.95),
                "target": (-11.3, 1.00, -1.35),
                "fov": 50.0,
            },
            {
                "label": "5. East Reception, Trophy Case, Ficus & Paddle Rack",
                "eye": (8.2, 1.85, 1.35),
                "target": (13.2, 1.45, -2.55),
                "fov": 54.0,
            },
            {
                "label": "6. Umpire Desk, Unclipped Flip Score & Towel Boxes",
                "eye": (2.0, 1.35, 0.10),
                "target": (0.0, 0.82, 1.50),
                "fov": 42.0,
            },
        ],
        cols=2,
        tile_size=(860, 600),
        lighting="studio",
        title="CHAMPIONSHIP TABLE TENNIS HALL — MULTI-SCALE POV TOUR",
    )

    scene.render_tour(
        str(out_dir / "tt_macros.png"),
        shots=[
            {
                "label": "1. Hero Net Clamp, 3D Mesh, Paddle & Balls",
                "eye": (-1.45, 1.18, 0.42),
                "target": (-0.25, 0.80, -0.78),
                "fov": 36.0,
            },
            {
                "label": "2. Umpire Flip Scoreboard & Branded Towel Box",
                "eye": (-0.75, 1.15, 0.52),
                "target": (0.0, 0.86, 1.44),
                "fov": 36.0,
            },
            {
                "label": "3. East Wall Upright 8-Bat Rack & Trophy Cabinet",
                "eye": (11.5, 1.55, -1.85),
                "target": (14.4, 1.48, -3.75),
                "fov": 44.0,
            },
            {
                "label": "4. Exterior Architectural Entrance Canopy & Facade",
                "eye": (24.5, 5.2, 7.2),
                "target": (15.2, 3.2, -0.8),
                "fov": 46.0,
            },
        ],
        cols=2,
        tile_size=(860, 600),
        lighting="daylight",
        title="CHAMPIONSHIP TABLE TENNIS HALL — MACRO & FACADE DETAILS",
    )

    # Export GLB, Interactive HTML Viewer & Watertight Mesh Inspection
    glb_path = str(out_dir / "table_tennis_hall.glb")
    html_path = str(out_dir / "table_tennis_hall.html")
    scene.export(glb_path)
    write_html_viewer(glb_path, html_path, title="Championship Table Tennis Hall")
    print("\n=== EXPORTED GLB TOPOLOGY CHECK ===")
    print(inspect_mesh_file(glb_path))


if __name__ == "__main__":
    main()
