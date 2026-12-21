"""MSI Thin 15 (B13V / Cosmos Gray) — Mastercraft 3D Model built with Meshwork v0.2.1.

Real-world verified dimensions (msi.com & LaptopMedia reference photography):
  - Chassis footprint: 359 x 254 mm, closed height 21.7 mm (resting on 5 contoured rubber feet at Y = 0)
  - Layer 1 (Silhouette & Industrial Chassis):
      * Tapered boat-hull lower polycarbonate tub with true C++ Manifold3D CSG-carved I/O port cavities,
        recessed thermal exhaust bays, and flush front beveled dual speaker chambers
      * Brushed Cosmos Gray aluminum upper deck with CSG-recessed keyboard well, offset clickpad pocket,
        front thumb-lift notch, and seamless rear hinge trough
      * Wide single-barrel drop-down hinge (110° open pose) + notched slim brushed aluminum lid
      * Narrow-bezel 15.6" FHD 144Hz display frame with trapezoidal webcam eyebrow & crisp italic `msi` chin logo
  - Layer 2 (Structural Engineering & Full Authentic I/O + Cooling):
      * Left edge: slanted grooves, real hollow thermal exhaust bay w/ 18 metallic heatsink fins & 9 angled louvers,
        circular DC-in barrel jack w/ center pin, hollow USB 3.2 Type-A w/ bright blue tongue, amber charging LED,
        textured front flank strip
      * Right edge: textured front flank strip, recessed gold-ringed 3.5mm Headphone-out & Mic-in jacks,
        2x hollow USB 3.2 Type-A w/ bright blue tongues, hollow USB-C (DP), hollow RJ-45 Gigabit LAN w/ hinged
        bottom jaw & gold pins, Kensington lock slot
      * Rear edge: recessed full-size trapezoidal HDMI port (right-rear), decorative grooves, wide left-rear hollow
        thermal exhaust bay w/ 24 metallic heatsink fins & 12 angled louvers
      * Front bevel: dual flush angled downward-facing slotted speaker grilles
      * Bottom panel: X-chevron sculpted texture w/ gleaming copper heatpipes & fins, 5 contoured rubber feet,
        12 hardware-instanced Phillips case screws
  - Layer 3 (Hero Micro-Details):
      * Full 84-key Tenkeyless (TKL) 3D beveled chiclet keyboard w/ glowing ice-cyan under-key LED perimeter rims
      * 2048px razor-sharp cyan backlit legends + MSI diamond gaming arrow keys
      * Signature translucent glowing frosted-cyan W, A, S, D gaming keycaps (crisp readable legends, tuned HDR glow!)
      * Top-right corner diagonal chamfer & pentagonal power button w/ cyan LED
      * 720p webcam lens + metallic collar + dual mic pinholes + status LED + rubber lid bumpers
      * Individual tight-cropped Intel Core i7, NVIDIA GeForce RTX & metallic HDMI palmrest decals
  - Layer 4 (PBR Materials, Custom Canvases & HDR Bloom):
      * Anodized brushed Cosmos Gray aluminum normal/roughness maps + etched silver MSI Dragon Shield back lid
      * 2048px deep-contrast obsidian MSI Neon Crimson/Magenta Chevron + crisp Dragon Shield wallpaper
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from meshwork import (
    Material,
    MeshData,
    Profile2D,
    Scene,
    box,
    csg_subtract,
    cylinder,
    decal_plate,
    extrude,
    loft,
    mat_emissive,
    mat_from_textures,
    mat_glass,
    mat_metal,
    mat_paint,
    mat_rubber,
    mat_solid,
)
from meshwork.core.math3d import mat4_rotate_euler, mat4_translate
from meshwork.materials.procedural import height_to_normal, synthesize_pbr_maps


# ---------------------------------------------------------------------------
# Helpers: Exact UV-mapped quads & 2D vector art generators
# ---------------------------------------------------------------------------

def _load_font(size: int, bold: bool = True) -> ImageFont.ImageFont:
    candidates = (
        ("arialbd.ttf", "segoeuib.ttf", "consolab.ttf", "DejaVuSans-Bold.ttf", "arial.ttf")
        if bold
        else ("arial.ttf", "segoeui.ttf", "consola.ttf", "DejaVuSans.ttf")
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _textured_quad(width: float, height: float, facing: str = "+z", thickness: float = 0.0004) -> MeshData:
    """Create a 100% watertight solid decal plate with guaranteed Preview+GLB upright UVs, front face at 0."""
    t = float(thickness)
    m = decal_plate(width, height, thickness=t, facing=facing)
    offsets = {
        "+z": (0.0, 0.0, -t * 0.5),
        "-z": (0.0, 0.0, t * 0.5),
        "+y": (0.0, -t * 0.5, 0.0),
        "-y": (0.0, t * 0.5, 0.0),
        "+x": (-t * 0.5, 0.0, 0.0),
        "-x": (t * 0.5, 0.0, 0.0),
    }
    dx, dy, dz = offsets[facing]
    return m.translate(dx, dy, dz)


def _shield_points(cx: float, cy: float, rx: float, ry: float, scale: float = 1.0) -> list[tuple[float, float]]:
    """Sleek pointed gaming crest shield silhouette matching the MSI Dragon Shield."""
    sx, sy = rx * scale, ry * scale
    norm_pts = [
        (0.00, -1.00),
        (0.42, -0.91),
        (0.84, -0.78),
        (0.95, -0.68),
        (0.93, -0.26),
        (0.82, 0.18),
        (0.60, 0.56),
        (0.30, 0.84),
        (0.00, 1.04),
        (-0.30, 0.84),
        (-0.60, 0.56),
        (-0.82, 0.18),
        (-0.93, -0.26),
        (-0.95, -0.68),
        (-0.84, -0.78),
        (-0.42, -0.91),
    ]
    return [(cx + px * sx, cy + py * sy) for px, py in norm_pts]


def _draw_msi_dragon(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    s: float,
    color: tuple[int, int, int, int],
    bg_cut: tuple[int, int, int, int] | None = None,
    outline_only: bool = False,
) -> None:
    """Draw a high-definition, unmistakable coiled MSI gaming dragon with negative-space cutouts."""
    def P(pts: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(cx + x * s, cy + y * s) for x, y in pts]

    # Fierce curved S-spine dragon body with distinct head, open jaw, horns, dorsal spikes, curled tail & claws
    outer_coil = P([
        (-0.08, -0.76), (0.04, -0.60), (0.20, -0.74), (0.24, -0.56),  # Twin swept-back horns
        (0.46, -0.50), (0.58, -0.40), (0.36, -0.34),                   # Upper snout
        (0.50, -0.24), (0.28, -0.18), (0.12, -0.28),                   # Lower jaw + neck notch
        (-0.04, -0.18), (-0.16, -0.02), (-0.14, 0.22),                 # Inner chest curve
        (0.04, 0.36), (0.26, 0.32), (0.36, 0.14), (0.24, 0.04),        # Lower inner coil + claw fold
        (0.46, -0.02), (0.58, 0.14), (0.54, 0.40),                     # Outer lower haunch
        (0.34, 0.62), (0.06, 0.76), (-0.26, 0.68),                     # Tail curve
        (-0.50, 0.46), (-0.60, 0.14), (-0.56, -0.20), (-0.40, -0.48),  # Sweeping back spine
        (-0.20, -0.64),
    ])
    # Sharp serrated dorsal wing/spine fins along outer left edge
    spikes = [
        P([(-0.42, -0.42), (-0.64, -0.56), (-0.50, -0.26)]),
        P([(-0.54, -0.22), (-0.76, -0.26), (-0.58, -0.04)]),
        P([(-0.58, 0.00), (-0.78, 0.06), (-0.56, 0.22)]),
        P([(-0.54, 0.26), (-0.70, 0.38), (-0.44, 0.44)]),
        P([(-0.36, 0.56), (-0.44, 0.74), (-0.18, 0.66)]),
        P([(0.24, 0.64), (0.52, 0.66), (0.34, 0.52)]),   # Barbed tail tip
    ]
    # Negative-space inner coil aperture & eye cutout so dragon stays razor-sharp even with bloom!
    inner_hole = P([
        (-0.18, -0.36), (0.02, -0.40), (0.04, -0.26), (-0.18, -0.14),
        (-0.30, 0.06), (-0.26, 0.32), (-0.06, 0.46), (0.18, 0.44),
        (0.36, 0.28), (0.38, 0.44), (0.14, 0.58), (-0.16, 0.54),
        (-0.38, 0.36), (-0.42, 0.08), (-0.34, -0.20),
    ])
    eye_slit = P([(0.16, -0.46), (0.30, -0.44), (0.22, -0.39)])

    if outline_only:
        lw = max(int(s * 0.048), 2)
        draw.polygon(outer_coil, outline=color, width=lw)
        for sp in spikes:
            draw.polygon(sp, outline=color, width=max(lw - 1, 2))
    else:
        for sp in spikes:
            draw.polygon(sp, fill=color)
        draw.polygon(outer_coil, fill=color)
        if bg_cut is not None:
            draw.polygon(inner_hole, fill=bg_cut)
            draw.polygon(eye_slit, fill=bg_cut)


def _draw_msi_wordmark(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    width: float,
    height: float,
    color: tuple[int, int, int],
) -> None:
    """Draw bold, unmistakable sleek lowercase italic `msi` polygon strokes matching real Thin 15 bezel."""
    t_stroke = max(height * 0.20, 3.0)
    slant = height * 0.26
    y0 = cy - height * 0.46
    y1 = cy + height * 0.46

    def S(x: float, y: float) -> tuple[float, float]:
        # Slant top right relative to bottom
        f = (y1 - y) / max(y1 - y0, 1e-6)
        return (x + f * slant, y)

    def bar(xa: float, ya: float, xb: float, yb: float) -> None:
        draw.polygon([S(xa, ya), S(xb, ya), S(xb, yb), S(xa, yb)], fill=color)

    # Letter 'm' (left 48%)
    mx0 = cx - width * 0.48
    mw = width * 0.45
    bar(mx0, y0, mx0 + mw, y0 + t_stroke)                       # top crossbar
    bar(mx0, y0, mx0 + t_stroke, y1)                            # left stem
    bar(mx0 + (mw - t_stroke) * 0.5, y0, mx0 + (mw + t_stroke) * 0.5, y1)  # middle stem
    bar(mx0 + mw - t_stroke, y0, mx0 + mw, y1)                  # right stem

    # Letter 's' (middle 30%)
    sx0 = cx + width * 0.04
    sw = width * 0.28
    ym = (y0 + y1) * 0.5
    bar(sx0, y0, sx0 + sw, y0 + t_stroke)                       # top bar
    bar(sx0, y0, sx0 + t_stroke, ym + t_stroke * 0.45)          # upper-left stem
    bar(sx0, ym - t_stroke * 0.45, sx0 + sw, ym + t_stroke * 0.45)  # mid bar
    bar(sx0 + sw - t_stroke, ym - t_stroke * 0.45, sx0 + sw, y1)    # lower-right stem
    bar(sx0, y1 - t_stroke, sx0 + sw, y1)                       # bottom bar

    # Letter 'i' (right 10%)
    ix0 = cx + width * 0.39
    bar(ix0, y0, ix0 + t_stroke * 1.05, y1)


# ---------------------------------------------------------------------------
# High-Res Procedural PBR & Graphic Textures
# ---------------------------------------------------------------------------

def _make_cosmos_brushed_metal(
    name: str = "cosmos_gray_alu",
    base: tuple[float, float, float] = (0.43, 0.44, 0.46),
    metallic: float = 0.70,
    roughness: float = 0.31,
    tiling: tuple[float, float] = (2.0, 2.0),
) -> Material:
    """Anodized brushed Cosmos Gray aluminum matching MSI Thin 15 lid & keyboard deck."""
    alb, mr, nor = synthesize_pbr_maps(
        "brushed_metal",
        {"base": list(base), "metallic": metallic, "roughness": roughness, "seed": 41},
        size=512,
    )
    return mat_from_textures(
        name=name,
        albedo_rgb=alb,
        mr_rgb=mr,
        normal_rgb=nor,
        metallic=metallic,
        roughness=roughness,
        tiling=tiling,
    )


def _make_lid_back_material() -> Material:
    """1536x1024 Brushed Cosmos Gray aluminum back lid with crisp etched silver MSI Dragon Shield."""
    w, h = 1536, 1024
    rng = np.random.default_rng(77)
    col_streaks = rng.normal(0.0, 0.013, size=(1, w)).repeat(h, axis=0)
    fine_grain = rng.normal(0.0, 0.008, size=(h, w))
    ys = np.linspace(0.0, 1.0, h)[:, None]
    xs = np.linspace(0.0, 1.0, w)[None, :]
    sheen = 0.045 * np.exp(-((xs - 0.5) ** 2 / 0.32 + (ys - 0.36) ** 2 / 0.36))
    lum_mod = 1.0 + col_streaks + fine_grain + sheen

    base_rgb = np.array([0.44, 0.45, 0.47], dtype=np.float64)
    arr = np.clip(base_rgb[None, None, :] * lum_mod[..., None], 0.0, 1.0)
    img = Image.fromarray((arr * 255).astype(np.uint8), mode="RGB").convert("RGBA")

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    cx, cy = w * 0.50, h * 0.37
    rx, ry = w * 0.060, h * 0.105

    silver_hi = (208, 214, 224, 245)
    silver_mid = (176, 182, 192, 220)
    shield_bg = (84, 87, 94, 150)

    outer = _shield_points(cx, cy, rx, ry, 1.0)
    inner = _shield_points(cx, cy, rx, ry, 0.87)
    od.polygon(outer, fill=shield_bg, outline=silver_hi, width=6)
    od.polygon(inner, outline=silver_mid, width=3)
    _draw_msi_dragon(od, cx, cy + ry * 0.03, rx * 0.72, silver_hi, bg_cut=shield_bg, outline_only=False)

    comp = Image.alpha_composite(img, overlay).convert("RGB")
    alb_u8 = np.asarray(comp, dtype=np.uint8)

    height_map = np.clip(0.5 + col_streaks * 4.0 + fine_grain * 1.5, 0.0, 1.0)
    logo_alpha = np.asarray(overlay.split()[3], dtype=np.float64) / 255.0
    height_map = np.clip(height_map + logo_alpha * 0.22, 0.0, 1.0)
    nor_u8 = height_to_normal(height_map, strength=1.25)

    r_map = np.clip(0.32 - logo_alpha * 0.12 + fine_grain * 0.5, 0.14, 0.45)
    m_map = np.clip(0.68 + logo_alpha * 0.18, 0.0, 0.94)
    mr_u8 = np.stack(
        [np.full((h, w), 255, dtype=np.uint8), (r_map * 255).astype(np.uint8), (m_map * 255).astype(np.uint8)],
        axis=-1,
    )
    return mat_from_textures("lid_back_cosmos_logo", alb_u8, mr_rgb=mr_u8, normal_rgb=nor_u8, metallic=0.68, roughness=0.32)


def _make_screen_wallpaper_material() -> Material:
    """2048x1152 Official MSI Thin 15 Deep-Obsidian Neon Crimson/Magenta Chevrons + Crisp Dragon Shield Wallpaper!"""
    w, h = 2048, 1152
    # True deep OLED-black obsidian void with ultra-subtle dark-violet glossy floor glow (matches slide1.png!)
    ys = np.linspace(0.0, 1.0, h)[:, None]
    xs = np.linspace(0.0, 1.0, w)[None, :]
    bg_r = 0.008 + 0.032 * np.exp(-((xs - 0.5) ** 2 / 0.12 + (ys - 0.46) ** 2 / 0.16))
    bg_g = 0.002 + 0.004 * np.exp(-((xs - 0.5) ** 2 / 0.12 + (ys - 0.46) ** 2 / 0.16))
    bg_b = 0.018 + 0.055 * np.exp(-((xs - 0.5) ** 2 / 0.18 + (ys - 0.48) ** 2 / 0.22))
    floor = np.clip((ys - 0.80) / 0.20, 0.0, 1.0)
    bg_r += floor * 0.018
    bg_b += floor * 0.036
    base = Image.fromarray((np.clip(np.stack([bg_r, bg_g, bg_b], axis=-1), 0.0, 1.0) * 255).astype(np.uint8), mode="RGB")

    neon_core = Image.new("RGB", (w, h), (0, 0, 0))
    neon_glow = Image.new("RGB", (w, h), (0, 0, 0))
    dc = ImageDraw.Draw(neon_core)
    dg = ImageDraw.Draw(neon_glow)

    # 7 razor-sharp perspective neon chevrons per side: deep crimson-red inner -> hot magenta -> electric blue-violet outer!
    chevron_specs = [
        (0.185, 0.265, 0.08, 0.79, (255, 18, 22), (255, 145, 115), 7),
        (0.240, 0.340, 0.04, 0.83, (255, 14, 38), (255, 120, 128), 7),
        (0.295, 0.415, 0.00, 0.87, (240, 12, 76), (255, 105, 155), 6),
        (0.352, 0.495, -0.02, 0.91, (196, 14, 132), (225, 95, 190), 6),
        (0.412, 0.575, -0.04, 0.95, (142, 18, 192), (185, 95, 235), 5),
        (0.472, 0.660, -0.06, 0.99, (84, 32, 225), (135, 110, 250), 5),
        (0.535, 0.745, -0.08, 1.02, (48, 38, 215), (96, 108, 240), 4),
    ]
    cy_mid = h * 0.45
    for side in (-1.0, 1.0):
        for xt, xo, yt, yb, gcol, ccol, lw in chevron_specs:
            p_top = (w * (0.5 + side * xo), h * yt)
            p_mid = (w * (0.5 + side * xt), cy_mid)
            p_bot = (w * (0.5 + side * xo), h * yb)
            dg.line([p_top, p_mid, p_bot], fill=gcol, width=lw * 3)
            dc.line([p_top, p_mid, p_bot], fill=ccol, width=lw)
            p_ref = (w * (0.5 + side * xo), h * min(1.0, yb + 0.16))
            dg.line([p_bot, p_ref], fill=(gcol[0] // 4, gcol[1] // 4, gcol[2] // 4), width=lw * 2)

    # Center MSI Dragon Shield: deep dark-violet interior + glowing crimson-magenta rim + RAZOR-SHARP white coiled dragon!
    cx, cy = w * 0.50, h * 0.455
    rx, ry = w * 0.095, h * 0.218
    sh_outer = _shield_points(cx, cy, rx, ry, 1.03)
    sh_inner = _shield_points(cx, cy, rx, ry, 0.92)

    dg.polygon(sh_outer, fill=(48, 8, 46), outline=(235, 22, 145), width=22)
    dc.polygon(sh_outer, fill=(14, 4, 22), outline=(255, 115, 215), width=6)
    dc.polygon(sh_inner, outline=(165, 42, 225), width=3)

    # Crisp non-blown-out white dragon with dark shield cutouts!
    _draw_msi_dragon(dg, cx, cy + ry * 0.03, rx * 0.78, (185, 45, 145, 255), bg_cut=(14, 4, 22, 255))
    _draw_msi_dragon(dc, cx, cy + ry * 0.03, rx * 0.78, (238, 228, 245, 255), bg_cut=(14, 4, 22, 255))

    blur_wide = neon_glow.filter(ImageFilter.GaussianBlur(radius=30))
    blur_mid = neon_glow.filter(ImageFilter.GaussianBlur(radius=10))
    blur_core = neon_core.filter(ImageFilter.GaussianBlur(radius=2))

    a_base = np.asarray(base, dtype=np.float64)
    a_wide = np.asarray(blur_wide, dtype=np.float64)
    a_mid = np.asarray(blur_mid, dtype=np.float64)
    a_core = np.asarray(neon_core, dtype=np.float64)
    a_bcore = np.asarray(blur_core, dtype=np.float64)

    final = np.clip(a_base + a_wide * 0.72 + a_mid * 0.62 + a_bcore * 0.28 + a_core * 0.95, 0.0, 255.0).astype(np.uint8)
    # Re-stamp ultra-sharp dragon core on top after bloom so inner dragon silhouette stays razor-crisp!
    final_img = Image.fromarray(final, mode="RGB")
    fd = ImageDraw.Draw(final_img)
    _draw_msi_dragon(fd, cx, cy + ry * 0.03, rx * 0.78, (242, 232, 248, 255), bg_cut=(18, 6, 28, 255))

    return mat_from_textures(
        name="msi_screen_wallpaper",
        albedo_rgb=np.asarray(final_img, dtype=np.uint8),
        metallic=0.02,
        roughness=0.22,
        emissive=(0.58, 0.56, 0.60),
    )


def _make_chin_logo_material() -> Material:
    """Seamless full-width bottom chin bezel texture matching bezel matte gray with crisp metallic italic `msi` logo."""
    w, h = 1536, 160
    # Match exact m_bezel sRGB color (0.19, 0.20, 0.215) -> (48, 51, 55) so zero seam rectangle is ever visible!
    img = Image.new("RGB", (w, h), (48, 51, 55))
    draw = ImageDraw.Draw(img)
    _draw_msi_wordmark(draw, w * 0.50, h * 0.52, width=w * 0.088, height=h * 0.38, color=(122, 128, 138))
    alb = np.asarray(img, dtype=np.uint8)
    return mat_from_textures("msi_chin_logo", alb, metallic=0.14, roughness=0.52)


def _make_intel_sticker_material() -> Material:
    """Tight-cropped 384x384 metallic Intel Core i7 palmrest sticker (no background border!)."""
    s = 384
    arr = np.zeros((s, s, 3), dtype=np.float64)
    ys = np.linspace(0.0, 1.0, s)[:, None]
    arr[:, :, 0] = 8 + 16 * (1.0 - ys)
    arr[:, :, 1] = 108 + 56 * (1.0 - ys)
    arr[:, :, 2] = 192 + 52 * (1.0 - ys)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, s - 1, s - 1], outline=(165, 222, 255), width=6)
    draw.polygon([(s - 92, 0), (s, 0), (s, 92)], fill=(55, 205, 255))
    draw.text((28, 28), "intel.", fill=(245, 250, 255), font=_load_font(54, bold=True))
    draw.text((28, 138), "CORE", fill=(255, 255, 255), font=_load_font(104, bold=True))
    draw.text((s - 86, s - 82), "i7", fill=(235, 248, 255), font=_load_font(58, bold=True))
    return mat_from_textures("sticker_intel_core", np.asarray(img, dtype=np.uint8), metallic=0.55, roughness=0.22)


def _make_rtx_sticker_material() -> Material:
    """Tight-cropped 384x384 metallic NVIDIA GeForce RTX palmrest sticker (no background border!)."""
    s = 384
    img = Image.new("RGB", (s, s), (20, 22, 26))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, s - 1, s - 1], outline=(145, 152, 160), width=6)
    draw.rectangle([6, 6, s - 7, 114], fill=(124, 198, 18))
    draw.text((28, 28), "NVIDIA", fill=(16, 20, 14), font=_load_font(66, bold=True))
    draw.polygon([(6, 225), (s - 7, 138), (s - 7, s - 7), (6, s - 7)], fill=(34, 37, 42))
    draw.text((28, 154), "GEFORCE", fill=(232, 238, 244), font=_load_font(56, bold=True))
    draw.text((28, 238), "RTX", fill=(255, 255, 255), font=_load_font(102, bold=True))
    return mat_from_textures("sticker_nvidia_rtx", np.asarray(img, dtype=np.uint8), metallic=0.55, roughness=0.22)


def _make_bottom_panel_material() -> Material:
    """1536x1080 sculpted MSI Thin 15 bottom chassis with X-chevron seams, intake grilles exposing gleaming copper heatpipes, and spec sticker."""
    w, h = 1536, 1080
    rng = np.random.default_rng(109)
    v_streak = rng.normal(0.0, 0.014, size=(1, w)).repeat(h, axis=0)
    h_streak = rng.normal(0.0, 0.012, size=(h, 1)).repeat(w, axis=1)
    xs = np.linspace(0.0, 1.0, w)[None, :]
    ys = np.linspace(0.0, 1.0, h)[:, None]
    zone = ((xs - 0.66) * (ys - 0.42)) > 0
    grain = np.where(zone, v_streak, h_streak) + rng.normal(0.0, 0.008, size=(h, w))
    base_rgb = np.array([0.44, 0.45, 0.47], dtype=np.float64)
    arr = np.clip(base_rgb[None, None, :] * (1.0 + grain[..., None] + np.where(zone, 0.03, -0.02)[..., None]), 0.0, 1.0)
    img = Image.fromarray((arr * 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Bold recessed X / chevron geometric channels
    groove = (46, 48, 54)
    hi = (146, 150, 158)
    vx, vy = int(w * 0.66), int(h * 0.42)
    lines = [
        ((int(w * 0.42), 0), (vx, vy)),
        ((vx, vy), (w, int(h * 0.14))),
        ((vx, vy), (int(w * 0.34), h)),
        ((vx, vy), (w, int(h * 0.72))),
    ]
    for p0, p1 in lines:
        draw.line([p0, p1], fill=groove, width=15)
        draw.line([(p0[0] + 6, p0[1]), (p1[0] + 6, p1[1])], fill=hi, width=4)

    # Main slanted intake grille exposing copper heatpipes (upper-left to center, matching lm_bottom_2.png!)
    g_poly = [
        (int(w * 0.20), int(h * 0.14)),
        (int(w * 0.46), int(h * 0.14)),
        (int(w * 0.60), int(h * 0.44)),
        (int(w * 0.25), int(h * 0.44)),
    ]
    draw.polygon(g_poly, fill=(18, 20, 24))
    draw.line([(int(w * 0.23), int(h * 0.26)), (int(w * 0.56), int(h * 0.26))], fill=(215, 128, 76), width=40)
    draw.line([(int(w * 0.23), int(h * 0.25)), (int(w * 0.56), int(h * 0.25))], fill=(248, 178, 124), width=12)
    draw.line([(int(w * 0.26), int(h * 0.36)), (int(w * 0.55), int(h * 0.36))], fill=(198, 114, 68), width=28)
    draw.line([(int(w * 0.26), int(h * 0.35)), (int(w * 0.55), int(h * 0.35))], fill=(238, 162, 112), width=8)

    for sx in range(int(w * 0.16), int(w * 0.66), 16):
        draw.line([(sx, int(h * 0.12)), (sx + 75, int(h * 0.46))], fill=(96, 100, 108), width=6)
    draw.line([(int(w * 0.20), int(h * 0.31)), (int(w * 0.58), int(h * 0.31))], fill=(104, 108, 116), width=12)

    # Rear-left corner exhaust intake revealing copper heatsink fins (top-right of bottom photo!)
    draw.rectangle([int(w * 0.62), int(h * 0.02), int(w * 0.86), int(h * 0.105)], fill=(22, 22, 24))
    draw.rectangle([int(w * 0.64), int(h * 0.042), int(w * 0.84), int(h * 0.088)], fill=(226, 138, 82))
    for sx in range(int(w * 0.61), int(w * 0.88), 14):
        draw.line([(sx, int(h * 0.015)), (sx - 18, int(h * 0.110))], fill=(98, 102, 110), width=5)

    # Crisp MSI Thin 15 serial barcode label & compliance text
    draw.rectangle([int(w * 0.26), int(h * 0.64), int(w * 0.49), int(h * 0.70)], fill=(24, 26, 30), outline=(120, 124, 134), width=3)
    draw.rectangle([int(w * 0.28), int(h * 0.654), int(w * 0.42), int(h * 0.688)], fill=(238, 240, 244))
    for bx in range(int(w * 0.29), int(w * 0.415), 5):
        if (bx * 7) % 3 != 0:
            draw.line([(bx, int(h * 0.658)), (bx, int(h * 0.685))], fill=(16, 18, 22), width=2)
    draw.text((int(w * 0.26), int(h * 0.56)), "MSI Thin 15  •  MODEL MS-16R8  •  CE  FC  UKCA", fill=(176, 180, 190), font=_load_font(22, bold=False))

    alb = np.asarray(img, dtype=np.uint8)
    lum = (alb[..., 0] * 0.3 + alb[..., 1] * 0.59 + alb[..., 2] * 0.11) / 255.0
    nor = height_to_normal(lum, strength=1.55)
    return mat_from_textures("bottom_panel_sculpted", alb, normal_rgb=nor, metallic=0.14, roughness=0.48)


# ---------------------------------------------------------------------------
# Authentic 84-Key MSI Thin 15 Tenkeyless (TKL) Keyboard Generator
# ---------------------------------------------------------------------------

def _msi_thin15_key_layout() -> list[tuple[str, float, float, float, float, bool, str]]:
    """Return exact 84-key TKL layout matching LaptopMedia overhead photo of MSI Thin 15."""
    well_x0 = -0.148
    well_w = 0.296
    gap = 0.0024

    rows_spec: list[tuple[float, list[tuple[str, float, str]]]] = [
        (
            0.0115,
            [
                ("ESC", 1.0, ""), ("F1", 1.0, ""), ("F2", 1.0, ""), ("F3", 1.0, ""),
                ("F4", 1.0, ""), ("F5", 1.0, ""), ("F6", 1.0, ""), ("F7", 1.0, ""),
                ("F8", 1.0, ""), ("F9", 1.0, ""), ("F10", 1.0, ""), ("F11", 1.0, ""),
                ("F12", 1.0, ""), ("PRTSCR", 1.5, "small"), ("DELETE", 1.5, "small"),
            ],
        ),
        (
            0.0168,
            [
                ("`", 1.0, ""), ("1", 1.0, ""), ("2", 1.0, ""), ("3", 1.0, ""),
                ("4", 1.0, ""), ("5", 1.0, ""), ("6", 1.0, ""), ("7", 1.0, ""),
                ("8", 1.0, ""), ("9", 1.0, ""), ("0", 1.0, ""), ("-", 1.0, ""),
                ("=", 1.0, ""), ("BACKSPACE", 2.0, "small"), ("HOME", 1.0, "small"),
            ],
        ),
        (
            0.0168,
            [
                ("TAB", 1.5, "small"), ("Q", 1.0, ""), ("W", 1.0, "wasd"), ("E", 1.0, ""),
                ("R", 1.0, ""), ("T", 1.0, ""), ("Y", 1.0, ""), ("U", 1.0, ""),
                ("I", 1.0, ""), ("O", 1.0, ""), ("P", 1.0, ""), ("[", 1.0, ""),
                ("]", 1.0, ""), ("\\", 1.5, ""), ("PGUP", 1.0, "small"),
            ],
        ),
        (
            0.0168,
            [
                ("CAPS", 1.75, "small"), ("A", 1.0, "wasd"), ("S", 1.0, "wasd"), ("D", 1.0, "wasd"),
                ("F", 1.0, ""), ("G", 1.0, ""), ("H", 1.0, ""), ("J", 1.0, ""),
                ("K", 1.0, ""), ("L", 1.0, ""), (";", 1.0, ""), ("'", 1.0, ""),
                ("ENTER", 2.25, "small"), ("PGDN", 1.0, "small"),
            ],
        ),
        (
            0.0168,
            [
                ("SHIFT", 2.25, "small"), ("Z", 1.0, ""), ("X", 1.0, ""), ("C", 1.0, ""),
                ("V", 1.0, ""), ("B", 1.0, ""), ("N", 1.0, ""), ("M", 1.0, ""),
                (",", 1.0, ""), (".", 1.0, ""), ("/", 1.0, ""), ("SHIFT", 1.75, "small"),
                ("UP", 1.0, "arrow"), ("END", 1.0, "small"),
            ],
        ),
        (
            0.0168,
            [
                ("CTRL", 1.25, "small"), ("WIN", 1.0, "win"), ("ALT", 1.25, "small"),
                ("", 5.5, "space"), ("\\", 1.0, ""), ("ALT", 1.0, "small"),
                ("FN", 1.0, "small"), ("CTRL", 1.0, "small"),
                ("LEFT", 1.0, "arrow"), ("DOWN", 1.0, "arrow"), ("RIGHT", 1.0, "arrow"),
            ],
        ),
    ]

    keys: list[tuple[str, float, float, float, float, bool, str]] = []
    z_cur = -0.084
    row_gap = 0.0026
    for row_h, items in rows_spec:
        total_u = sum(u for _, u, _ in items)
        unit_w = well_w / total_u
        x_cur = well_x0
        zc = z_cur + row_h * 0.5
        for lbl, u, kind in items:
            slot_w = u * unit_w
            kw = slot_w - gap
            kd = row_h - 0.0004
            xc = x_cur + slot_w * 0.5
            keys.append((lbl, xc, zc, kw, kd, kind == "wasd", kind))
            x_cur += slot_w
        z_cur += row_h + row_gap
    return keys


def _build_keyboard_meshes_and_materials(
    y_well_floor: float,
) -> tuple[MeshData, MeshData, MeshData, MeshData, MeshData, Material, Material, Material, Material, Material]:
    """Build true 3D 84-key MSI Thin 15 backlit keyboard with balanced cyan glow & razor-sharp WASD legends!"""
    keys = _msi_thin15_key_layout()

    u_x0, u_x1 = -0.151, 0.151
    v_z0, v_z1 = -0.087, 0.032
    tex_w, tex_h = 2048, 820

    def to_px(x: float, z: float) -> tuple[int, int]:
        u = (x - u_x0) / (u_x1 - u_x0)
        v = (z - v_z0) / (v_z1 - v_z0)
        return (int(round(u * (tex_w - 1))), int(round(v * (tex_h - 1))))

    img_std = Image.new("RGB", (tex_w, tex_h), (16, 18, 22))
    d_std = ImageDraw.Draw(img_std)

    # Rich vibrant turquoise-cyan translucent WASD palette (tuned so HDR bloom glows ice-blue WITHOUT blowing out legends!)
    img_wasd = Image.new("RGB", (tex_w, tex_h), (24, 155, 205))
    d_wasd = ImageDraw.Draw(img_wasd)

    f_main = _load_font(40, bold=True)
    f_small = _load_font(21, bold=True)
    f_wasd = _load_font(50, bold=True)
    cyan_edge = (38, 218, 255)
    cyan_txt = (118, 240, 255)

    rim_meshes: list[MeshData] = []
    std_body_meshes: list[MeshData] = []
    std_top_meshes: list[MeshData] = []
    wasd_body_meshes: list[MeshData] = []
    wasd_top_meshes: list[MeshData] = []

    key_h = 0.0021
    rim_h = 0.00075

    for lbl, xc, zc, kw, kd, is_wasd, kind in keys:
        rim_m = box(kw + 0.0008, rim_h, kd + 0.0008, bevel=0.0002, bevel_segs=1, center=False)
        rim_meshes.append(rim_m.translate(xc, y_well_floor, zc))

        cap_m = box(kw, key_h, kd, bevel=0.00055, bevel_segs=1, center=False)
        cap_m = cap_m.translate(xc, y_well_floor + rim_h - 0.0002, zc)

        tw = max(kw - 0.0011, 0.004)
        td = max(kd - 0.0011, 0.004)
        y_top = y_well_floor + rim_h - 0.0002 + key_h + 0.00008
        x0, x1 = xc - tw * 0.5, xc + tw * 0.5
        z0, z1 = zc - td * 0.5, zc + td * 0.5
        # 100% watertight micro-plate keycap legend with unified OpenGL/glTF V-up UV parity!
        cap_t = 0.0003
        top_quad = box(tw, cap_t, td, bevel=0.0, center=True).translate(xc, y_top - cap_t * 0.5, zc)
        u_q = (top_quad.vertices[:, 0] - u_x0) / (u_x1 - u_x0)
        v_q = 1.0 - (top_quad.vertices[:, 2] - v_z0) / (v_z1 - v_z0)
        top_quad.uvs = np.column_stack([u_q, v_q]).astype(np.float32)
        top_quad.uv_mode = "preserve"

        px0, py0 = to_px(x0, z0)
        px1, py1 = to_px(x1, z1)
        pcx, pcy = (px0 + px1) // 2, (py0 + py1) // 2

        if is_wasd:
            wasd_body_meshes.append(cap_m)
            wasd_top_meshes.append(top_quad)
            # Signature frosted cyan-ice glowing keycap w/ crisp dark translucent key interior & unmistakable glowing cyan letter!
            d_wasd.rectangle([px0, py0, px1, py1], fill=(28, 178, 224), outline=(145, 245, 255), width=6)
            d_wasd.rectangle([px0 + 11, py0 + 11, px1 - 11, py1 - 11], fill=(14, 96, 134), outline=(72, 225, 255), width=3)
            # Crisp dark inner contrast shadow + bright ice-white letter
            d_wasd.text((pcx + 2, pcy + 2), lbl, fill=(4, 34, 52), font=f_wasd, anchor="mm")
            d_wasd.text((pcx, pcy), lbl, fill=(215, 252, 255), font=f_wasd, anchor="mm")
        else:
            std_body_meshes.append(cap_m)
            std_top_meshes.append(top_quad)
            d_std.rectangle([px0, py0, px1, py1], fill=(16, 18, 22), outline=cyan_edge, width=3)
            if kind == "space":
                d_std.line([(pcx - 56, pcy + 12), (pcx + 56, pcy + 12)], fill=cyan_edge, width=4)
            elif kind == "win":
                r = 14
                d_std.rectangle([pcx - r, pcy - r, pcx - 2, pcy - 2], fill=cyan_txt)
                d_std.rectangle([pcx + 2, pcy - r, pcx + r, pcy - 2], fill=cyan_txt)
                d_std.rectangle([pcx - r, pcy + 2, pcx - 2, pcy + r], fill=cyan_txt)
                d_std.rectangle([pcx + 2, pcy + 2, pcx + r, pcy + r], fill=cyan_txt)
            elif kind == "arrow":
                dr = 26
                diamond = [(pcx, pcy - dr), (pcx + dr, pcy), (pcx, pcy + dr), (pcx - dr, pcy)]
                d_std.polygon(diamond, fill=(24, 40, 48), outline=cyan_edge, width=3)
                tri_map = {
                    "UP": [(pcx, pcy - 13), (pcx + 11, pcy + 8), (pcx - 11, pcy + 8)],
                    "DOWN": [(pcx, pcy + 13), (pcx + 11, pcy - 8), (pcx - 11, pcy - 8)],
                    "LEFT": [(pcx - 13, pcy), (pcx + 8, pcy - 11), (pcx + 8, pcy + 11)],
                    "RIGHT": [(pcx + 13, pcy), (pcx - 8, pcy - 11), (pcx - 8, pcy + 11)],
                }
                d_std.polygon(tri_map[lbl], fill=cyan_txt)
            elif lbl:
                font = f_small if (kind == "small" or len(lbl) > 2) else f_main
                d_std.text((pcx, pcy), lbl, fill=cyan_txt, font=font, anchor="mm")

    m_rim = mat_emissive("kb_cyan_backlight", color=(0.10, 0.78, 0.98), strength=0.92)
    m_cap_dark = mat_solid("kb_cap_matte", color=(0.08, 0.088, 0.10), metallic=0.04, roughness=0.58)
    m_wasd_body = mat_emissive("kb_wasd_translucent_body", color=(0.14, 0.76, 0.95), strength=0.78)
    m_std_top = mat_from_textures(
        "kb_std_legends",
        np.asarray(img_std, dtype=np.uint8),
        metallic=0.05,
        roughness=0.45,
        emissive=(0.56, 0.80, 0.92),
    )
    m_wasd_top = mat_from_textures(
        "kb_wasd_legends",
        np.asarray(img_wasd, dtype=np.uint8),
        metallic=0.05,
        roughness=0.28,
        emissive=(0.48, 0.72, 0.86),
    )

    return (
        MeshData.combine(rim_meshes),
        MeshData.combine(std_body_meshes),
        MeshData.combine(std_top_meshes),
        MeshData.combine(wasd_body_meshes),
        MeshData.combine(wasd_top_meshes),
        m_rim,
        m_cap_dark,
        m_wasd_body,
        m_std_top,
        m_wasd_top,
    )


# ---------------------------------------------------------------------------
# Main Assembly Builder
# ---------------------------------------------------------------------------

def build() -> Scene:
    scene = Scene("msi_thin_15")

    # Verified Real-World Dimensions (meters, Y-up, ground Y = 0)
    W = 0.3590      # 359 mm width
    D = 0.2540      # 254 mm depth
    Y_FOOT = 0.0022 # 2.2 mm rubber foot lift
    H_TUB = 0.0110  # 11.0 mm tapered lower tub
    H_DECK = 0.0038 # 3.8 mm brushed Cosmos Gray aluminum top deck
    Y_TUB_TOP = Y_FOOT + H_TUB        # 0.0132
    Y_DECK_TOP = Y_TUB_TOP + H_DECK - 0.0002  # 0.0168
    Y_PORT = Y_FOOT + 0.0074          # 0.0096 center height of side & rear I/O ports

    HINGE_Y = Y_DECK_TOP + 0.0020     # 0.0188 hinge axis height
    HINGE_Z = -D * 0.5 + 0.0075       # -0.1195 hinge axis Z
    OPEN_TILT_DEG = -20.0             # Lid opens to 110° (MSI official hero angle!)

    # -----------------------------------------------------------------------
    # Layer 4 Materials
    # -----------------------------------------------------------------------
    m_cosmos_alu = _make_cosmos_brushed_metal("cosmos_gray_alu", base=(0.43, 0.44, 0.46), metallic=0.70, roughness=0.31)
    m_cosmos_tub = mat_solid("cosmos_gray_tub", color=(0.27, 0.28, 0.30), metallic=0.22, roughness=0.46)
    m_bezel = mat_solid("bezel_matte_gray", color=(0.19, 0.20, 0.215), metallic=0.14, roughness=0.52)
    m_hinge_metal = _make_cosmos_brushed_metal("hinge_cosmos", base=(0.35, 0.36, 0.38), metallic=0.68, roughness=0.33)
    m_touchpad = mat_solid("touchpad_glass", color=(0.33, 0.34, 0.36), metallic=0.32, roughness=0.28)
    m_cavity = mat_solid("cavity_black", color=(0.04, 0.044, 0.050), metallic=0.05, roughness=0.90)
    m_port_steel = mat_metal("steel", roughness=0.22)
    m_usb_blue = mat_paint("usb3_blue", color=(0.06, 0.48, 0.96), roughness=0.26, metallic=0.06)
    m_gold = mat_metal("gold", roughness=0.18)
    m_heatsink = mat_metal("steel", roughness=0.34)
    m_rubber = mat_rubber((0.16, 0.17, 0.185))
    m_screw_dark = mat_metal("iron", roughness=0.32)
    m_lens_glass = mat_glass((0.12, 0.18, 0.28), alpha=0.88)
    m_power_led = mat_emissive("power_cyan_led", color=(0.16, 0.86, 1.0), strength=1.25)
    m_charge_led = mat_emissive("charge_amber_led", color=(1.0, 0.65, 0.16), strength=1.15)
    m_silver_text = mat_metal("aluminum", roughness=0.25)

    m_lid_back = _make_lid_back_material()
    m_screen = _make_screen_wallpaper_material()
    m_chin_logo = _make_chin_logo_material()
    m_intel_sticker = _make_intel_sticker_material()
    m_rtx_sticker = _make_rtx_sticker_material()
    m_bottom_tex = _make_bottom_panel_material()

    # -----------------------------------------------------------------------
    # Layer 1A + Layer 2: Sculpted Lower Tub with TRUE CSG-Carved Ports, Vents & Speaker Bays!
    # -----------------------------------------------------------------------
    tub_raw = loft(
        [
            (Profile2D.rect(W - 0.015, D - 0.016, fillet=0.0055, corner_segs=5), Y_FOOT),
            (Profile2D.rect(W - 0.005, D - 0.006, fillet=0.0050, corner_segs=5), Y_FOOT + 0.0048),
            (Profile2D.rect(W, D, fillet=0.0045, corner_segs=5), Y_TUB_TOP),
        ],
        resample_count=48,
        crease_angle=36.0,
    )

    lx = -W * 0.5
    rx = W * 0.5
    rz = -D * 0.5
    fz_edge = D * 0.5

    # Build all true 3D CSG pocket cutters for ports, thermal exhausts, and flush front speaker grilles!
    tub_cutters: list[MeshData] = [
        # Left thermal exhaust bay (Z in [-0.083, -0.021])
        box(0.012, 0.0064, 0.062).translate(lx + 0.003, Y_PORT - 0.0004, -0.052),
        # Left DC-in circular bore (Z = -0.008)
        cylinder(0.0029, 0.010, segments=18).rotate(0.0, 0.0, 90.0).translate(lx + 0.002, Y_PORT, -0.008),
        # Left USB 3.2 Type-A cavity (Z = +0.015)
        box(0.012, 0.0050, 0.0132).translate(lx + 0.003, Y_PORT, 0.015),

        # Right 3.5mm Headphone & Mic bores (Z = +0.022, +0.009)
        cylinder(0.0026, 0.010, segments=16).rotate(0.0, 0.0, 90.0).translate(rx - 0.002, Y_PORT, 0.022),
        cylinder(0.0026, 0.010, segments=16).rotate(0.0, 0.0, 90.0).translate(rx - 0.002, Y_PORT, 0.009),
        # Right 2x USB 3.2 Type-A cavities (Z = -0.010, -0.029)
        box(0.012, 0.0050, 0.0132).translate(rx - 0.003, Y_PORT, -0.010),
        box(0.012, 0.0050, 0.0132).translate(rx - 0.003, Y_PORT, -0.029),
        # Right USB-C (DP) cavity (Z = -0.049)
        box(0.012, 0.0030, 0.0088, bevel=0.0008).translate(rx - 0.003, Y_PORT, -0.049),
        # Right RJ-45 Gigabit LAN cavity (Z = -0.072)
        box(0.014, 0.0068, 0.0148).translate(rx - 0.004, Y_PORT - 0.0008, -0.072),
        # Right Kensington security lock slot (Z = -0.103)
        box(0.010, 0.0032, 0.0072).translate(rx - 0.002, Y_PORT, -0.103),

        # Rear full-size HDMI trapezoidal socket (X = +0.022)
        box(0.0148, 0.0048, 0.012).translate(0.022, Y_PORT + 0.0002, rz + 0.003),
        # Rear wide thermal exhaust bay (X in [-0.148, -0.068])
        box(0.080, 0.0068, 0.012).translate(-0.108, Y_PORT - 0.0004, rz + 0.003),

        # Front beveled dual speaker chambers (recessed cleanly flush into sloped front hull!)
        box(0.074, 0.0036, 0.009).rotate(36.0, 0.0, 0.0).translate(-0.106, Y_FOOT + 0.0032, fz_edge - 0.0065),
        box(0.074, 0.0036, 0.009).rotate(36.0, 0.0, 0.0).translate(0.106, Y_FOOT + 0.0032, fz_edge - 0.0065),
    ]
    tub_mesh = csg_subtract(tub_raw, *tub_cutters)
    scene.add("base_lower_tub", tub_mesh, material=m_cosmos_tub)

    # Bottom sculpted texture plate (X-chevron + visible copper heatpipes + MSI spec label)
    bot_plate = _textured_quad(W - 0.016, D - 0.018, facing="-y").translate(0.0, Y_FOOT - 0.00015, 0.0)
    scene.add(
        "bottom_sculpted_panel",
        bot_plate,
        material=m_bottom_tex,
        parent="base_lower_tub",
        tags={"open"},
        allow_overlap_with={"base_lower_tub", "rubber_feet", "bottom_screws"},
    )

    # 5 Authentic Contoured Rubber Feet (2 rear triangles, 2 front angled wedges, 1 center rhombus)
    foot_meshes: list[MeshData] = []
    for sx in (-1.0, 1.0):
        tri = Profile2D.polygon(
            [
                (sx * (W * 0.5 - 0.012), -D * 0.5 + 0.010),
                (sx * (W * 0.5 - 0.036), -D * 0.5 + 0.010),
                (sx * (W * 0.5 - 0.012), -D * 0.5 + 0.034),
            ],
            fillet=0.0022,
        )
        foot_meshes.append(extrude(tri, height=Y_FOOT + 0.0008, bevel=0.0005, bevel_segs=1, center_y=False))
    for sx in (-1.0, 1.0):
        trap = Profile2D.polygon(
            [
                (sx * (W * 0.5 - 0.022), D * 0.5 - 0.014),
                (sx * (W * 0.5 - 0.034), D * 0.5 - 0.014),
                (sx * (W * 0.5 - 0.044), D * 0.5 - 0.044),
                (sx * (W * 0.5 - 0.028), D * 0.5 - 0.040),
            ],
            fillet=0.0018,
        )
        foot_meshes.append(extrude(trap, height=Y_FOOT + 0.0008, bevel=0.0005, bevel_segs=1, center_y=False))
    mid_pad = Profile2D.rect(0.018, 0.0085, fillet=0.0025).rotate(32.0).translate(0.004, 0.006)
    foot_meshes.append(extrude(mid_pad, height=Y_FOOT + 0.0008, bevel=0.0004, bevel_segs=1, center_y=False))

    scene.add(
        "rubber_feet",
        MeshData.combine(foot_meshes),
        material=m_rubber,
        parent="base_lower_tub",
        allow_overlap_with={"base_lower_tub", "bottom_sculpted_panel"},
    )

    # 12 Recessed Bottom Phillips Case Screws (hardware-instanced)
    screw_coords = [
        (-0.160, -0.110), (0.160, -0.110), (-0.045, -0.114),
        (-0.164, -0.025), (-0.164, 0.028), (0.125, -0.010), (0.155, 0.032),
        (-0.156, 0.110), (0.156, 0.110), (-0.048, 0.114), (0.048, 0.114), (0.002, 0.006),
    ]
    screw_tpl = cylinder(0.0022, 0.0007, segments=12, bevel=0.00015, center=True)
    screw_tfs = [mat4_translate(sx, Y_FOOT - 0.0001, sz) for sx, sz in screw_coords]
    scene.add_instances("bottom_screws", [("screw", screw_tpl, m_screw_dark)], screw_tfs)

    # -----------------------------------------------------------------------
    # Layer 1B: Brushed Cosmos Gray Aluminum Upper Deck w/ True CSG Recesses
    # -----------------------------------------------------------------------
    deck_raw = box(W, H_DECK, D, bevel=0.0012, bevel_segs=2, center=False).translate(0.0, Y_TUB_TOP - 0.0002, 0.0)

    Y_WELL_FLOOR = Y_DECK_TOP - 0.00165
    kb_cut = box(0.304, 0.0040, 0.118, bevel=0.0010, bevel_segs=1, center=False).translate(0.0, Y_WELL_FLOOR, -0.0275)

    TP_CX, TP_CZ = -0.015, 0.078
    TP_W, TP_D = 0.106, 0.066
    tp_cut = box(TP_W + 0.0022, 0.0024, TP_D + 0.0022, bevel=0.0006, bevel_segs=1, center=False).translate(
        TP_CX, Y_DECK_TOP - 0.0008, TP_CZ
    )

    thumb_cut = box(0.072, 0.0030, 0.011, bevel=0.0010, bevel_segs=1, center=False).translate(
        0.0, Y_DECK_TOP - 0.0014, D * 0.5 - 0.0015
    )

    hinge_trough = box(0.316, 0.0045, 0.016, bevel=0.0, center=False).translate(
        0.0, Y_DECK_TOP - 0.0012, -D * 0.5 + 0.006
    )

    deck_mesh = csg_subtract(deck_raw, kb_cut, tp_cut, thumb_cut, hinge_trough)
    scene.add(
        "base_upper_deck",
        deck_mesh,
        material=m_cosmos_alu,
        parent="base_lower_tub",
        allow_overlap_with={"base_lower_tub"},
    )

    well_floor = box(0.302, 0.0005, 0.116, bevel=0.0, center=False).translate(0.0, Y_WELL_FLOOR - 0.0002, -0.0275)
    scene.add(
        "keyboard_well_liner",
        well_floor,
        material=m_cavity,
        parent="base_upper_deck",
        allow_overlap_with={"base_upper_deck"},
    )

    # Precision Clickpad
    tp_rim = box(TP_W + 0.0018, 0.0007, TP_D + 0.0018, bevel=0.00025, center=False).translate(
        TP_CX, Y_DECK_TOP - 0.0009, TP_CZ
    )
    tp_pad = box(TP_W, 0.0008, TP_D, bevel=0.0003, center=False).translate(
        TP_CX, Y_DECK_TOP - 0.00075, TP_CZ
    )
    scene.add(
        "touchpad_frame",
        tp_rim,
        material=m_cavity,
        parent="base_upper_deck",
        allow_overlap_with={"base_upper_deck", "touchpad_surface"},
    )
    scene.add(
        "touchpad_surface",
        tp_pad,
        material=m_touchpad,
        parent="touchpad_frame",
        allow_overlap_with={"base_upper_deck", "touchpad_frame"},
    )

    # Top-Right Diagonal Corner Chamfer & Pentagonal Power Button + Cyan LED
    pwr_groove = (
        box(0.032, 0.0005, 0.0012, bevel=0.0, center=True)
        .rotate(0.0, 44.0, 0.0)
        .translate(0.1635, Y_DECK_TOP + 0.00004, -0.0985)
    )
    pwr_well = (
        extrude(
            Profile2D.polygon(
                [(-0.0055, -0.0038), (0.0055, -0.0038), (0.0062, 0.0022), (0.0, 0.0052), (-0.0062, 0.0022)],
                fillet=0.001,
            ),
            height=0.0011,
            bevel=0.0002,
            center_y=False,
        )
        .rotate(0.0, -45.0, 0.0)
        .translate(0.1645, Y_DECK_TOP - 0.0002, -0.0975)
    )
    pwr_led = cylinder(0.00095, 0.0005, segments=12, center=False).translate(0.1645, Y_DECK_TOP + 0.00075, -0.0975)
    scene.add(
        "power_button_accent",
        MeshData.combine([pwr_groove, pwr_well]),
        material=m_bezel,
        parent="base_upper_deck",
        allow_overlap_with={"base_upper_deck", "power_button_led"},
    )
    scene.add(
        "power_button_led",
        pwr_led,
        material=m_power_led,
        parent="power_button_accent",
        allow_overlap_with={"power_button_accent", "base_upper_deck"},
    )

    # Individual Tight-Cropped Left Palmrest Metallic Badges (ZERO gray backdrop border!)
    intel_quad = _textured_quad(0.0175, 0.0175, facing="+y").translate(-0.133, Y_DECK_TOP + 0.00014, 0.062)
    rtx_quad = _textured_quad(0.0175, 0.0175, facing="+y").translate(-0.111, Y_DECK_TOP + 0.00014, 0.062)
    scene.add(
        "sticker_intel",
        intel_quad,
        material=m_intel_sticker,
        parent="base_upper_deck",
        tags={"open"},
        allow_overlap_with={"base_upper_deck"},
    )
    scene.add(
        "sticker_rtx",
        rtx_quad,
        material=m_rtx_sticker,
        parent="base_upper_deck",
        tags={"open"},
        allow_overlap_with={"base_upper_deck"},
    )
    # Subtle micro-embossed metallic HDMI bar beneath Intel sticker
    hdmi_bars = [
        box(0.013, 0.00022, 0.0012).translate(-0.133, Y_DECK_TOP + 0.00008, 0.077),
    ]
    scene.add(
        "palmrest_hdmi_badge",
        MeshData.combine(hdmi_bars),
        material=m_silver_text,
        parent="base_upper_deck",
        allow_overlap_with={"base_upper_deck"},
    )

    # -----------------------------------------------------------------------
    # Layer 3: Full 84-Key 3D Backlit Keyboard + Crisp Translucent Cyan WASD
    # -----------------------------------------------------------------------
    (
        kb_rim_mesh,
        kb_std_body_mesh,
        kb_std_top_mesh,
        kb_wasd_body_mesh,
        kb_wasd_top_mesh,
        m_kb_rim,
        m_kb_cap_dark,
        m_kb_wasd_body,
        m_kb_std_top,
        m_kb_wasd_top,
    ) = _build_keyboard_meshes_and_materials(Y_WELL_FLOOR)

    scene.add(
        "keyboard_led_rims",
        kb_rim_mesh,
        material=m_kb_rim,
        parent="keyboard_well_liner",
        allow_overlap_with={"keyboard_well_liner", "base_upper_deck", "keyboard_keycaps", "keyboard_wasd_keys"},
    )
    scene.add(
        "keyboard_keycaps",
        kb_std_body_mesh,
        material=m_kb_cap_dark,
        parent="keyboard_led_rims",
        allow_overlap_with={"keyboard_led_rims", "keyboard_well_liner", "keyboard_legends"},
    )
    scene.add(
        "keyboard_legends",
        kb_std_top_mesh,
        material=m_kb_std_top,
        parent="keyboard_keycaps",
        tags={"open"},
        allow_overlap_with={"keyboard_keycaps"},
    )
    scene.add(
        "keyboard_wasd_keys",
        kb_wasd_body_mesh,
        material=m_kb_wasd_body,
        parent="keyboard_led_rims",
        allow_overlap_with={"keyboard_led_rims", "keyboard_well_liner", "keyboard_wasd_legends"},
    )
    scene.add(
        "keyboard_wasd_legends",
        kb_wasd_top_mesh,
        material=m_kb_wasd_top,
        parent="keyboard_wasd_keys",
        tags={"open"},
        allow_overlap_with={"keyboard_wasd_keys"},
    )

    # -----------------------------------------------------------------------
    # Layer 2 Internals: Heatsink Fins, Angled Louvers, Hollow Port Shells,
    # Bright Blue USB 3.2 Tongues, Gold 3.5mm Rings & Speaker Slats!
    # -----------------------------------------------------------------------
    cavity_parts: list[MeshData] = []
    steel_parts: list[MeshData] = []
    usb_blue_parts: list[MeshData] = []
    gold_parts: list[MeshData] = []
    fin_parts: list[MeshData] = []
    louver_parts: list[MeshData] = []

    def _add_hollow_usb_a(side: str, z_pos: float) -> None:
        sx = -1.0 if side == "left" else 1.0
        x_edge = sx * (W * 0.5)
        # Hollow metallic rectangular bezel frame (top, bottom, front, back walls — NEVER blocks interior!)
        steel_parts.append(box(0.0050, 0.0005, 0.0132).translate(x_edge - sx * 0.0028, Y_PORT + 0.0024, z_pos))
        steel_parts.append(box(0.0050, 0.0005, 0.0132).translate(x_edge - sx * 0.0028, Y_PORT - 0.0024, z_pos))
        steel_parts.append(box(0.0050, 0.0052, 0.0006).translate(x_edge - sx * 0.0028, Y_PORT, z_pos + 0.0064))
        steel_parts.append(box(0.0050, 0.0052, 0.0006).translate(x_edge - sx * 0.0028, Y_PORT, z_pos - 0.0064))
        # Dark recessed back wall deep inside cavity (6mm in!)
        cavity_parts.append(box(0.0012, 0.0046, 0.0124).translate(x_edge - sx * 0.0062, Y_PORT, z_pos))
        # Signature bright USB 3.2 BLUE plastic wafer tongue extending close to outer rim (unmistakably visible!)
        usb_blue_parts.append(
            box(0.0050, 0.0014, 0.0110, bevel=0.0001).translate(x_edge - sx * 0.0034, Y_PORT + 0.0009, z_pos)
        )

    # --- LEFT SIDE INTERNALS (X = -W/2) ---
    # 1. Rear-left slanted decorative grooves
    for i in range(4):
        gz = -0.104 + i * 0.0052
        cavity_parts.append(box(0.0012, 0.0072, 0.0015).rotate(22.0, 0.0, 0.0).translate(lx + 0.0002, Y_PORT - 0.0005, gz))
    # 2. Left open thermal exhaust: deep dark plenum backwall + 18 gleaming metallic heatsink fins + 9 angled chassis louvers!
    cavity_parts.append(box(0.0015, 0.0064, 0.0620).translate(lx + 0.0085, Y_PORT - 0.0004, -0.052))
    for i in range(18):
        fz = -0.080 + i * (0.056 / 17.0)
        fin_parts.append(box(0.0055, 0.0052, 0.0007).translate(lx + 0.0052, Y_PORT - 0.0004, fz))
    for i in range(9):
        lz = -0.078 + i * (0.052 / 8.0)
        louver_parts.append(
            box(0.0022, 0.0072, 0.0017, bevel=0.0002).rotate(22.0, 0.0, 0.0).translate(lx + 0.0012, Y_PORT - 0.0004, lz)
        )
    # 3. Circular DC-in barrel jack: hollow steel outer ring + deep black bore + gleaming center power pin!
    dc_ring = extrude(Profile2D.ring(0.0032, 0.0022, segments=20), height=0.0024, center_y=True)
    steel_parts.append(dc_ring.rotate(0.0, 0.0, 90.0).translate(lx + 0.0014, Y_PORT, -0.008))
    cavity_parts.append(cylinder(0.0022, 0.0015, segments=16).rotate(0.0, 0.0, 90.0).translate(lx + 0.0064, Y_PORT, -0.008))
    steel_parts.append(cylinder(0.00075, 0.0052, segments=10).rotate(0.0, 0.0, 90.0).translate(lx + 0.0038, Y_PORT, -0.008))
    # 4. Left USB 3.2 Type-A (blue tongue!)
    _add_hollow_usb_a("left", 0.015)
    # 5. Battery/Charging pinhole LED
    scene.add(
        "charging_status_led",
        cylinder(0.00075, 0.0008, segments=10).rotate(0.0, 0.0, 90.0).translate(lx - 0.0001, Y_PORT + 0.0008, 0.032),
        material=m_charge_led,
        parent="base_lower_tub",
        allow_overlap_with={"base_lower_tub"},
    )
    # 6. Front-left textured cheek strip
    for i in range(10):
        cz = 0.056 + i * 0.0052
        cavity_parts.append(box(0.0010, 0.0012, 0.0036).translate(lx + 0.0014, Y_PORT - 0.0025, cz))
        cavity_parts.append(box(0.0010, 0.0012, 0.0036).translate(lx + 0.0016, Y_PORT - 0.0042, cz + 0.0015))

    # --- RIGHT SIDE INTERNALS (X = +W/2) ---
    for i in range(10):
        cz = 0.056 + i * 0.0052
        cavity_parts.append(box(0.0010, 0.0012, 0.0036).translate(rx - 0.0014, Y_PORT - 0.0025, cz))
        cavity_parts.append(box(0.0010, 0.0012, 0.0036).translate(rx - 0.0016, Y_PORT - 0.0042, cz + 0.0015))
    # 2. Separate 3.5mm Headphone-out & Mic-in jacks w/ hollow polished GOLD rings (real dark bore inside!)
    gold_ring_mesh = extrude(Profile2D.ring(0.0028, 0.0017, segments=20), height=0.0024, center_y=True)
    for jz in (0.022, 0.009):
        gold_parts.append(gold_ring_mesh.rotate(0.0, 0.0, 90.0).translate(rx - 0.0012, Y_PORT, jz))
        cavity_parts.append(cylinder(0.0018, 0.0014, segments=14).rotate(0.0, 0.0, 90.0).translate(rx - 0.0062, Y_PORT, jz))
    # 3. 2x Right USB 3.2 Type-A ports (blue tongues!)
    _add_hollow_usb_a("right", -0.010)
    _add_hollow_usb_a("right", -0.029)
    # 4. Hollow USB Type-C (DisplayPort) port w/ central metallic wafer tongue
    usbc_ring = extrude(Profile2D.stadium(0.0092, 0.0032, segments=16).subtract(Profile2D.stadium(0.0078, 0.0020, segments=16)), height=0.0032, center_y=True)
    steel_parts.append(usbc_ring.rotate(0.0, 90.0, 90.0).translate(rx - 0.0016, Y_PORT, -0.049))
    cavity_parts.append(box(0.0012, 0.0026, 0.0080).translate(rx - 0.0058, Y_PORT, -0.049))
    steel_parts.append(box(0.0042, 0.0006, 0.0058).translate(rx - 0.0032, Y_PORT, -0.049))
    # 5. Hollow RJ-45 Gigabit LAN port w/ hinged drop-down lower jaw & 8 gleaming gold pins inside!
    cavity_parts.append(box(0.0015, 0.0064, 0.0144).translate(rx - 0.0095, Y_PORT - 0.0008, -0.072))
    louver_parts.append(box(0.0022, 0.0016, 0.0148, bevel=0.0003).translate(rx - 0.0010, Y_PORT - 0.0036, -0.072))
    for pi in range(8):
        gold_parts.append(box(0.0038, 0.0005, 0.0006).translate(rx - 0.0048, Y_PORT + 0.0018, -0.0772 + pi * 0.0015))
    # 6. Kensington Security Lock backstop
    cavity_parts.append(box(0.0015, 0.0032, 0.0072).translate(rx - 0.0062, Y_PORT, -0.103))

    # --- REAR EDGE INTERNALS (Z = -D/2) ---
    # 1. Hollow full-size trapezoidal HDMI port (thin metallic bezel + deep dark bore + center PCB contact tongue!)
    hdmi_out = Profile2D.polygon(
        [(-0.0076, 0.0026), (0.0076, 0.0026), (0.0076, -0.0008), (0.0054, -0.0026), (-0.0054, -0.0026), (-0.0076, -0.0008)]
    )
    hdmi_frame = extrude(hdmi_out.subtract(hdmi_out.scale(0.84)), height=0.0040, center_y=True)
    steel_parts.append(hdmi_frame.rotate(90.0, 0.0, 0.0).translate(0.022, Y_PORT + 0.0002, rz + 0.0022))
    cavity_parts.append(box(0.0138, 0.0044, 0.0015).translate(0.022, Y_PORT + 0.0002, rz + 0.0076))
    steel_parts.append(box(0.0108, 0.0009, 0.0046).translate(0.022, Y_PORT + 0.0002, rz + 0.0040))

    # 2. Rear slanted decorative grooves
    for i in range(10):
        gx = -0.006 - i * 0.0056
        cavity_parts.append(box(0.0015, 0.0070, 0.0012).rotate(0.0, 0.0, -24.0).translate(gx, Y_PORT - 0.0003, rz + 0.0003))
    # 3. Wide Rear Thermal Exhaust Bay: deep dark backwall + 24 metallic heatsink fins + 12 slanted chassis louvers!
    cavity_parts.append(box(0.080, 0.0068, 0.0015).translate(-0.108, Y_PORT - 0.0004, rz + 0.0086))
    for i in range(24):
        fx = -0.145 + i * (0.074 / 23.0)
        fin_parts.append(box(0.0007, 0.0056, 0.0055).translate(fx, Y_PORT - 0.0004, rz + 0.0052))
    for i in range(12):
        lx_v = -0.144 + i * (0.072 / 11.0)
        louver_parts.append(
            box(0.0018, 0.0074, 0.0022, bevel=0.0002).rotate(0.0, 0.0, -24.0).translate(lx_v, Y_PORT - 0.0004, rz + 0.0012)
        )

    # --- FRONT BEVELED DUAL SPEAKER GRILLE SLATS (flush inside CSG-carved speaker bays!) ---
    for sx in (-1.0, 1.0):
        sp_x = sx * 0.106
        cavity_parts.append(
            box(0.072, 0.0032, 0.0015).rotate(36.0, 0.0, 0.0).translate(sp_x, Y_FOOT + 0.0042, fz_edge - 0.0095)
        )
        for slat in range(3):
            louver_parts.append(
                box(0.072, 0.0007, 0.0020)
                .rotate(36.0, 0.0, 0.0)
                .translate(sp_x, Y_FOOT + 0.0024 + slat * 0.0011, fz_edge - 0.0068 + slat * 0.0008)
            )

    scene.add(
        "io_vent_cavities",
        MeshData.combine(cavity_parts),
        material=m_cavity,
        parent="base_lower_tub",
        allow_overlap_with={"base_lower_tub", "base_upper_deck", "io_port_shields", "io_usb_blue", "io_audio_gold", "heatsink_fins", "vent_louvers"},
    )
    scene.add(
        "io_port_shields",
        MeshData.combine(steel_parts),
        material=m_port_steel,
        parent="io_vent_cavities",
        allow_overlap_with={"base_lower_tub", "base_upper_deck", "io_vent_cavities", "io_usb_blue"},
    )
    scene.add(
        "io_usb_blue",
        MeshData.combine(usb_blue_parts),
        material=m_usb_blue,
        parent="io_port_shields",
        allow_overlap_with={"io_port_shields", "io_vent_cavities", "base_lower_tub"},
    )
    scene.add(
        "io_audio_gold",
        MeshData.combine(gold_parts),
        material=m_gold,
        parent="io_vent_cavities",
        allow_overlap_with={"io_vent_cavities", "base_lower_tub", "io_port_shields"},
    )
    scene.add(
        "heatsink_fins",
        MeshData.combine(fin_parts),
        material=m_heatsink,
        parent="io_vent_cavities",
        allow_overlap_with={"io_vent_cavities", "base_lower_tub", "vent_louvers"},
    )
    scene.add(
        "vent_louvers",
        MeshData.combine(louver_parts),
        material=m_cosmos_tub,
        parent="io_vent_cavities",
        allow_overlap_with={"io_vent_cavities", "base_lower_tub", "heatsink_fins"},
    )

    # -----------------------------------------------------------------------
    # Layer 1C: Wide Drop-Down Barrel Hinge Assembly (flush seamless rear corners!)
    # -----------------------------------------------------------------------
    hinge_bar = (
        cylinder(0.0054, 0.312, segments=28, bevel=0.0008, bevel_segs=2, center=True)
        .rotate(0.0, 0.0, 90.0)
        .translate(0.0, HINGE_Y, HINGE_Z)
    )
    clutch_meshes = [
        box(0.022, 0.0072, 0.011, bevel=0.0008).translate(sx * 0.132, HINGE_Y - 0.0024, HINGE_Z + 0.001)
        for sx in (-1.0, 1.0)
    ]
    scene.add(
        "hinge_barrel",
        MeshData.combine([hinge_bar] + clutch_meshes),
        material=m_hinge_metal,
        parent="base_upper_deck",
        allow_overlap_with={"base_upper_deck", "base_lower_tub", "lid_shell", "lid_bezel_frame"},
    )

    # -----------------------------------------------------------------------
    # Layer 1D: Brushed Aluminum Display Lid, Narrow Bezels, Webcam & 15.6" Screen
    # -----------------------------------------------------------------------
    LID_H = 0.2380
    LID_T = 0.0056
    SCR_W = 0.3442
    SCR_H = 0.1936
    SCR_Y0 = 0.0320
    SCR_CY = SCR_Y0 + SCR_H * 0.5

    lid_xform = mat4_translate(0.0, HINGE_Y, HINGE_Z) @ mat4_rotate_euler(OPEN_TILT_DEG, 0.0, 0.0)

    lid_outline = Profile2D.polygon(
        [
            (-W * 0.5 + 0.021, 0.001),
            (W * 0.5 - 0.021, 0.001),
            (W * 0.5 - 0.021, 0.0075),
            (W * 0.5, 0.0075),
            (W * 0.5, LID_H - 0.004),
            (0.068, LID_H),
            (0.048, LID_H + 0.0032),
            (-0.048, LID_H + 0.0032),
            (-0.068, LID_H),
            (-W * 0.5, LID_H - 0.004),
            (-W * 0.5, 0.0075),
            (-W * 0.5 + 0.021, 0.0075),
        ],
        fillet=0.0032,
        corner_segs=4,
    )
    lid_shell_raw = extrude(lid_outline, height=LID_T - 0.0014, bevel=0.0010, bevel_segs=2, center_y=False)
    lid_shell_loc = lid_shell_raw.rotate(-90.0, 0.0, 0.0).translate(0.0, 0.0, -0.0014)
    scene.add(
        "lid_shell",
        lid_shell_loc.transform(lid_xform),
        material=m_cosmos_alu,
        parent="hinge_barrel",
        allow_overlap_with={"hinge_barrel", "lid_bezel_frame", "lid_back_panel"},
    )

    lid_back_loc = _textured_quad(W - 0.008, LID_H - 0.015, facing="-z").translate(0.0, LID_H * 0.5 + 0.004, -LID_T - 0.00018)
    scene.add(
        "lid_back_panel",
        lid_back_loc.transform(lid_xform),
        material=m_lid_back,
        parent="lid_shell",
        tags={"open"},
        allow_overlap_with={"lid_shell"},
    )

    bezel_slab = (
        extrude(lid_outline.offset(-0.0008), height=0.0020, bevel=0.0004, bevel_segs=1, center_y=False)
        .rotate(-90.0, 0.0, 0.0)
        .translate(0.0, 0.0, 0.0002)
    )
    screen_window_cut = box(SCR_W, SCR_H, 0.0060, bevel=0.0).translate(0.0, SCR_CY, -0.0005)
    bezel_frame_loc = csg_subtract(bezel_slab, screen_window_cut)
    scene.add(
        "lid_bezel_frame",
        bezel_frame_loc.transform(lid_xform),
        material=m_bezel,
        parent="lid_shell",
        allow_overlap_with={"lid_shell", "hinge_barrel", "display_screen", "chin_msi_logo", "webcam_assembly", "lid_rubber_bumpers"},
    )

    screen_loc = _textured_quad(SCR_W + 0.0012, SCR_H + 0.0012, facing="+z").translate(0.0, SCR_CY, -0.0010)
    scene.add(
        "display_screen",
        screen_loc.transform(lid_xform),
        material=m_screen,
        parent="lid_bezel_frame",
        tags={"open"},
        allow_overlap_with={"lid_bezel_frame", "lid_shell"},
    )

    # Full-width seamless lower chin with crisp metallic italic `msi` wordmark (ZERO patch edges!)
    chin_loc = _textured_quad(W - 0.048, 0.022, facing="+z").translate(0.0, SCR_Y0 * 0.52, 0.00032)
    scene.add(
        "chin_msi_logo",
        chin_loc.transform(lid_xform),
        material=m_chin_logo,
        parent="lid_bezel_frame",
        tags={"open"},
        allow_overlap_with={"lid_bezel_frame"},
    )

    # Top-Bezel 720p HD Webcam Lens + Metallic Ring + Dual Mic Pinholes + Status LED
    cam_y = SCR_Y0 + SCR_H + 0.0085
    cam_ring = cylinder(0.0026, 0.0006, segments=20).rotate(90.0, 0.0, 0.0).translate(0.0, cam_y, 0.00025)
    cam_lens = cylinder(0.0016, 0.0007, segments=16).rotate(90.0, 0.0, 0.0).translate(0.0, cam_y, 0.00038)
    mic_holes = [
        cylinder(0.00065, 0.0006, segments=10).rotate(90.0, 0.0, 0.0).translate(sx * 0.015, cam_y, 0.00025)
        for sx in (-1.0, 1.0)
    ]
    cam_led = cylinder(0.0005, 0.0006, segments=10).rotate(90.0, 0.0, 0.0).translate(0.0055, cam_y, 0.00028)
    scene.add(
        "webcam_assembly",
        MeshData.combine([cam_ring] + mic_holes).transform(lid_xform),
        material=m_cavity,
        parent="lid_bezel_frame",
        allow_overlap_with={"lid_bezel_frame", "webcam_lens"},
    )
    scene.add(
        "webcam_lens",
        MeshData.combine([cam_lens, cam_led]).transform(lid_xform),
        material=m_lens_glass,
        parent="webcam_assembly",
        allow_overlap_with={"webcam_assembly", "lid_bezel_frame"},
    )

    bumpers = [
        box(0.018, 0.0016, 0.0012, bevel=0.0003).translate(sx * 0.148, LID_H - 0.0045, 0.00045)
        for sx in (-1.0, 1.0)
    ]
    scene.add(
        "lid_rubber_bumpers",
        MeshData.combine(bumpers).transform(lid_xform),
        material=m_rubber,
        parent="lid_bezel_frame",
        allow_overlap_with={"lid_bezel_frame"},
    )

    scene.ground_all(0.0)
    return scene


if __name__ == "__main__":
    sc = build()
    print(sc.audit(check_grounding=True).to_compact_text(include_contacts=True))
