"""Deep Visual Inspection Studio: HD PBR Sheets, Isolated Asset Turntables, Asset Catalogs, Free Cameras, Occlusion-Aware Closeups & Custom Tours."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..core.math3d import Vec3Like, as_vec3, normalize
from ..scene.scene import Scene
from .gpu_renderer import HeadlessGPURenderer

_RENDERER_SINGLETON: HeadlessGPURenderer | None = None


def _get_renderer() -> HeadlessGPURenderer:
    global _RENDERER_SINGLETON
    if _RENDERER_SINGLETON is None:
        _RENDERER_SINGLETON = HeadlessGPURenderer()
    return _RENDERER_SINGLETON


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _focus_bounds(scene: Scene, focus: str | None) -> tuple[np.ndarray, float]:
    """Return (center, radius) for whole scene, a named part, a `part.socket`, an InstanceGroup, or a wildcard pattern."""
    if not focus:
        bmin, bmax = scene.bounds()
        c = (bmin + bmax) * 0.5
        r = max(float(np.linalg.norm(bmax - bmin)) * 0.5, 0.04)
        return c, r
    if "." in focus and "*" not in focus:
        pname, sname = focus.split(".", 1)
        p = scene._resolve_part(pname)
        sock = p.world_socket(sname)
        pb0, pb1 = p.world_bounds()
        r = max(float(np.linalg.norm(pb1 - pb0)) * 0.28, 0.035)
        return sock.origin, r
    if focus in scene.parts:
        p = scene.parts[focus]
        pb0, pb1 = p.world_bounds()
        return (pb0 + pb1) * 0.5, max(float(np.linalg.norm(pb1 - pb0)) * 0.5, 0.04)
    # Wildcard match across parts
    p_hits, i_hits = scene.match_names(focus)
    if p_hits:
        mins, maxs = [], []
        for pn in p_hits:
            b0, b1 = scene.parts[pn].world_bounds()
            mins.append(b0)
            maxs.append(b1)
        bmin, bmax = np.vstack(mins).min(axis=0), np.vstack(maxs).max(axis=0)
        return (bmin + bmax) * 0.5, max(float(np.linalg.norm(bmax - bmin)) * 0.5, 0.04)
    if i_hits:
        grp = scene.instances[i_hits[0]]
        if grp.transforms:
            mat = grp.transforms[0]
            tb0, tb1 = grp.template_bounds()
            c_loc = (tb0 + tb1) * 0.5
            c_w = (mat[:3, :3] @ c_loc) + mat[:3, 3]
            r = max(float(np.linalg.norm(tb1 - tb0)) * 0.5, 0.05)
            return c_w, r
    raise KeyError(f"Could not focus on '{focus}'.")


def _pick_unobstructed_dir(
    scene: Scene,
    center: np.ndarray,
    dist: float,
    focus_pattern: str | None,
    candidates: Sequence[tuple[float, float, float]],
    hide: Sequence[str] | None = None,
) -> np.ndarray:
    """Raycast from focus center outward along candidate camera directions and pick the clearest unobstructed viewpoint!"""
    ignore: list[str] = list(hide or [])
    if focus_pattern:
        base_f = focus_pattern.split(".", 1)[0]
        ignore.append(base_f)
    best_dir = normalize(as_vec3(candidates[0]))
    best_clear = -1.0
    for cand in candidates:
        d = normalize(as_vec3(cand))
        hit = scene.raycast(center + d * (dist * 0.04), d, max_dist=dist * 0.98, ignore=ignore)
        if not hit["hit"]:
            return d
        if float(hit["distance_m"]) > best_clear:
            best_clear = float(hit["distance_m"])
            best_dir = d
    return best_dir


def _cam_dist(radius: float, fov_deg: float = 38.0, zoom: float = 1.0) -> float:
    return (radius / math.sin(math.radians(fov_deg * 0.5))) * 0.92 / max(zoom, 0.2)


def _draw_panel_label(img: Image.Image, label: str, font: ImageFont.ImageFont, sublabel: str = "") -> None:
    draw = ImageDraw.Draw(img, "RGBA")
    pad_x, pad_y = 9, 5
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle([10, 10, 10 + tw + pad_x * 2, 10 + th + pad_y * 2], fill=(10, 14, 22, 205), outline=(92, 132, 178, 195))
    draw.text((10 + pad_x, 10 + pad_y), label, fill=(236, 245, 255, 255), font=font)
    if sublabel:
        w, h = img.size
        sb = draw.textbbox((0, 0), sublabel, font=font)
        sw, sh = sb[2] - sb[0], sb[3] - sb[1]
        draw.rectangle([10, h - sh - pad_y * 2 - 10, 10 + sw + pad_x * 2, h - 10], fill=(10, 14, 22, 195))
        draw.text((10 + pad_x, h - sh - pad_y - 10), sublabel, fill=(175, 205, 235, 255), font=font)


def _annotate_minimap_grid(img: Image.Image, center: np.ndarray, half_h: float, font: ImageFont.ImageFont) -> None:
    w, h = img.size
    aspect = w / max(h, 1)
    half_w = half_h * aspect
    x0, x1 = center[0] - half_w, center[0] + half_w
    z0, z1 = center[2] - half_h, center[2] + half_h

    span = max(2.0 * half_w, 2.0 * half_h)
    steps = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0]
    step = min(steps, key=lambda s: abs(span / s - 8.0))

    draw = ImageDraw.Draw(img, "RGBA")
    gx = math.ceil(x0 / step) * step
    while gx <= x1:
        px = int(round((gx - x0) / max(x1 - x0, 1e-6) * w))
        draw.line([(px, 0), (px, h)], fill=(220, 235, 255, 65), width=1)
        draw.text((px + 3, h - 19), f"X={gx:g}m", fill=(235, 245, 255, 230), font=font)
        gx += step

    gz = math.ceil(z0 / step) * step
    while gz <= z1:
        py = int(round((gz - z0) / max(z1 - z0, 1e-6) * h))
        draw.line([(0, py), (w, py)], fill=(220, 235, 255, 65), width=1)
        draw.text((6, py + 2), f"Z={gz:g}m", fill=(235, 245, 255, 230), font=font)
        gz += step

    draw.rectangle([w - 64, 10, w - 10, 36], fill=(12, 16, 24, 215), outline=(125, 211, 252, 225))
    draw.text((w - 56, 15), "N (-Z)", fill=(125, 211, 252, 255), font=font)


def _compose_grid(
    imgs: list[Image.Image],
    cols: int,
    rows: int,
    header_text: str,
    legend: list[tuple[str, tuple[float, float, float], int]] | None = None,
) -> Image.Image:
    tw, th = imgs[0].size
    font_hdr = _load_font(16)
    font_lbl = _load_font(13)
    font_leg = _load_font(12)

    header_h = 42
    gap = 4
    legend_w = 250 if legend else 0
    sheet_w = cols * tw + (cols - 1) * gap + legend_w
    sheet_h = header_h + rows * th + (rows - 1) * gap

    canvas = Image.new("RGB", (sheet_w, sheet_h), (12, 16, 23))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, sheet_w, header_h - 1], fill=(16, 22, 32))
    draw.line([(0, header_h - 1), (sheet_w, header_h - 1)], fill=(64, 92, 128), width=1)
    draw.text((14, 12), header_text, fill=(222, 238, 255), font=font_hdr)

    for idx, im in enumerate(imgs):
        r_i = idx // cols
        c_i = idx % cols
        canvas.paste(im, (c_i * (tw + gap), header_h + r_i * (th + gap)))

    if legend:
        lx = cols * tw + (cols - 1) * gap
        draw.rectangle([lx, header_h, sheet_w, sheet_h], fill=(15, 19, 28))
        draw.line([(lx, header_h), (lx, sheet_h)], fill=(64, 92, 128), width=1)
        draw.text((lx + 12, header_h + 10), "PART LEGEND", fill=(125, 211, 252), font=font_lbl)
        y_cur = header_h + 36
        for pname, col_rgb, _tris in legend:
            if y_cur > sheet_h - 22:
                draw.text((lx + 12, y_cur), f"... {len(legend)} total", fill=(150, 165, 185), font=font_leg)
                break
            rgb_u8 = tuple(int(np.clip(v * 255, 0, 255)) for v in col_rgb)
            draw.rectangle([lx + 12, y_cur + 2, lx + 26, y_cur + 14], fill=rgb_u8, outline=(220, 225, 235))
            short_name = pname if len(pname) <= 22 else (pname[:20] + "..")
            draw.text((lx + 34, y_cur), short_name, fill=(225, 234, 245), font=font_leg)
            y_cur += 20
    return canvas


def render_isolate_sheet(
    scene: Scene,
    path: str | Path,
    target: str | Sequence[str],
    tile_size: tuple[int, int] = (768, 576),
    lighting: str = "studio",
    zoom: float = 1.05,
) -> Path:
    """Isolate a single Part, wildcard group (`cottage_west_*`), or ONE canonical InstanceGroup template (`pine_forest`, `stadium_seats`) and render an HD 2x2 studio turntable!"""
    sub = scene.isolated_scene(target, center_origin=True)
    extra_meta = ""
    if isinstance(target, str) and target in scene.instances:
        grp = scene.instances[target]
        extra_meta = f" | INSTANCES: {grp.instance_count:,} | {grp.triangles_per_instance:,} tris/inst"
    return render_sheet(
        sub,
        path,
        mode="pbr",
        layout="2x2",
        zoom=zoom,
        tile_size=tile_size,
        lighting=lighting,
        show_ground=True,
        header_suffix=f"ISOLATED ({target}){extra_meta}",
    )


def render_catalog_sheet(
    scene: Scene,
    path: str | Path,
    items: Sequence[str] | None = None,
    tile_size: tuple[int, int] = (680, 520),
    lighting: str = "studio",
) -> Path:
    """Render an HD Asset Inspection Catalog showing EVERY instanced template (and/or specified sub-assemblies) isolated side-by-side!"""
    renderer = _get_renderer()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    targets: list[str] = list(items) if items else list(scene.instances.keys())
    if not targets:
        # Fallback: pick up to 6 largest named parts
        targets = [p.name for p in sorted(scene.parts.values(), key=lambda x: -x.mesh.triangle_count)[:6]]

    tw, th = int(tile_size[0]), int(tile_size[1])
    font_lbl = _load_font(13)
    imgs: list[Image.Image] = []

    for tgt in targets:
        sub = scene.isolated_scene(tgt, center_origin=True)
        b0, b1 = sub.bounds()
        c = (b0 + b1) * 0.5
        sz = b1 - b0
        r = max(float(np.linalg.norm(sz)) * 0.5, 0.04)
        dist = _cam_dist(r, fov_deg=36.0, zoom=1.02)
        eye = c + normalize(np.array([0.74, 0.42, 0.84])) * dist
        v_imgs, _ = renderer.render_views(
            sub,
            [{"eye": eye, "target": c, "up": (0, 1, 0), "fov": 36.0, "mode": "pbr", "show_ground": True}],
            width=tw,
            height=th,
            mode="pbr",
            lighting=lighting,
        )
        im = v_imgs[0]
        if tgt in scene.instances:
            grp = scene.instances[tgt]
            sub_txt = f"{sz[0]:.2f}x{sz[1]:.2f}x{sz[2]:.2f}m | x{grp.instance_count:,} | {grp.triangles_per_instance:,} tris"
        else:
            sub_txt = f"{sz[0]:.2f}x{sz[1]:.2f}x{sz[2]:.2f}m | {sub.total_triangles():,} tris"
        _draw_panel_label(im, f"ASSET: {tgt}", font_lbl, sublabel=sub_txt)
        imgs.append(im)

    cols = min(3, max(1, len(imgs)))
    if len(imgs) == 4:
        cols = 2
    rows = math.ceil(len(imgs) / cols)
    # Pad grid if incomplete
    while len(imgs) < cols * rows:
        imgs.append(Image.new("RGB", (tw, th), (14, 18, 26)))

    hdr = f"MESHWORK  |  {scene.name}  |  ASSET INSPECTION CATALOG ({len(targets)} items)"
    canvas = _compose_grid(imgs, cols=cols, rows=rows, header_text=hdr)
    canvas.save(out)
    return out


def render_camera_shot(
    scene: Scene,
    path: str | Path,
    eye: Vec3Like,
    target: Vec3Like,
    fov: float = 42.0,
    resolution: tuple[int, int] = (1200, 860),
    mode: str = "pbr",
    lighting: str = "studio",
    label: str = "CAMERA POV",
    hide: Sequence[str] | None = None,
    solo: Sequence[str] | None = None,
    show_ground: bool = True,
) -> Path:
    """Render a single high-resolution custom camera shot from ANY 3D point (pitch level, spectator seat, street level, aerial)."""
    renderer = _get_renderer()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = int(resolution[0]), int(resolution[1])
    imgs, _ = renderer.render_views(
        scene,
        [{"eye": eye, "target": target, "up": (0.0, 1.0, 0.0), "fov": fov, "mode": mode, "show_ground": show_ground}],
        width=w,
        height=h,
        mode=mode,
        lighting=lighting,
        hide=hide,
        solo=solo,
    )
    im = imgs[0]
    e = as_vec3(eye)
    t = as_vec3(target)
    _draw_panel_label(
        im,
        label,
        _load_font(14),
        sublabel=f"eye=({e[0]:.1f},{e[1]:.1f},{e[2]:.1f}) -> target=({t[0]:.1f},{t[1]:.1f},{t[2]:.1f}) fov={fov:g}°",
    )
    im.save(out)
    return out


def render_tour_sheet(
    scene: Scene,
    path: str | Path,
    shots: Sequence[dict[str, Any]],
    cols: int = 2,
    tile_size: tuple[int, int] = (800, 580),
    lighting: str = "studio",
    title: str = "MULTI-ANGLE INSPECTION TOUR",
) -> Path:
    """Render an HD custom multi-shot inspection storyboard!

    Each shot dict supports: `label`, `eye`, `target`, optional `fov`, `mode`, `lighting`, `hide`, `solo`, `show_ground`.
    """
    renderer = _get_renderer()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tw, th = int(tile_size[0]), int(tile_size[1])
    font_lbl = _load_font(14)

    # Group consecutive shots sharing (hide, solo, lighting) for maximum GPU batching speed
    imgs: list[Image.Image] = []
    for sh in shots:
        s_light = str(sh.get("lighting", lighting))
        s_mode = str(sh.get("mode", "pbr"))
        s_hide = sh.get("hide")
        s_solo = sh.get("solo")
        v_imgs, _ = renderer.render_views(
            scene,
            [
                {
                    "eye": sh["eye"],
                    "target": sh["target"],
                    "up": sh.get("up", (0.0, 1.0, 0.0)),
                    "fov": float(sh.get("fov", 42.0)),
                    "ortho": bool(sh.get("ortho", False)),
                    "ortho_half_h": float(sh.get("ortho_half_h", 10.0)),
                    "mode": s_mode,
                    "show_ground": bool(sh.get("show_ground", True)),
                }
            ],
            width=tw,
            height=th,
            mode=s_mode,
            lighting=s_light,
            hide=s_hide,
            solo=s_solo,
        )
        im = v_imgs[0]
        lbl = str(sh.get("label", "SHOT"))
        sub_txt = f"hide={s_hide}" if s_hide else (f"solo={s_solo}" if s_solo else "")
        _draw_panel_label(im, lbl, font_lbl, sublabel=sub_txt)
        imgs.append(im)

    cols = max(1, min(int(cols), len(imgs)))
    rows = math.ceil(len(imgs) / cols)
    while len(imgs) < cols * rows:
        imgs.append(Image.new("RGB", (tw, th), (14, 18, 26)))

    b0, b1 = scene.bounds()
    dims = b1 - b0
    hdr = (
        f"MESHWORK  |  {scene.name}  |  {title}"
        f"  |  DIMS: {dims[0]:.1f}x{dims[1]:.1f}x{dims[2]:.1f}m"
        f"  |  TRIS: {scene.total_triangles():,}"
    )
    canvas = _compose_grid(imgs, cols=cols, rows=rows, header_text=hdr)
    canvas.save(out)
    return out


SHEET_MODES = ("pbr", "part_id", "wireframe", "xray", "closeup", "isolate", "catalog", "slice", "minimap", "hero")


def render_sheet(
    scene: Scene,
    path: str | Path,
    mode: str = "pbr",
    layout: str = "2x2",
    focus: str | None = None,
    zoom: float = 1.0,
    tile_size: tuple[int, int] = (720, 540),
    slice_axis: str = "x",
    slice_pos: float | None = None,
    lighting: str = "studio",
    show_ground: bool = True,
    shadows: bool = True,
    hide: Sequence[str] | None = None,
    solo: Sequence[str] | None = None,
    items: Sequence[str] | None = None,
    header_suffix: str = "",
) -> Path:
    """Render an annotated HD studio or diagnostic contact sheet to PNG.

    Modes:
    - `"pbr"`: Full HDR Cook-Torrance PBR + Bloom + 2048px PCF Shadows (`2x2` or `3x2` + Part-ID legend)
    - `"part_id"`: Semantic per-part color-coded sheet + legend
    - `"wireframe"`: Clay + crisp wireframe mesh flow
    - `"xray"`: Translucent Fresnel X-Ray for internal joint inspection
    - `"closeup"`: Occlusion-aware HD 2x2 close-up centered on `focus` (part, wildcard, or `part.socket`) + X-Ray pane
    - `"isolate"`: Extracts `focus` (part, wildcard group, or ONE canonical InstanceGroup template!) onto a clean HD 2x2 turntable
    - `"catalog"`: HD side-by-side visual QA board of ALL InstanceGroups (or specified `items`)!
    - `"slice"`: Real-time cross-section cutaway along `slice_axis` at `slice_pos`
    - `"minimap"`: High-res orthographic top-down map with metric X/Z grid & axis labels
    - `"hero"`: Single 1280x960 high-res beauty shot
    """
    if mode not in SHEET_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Use one of: {', '.join(SHEET_MODES)}")
    if layout not in ("2x2", "3x2"):
        raise ValueError(f"Unknown layout '{layout}'. Use 2x2 or 3x2.")
    if mode == "isolate":
        if not focus:
            raise ValueError("mode='isolate' requires `focus` (part name, wildcard 'cottage_*', or InstanceGroup name).")
        return render_isolate_sheet(scene, path, target=focus, tile_size=tile_size, lighting=lighting, zoom=zoom)
    if mode == "catalog":
        return render_catalog_sheet(scene, path, items=items, tile_size=tile_size, lighting=lighting)

    renderer = _get_renderer()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    c, r = _focus_bounds(scene, focus)
    bmin, bmax = scene.bounds()
    dims = bmax - bmin
    dist = _cam_dist(r, fov_deg=36.0, zoom=zoom)
    tw, th = int(tile_size[0]), int(tile_size[1])

    clip_plane = None
    views: list[dict[str, Any]] = []
    labels: list[str] = []
    cols, rows = 2, 2
    add_legend = False

    def _view(label: str, offset_dir: Vec3Like, ortho: bool = False, up=(0.0, 1.0, 0.0), vmode: str | None = None, z_mul: float = 1.0) -> None:
        d_vec = normalize(as_vec3(offset_dir))
        cfg: dict[str, Any] = {
            "eye": c + d_vec * (dist / z_mul),
            "target": c,
            "up": up,
            "ortho": ortho,
            "ortho_half_h": (r * 1.15) / max(zoom * z_mul, 0.2),
            "show_ground": show_ground,
        }
        if vmode is not None:
            cfg["mode"] = vmode
        views.append(cfg)
        labels.append(label)

    if mode == "hero":
        cols, rows = 1, 1
        tw, th = max(tw, 1280), max(th, 920)
        _view("HERO 3/4", (0.76, 0.46, 0.84), ortho=False, vmode="pbr")
    elif mode == "minimap":
        cols, rows = 1, 1
        tw, th = 1080, 1080
        half_span = max(float(dims[0]), float(dims[2])) * 0.56 / max(zoom, 0.25)
        views.append(
            {
                "eye": c + np.array([0.0, max(float(dims[1]) * 3.0 + half_span * 2.0, 5.0), 0.0]),
                "target": c,
                "up": (0.0, 0.0, -1.0),
                "ortho": True,
                "ortho_half_h": half_span,
                "mode": "pbr",
                "show_ground": False,
            }
        )
        labels.append("MINIMAP (TOP-DOWN ORTHO)")
    elif mode == "closeup":
        cols, rows = 2, 2
        f_lbl = focus or "CENTER"
        # Raycast occlusion check so nearby walls/roofs don't block the hero closeup angle!
        hero_cands = [
            (0.68, 0.56, 0.78),
            (-0.68, 0.56, 0.78),
            (0.68, 0.56, -0.78),
            (-0.68, 0.56, -0.78),
            (0.45, 0.85, 0.45),
        ]
        best_hero = _pick_unobstructed_dir(scene, c, dist, focus, hero_cands, hide=hide)
        _view(f"CLOSEUP HERO ({f_lbl})", best_hero, vmode="pbr", z_mul=1.08)
        _view(f"CLOSEUP FRONT ({f_lbl})", (0.0, 0.16, 1.0), ortho=True, vmode="pbr", z_mul=1.08)
        _view(f"CLOSEUP SIDE ({f_lbl})", (1.0, 0.16, 0.0), ortho=True, vmode="pbr", z_mul=1.08)
        _view(f"CLOSEUP X-RAY ({f_lbl})", best_hero, vmode="xray", z_mul=1.08)
    elif mode == "slice":
        cols, rows = 2, 1
        ax_idx = {"x": 0, "y": 1, "z": 2}[slice_axis.lower()]
        pos = float(c[ax_idx]) if slice_pos is None else float(slice_pos)
        n_vec = [0.0, 0.0, 0.0]
        n_vec[ax_idx] = 1.0
        clip_plane = (tuple(n_vec), pos)
        if slice_axis.lower() == "x":
            _view(f"SLICE X={pos:.3f}m (ORTHO)", (1.0, 0.0, 0.0), ortho=True, vmode="pbr")
            _view(f"SLICE X={pos:.3f}m (3/4)", (0.82, 0.35, 0.60), ortho=False, vmode="pbr")
        elif slice_axis.lower() == "y":
            _view(f"SLICE Y={pos:.3f}m (TOP)", (0.0, 1.0, 0.001), ortho=True, up=(0.0, 0.0, -1.0), vmode="pbr")
            _view(f"SLICE Y={pos:.3f}m (3/4)", (0.65, 0.75, 0.65), ortho=False, vmode="pbr")
        else:
            _view(f"SLICE Z={pos:.3f}m (ORTHO)", (0.0, 0.0, 1.0), ortho=True, vmode="pbr")
            _view(f"SLICE Z={pos:.3f}m (3/4)", (0.55, 0.35, 0.85), ortho=False, vmode="pbr")
    elif layout == "3x2" and mode == "pbr":
        cols, rows = 3, 2
        _view("HERO 3/4", (0.76, 0.46, 0.84), vmode="pbr")
        _view("REAR 3/4", (-0.78, 0.44, -0.80), vmode="pbr")
        _view("FRONT (ORTHO)", (0.0, 0.0, 1.0), ortho=True, vmode="pbr")
        _view("RIGHT (ORTHO)", (1.0, 0.0, 0.0), ortho=True, vmode="pbr")
        _view("TOP (ORTHO)", (0.0, 1.0, 0.001), ortho=True, up=(0.0, 0.0, -1.0), vmode="pbr")
        _view("PART-ID", (0.76, 0.46, 0.84), vmode="part_id")
        add_legend = True
    else:
        cols, rows = 2, 2
        _view("HERO 3/4", (0.76, 0.46, 0.84), vmode=mode)
        _view("FRONT (ORTHO)", (0.0, 0.0, 1.0), ortho=True, vmode=mode)
        _view("RIGHT (ORTHO)", (1.0, 0.0, 0.0), ortho=True, vmode=mode)
        _view("REAR / TOP 3/4", (-0.70, 0.62, -0.70), vmode=mode)
        if mode == "part_id":
            add_legend = True

    imgs, legend = renderer.render_views(
        scene,
        views,
        width=tw,
        height=th,
        mode="pbr" if mode in ("hero", "minimap", "closeup", "slice") else mode,
        lighting=lighting,
        show_ground=show_ground,
        clip_plane=clip_plane,
        shadows=shadows,
        hide=hide,
        solo=solo,
    )

    font_lbl = _load_font(13)
    font_leg = _load_font(12)

    if mode == "minimap":
        _annotate_minimap_grid(imgs[0], c, float(views[0]["ortho_half_h"]), font_leg)

    for im, lbl in zip(imgs, labels):
        _draw_panel_label(im, lbl, font_lbl)

    mode_str = header_suffix or f"MODE: {mode.upper()} ({lighting})"
    hdr_text = (
        f"MESHWORK  |  {scene.name}  |  {mode_str}"
        f"  |  DIMS: {dims[0]:.2f}x{dims[1]:.2f}x{dims[2]:.2f}m"
        f"  |  PARTS: {len(scene.parts)} (+{len(scene.instances)} inst)"
        f"  |  TRIS: {scene.total_triangles():,}"
    )
    canvas = _compose_grid(imgs, cols=cols, rows=rows, header_text=hdr_text, legend=legend if add_legend else None)
    canvas.save(out)
    return out
