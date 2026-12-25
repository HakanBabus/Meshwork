"""Vintage external-horn gramophone, c. 1905-1910 (hero game prop).

Reference class: Victor III style rear-mount disc talking machine (fictional maker "Aurelia").
  * quarter-sawn oak cabinet with fluted corner columns and moulded trim
  * 10 in (254 mm) turntable and record, double-spring motor wound by a side crank
  * tapered tone arm, Exhibition-type sound box, black back bracket
  * brass bell horn (about 0.5 m bell), here the petalled "morning glory" pattern
Sources: victor-victrola.com/victor iii.htm, intertique.com/Victor-III.html
Cabinet size (about 0.36 m square) is an assumption: no source gives it.
Metres, Y up, front = +Z, crank on +X.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from meshwork import *

PI = math.pi
TAU = 2 * math.pi


# ---------------------------------------------------------------- textures
def _rgb(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def _noise(n, cells_x, cells_y, seed):
    """Tileable value noise, n x n."""
    rng = np.random.default_rng(seed)
    g = rng.random((cells_y, cells_x))

    def axis(cells):
        t = np.arange(n) * cells / n
        i = t.astype(int)
        f = t - i
        return i % cells, (i + 1) % cells, f * f * (3 - 2 * f)

    x0, x1, fx = axis(cells_x)
    y0, y1, fy = axis(cells_y)
    a = g[np.ix_(y0, x0)] * (1 - fx) + g[np.ix_(y0, x1)] * fx
    b = g[np.ix_(y1, x0)] * (1 - fx) + g[np.ix_(y1, x1)] * fx
    return a * (1 - fy[:, None]) + b * fy[:, None]


def _fbm(n, cx, cy, seed, octaves=4):
    out, amp, total = 0.0, 1.0, 0.0
    for o in range(octaves):
        out = out + amp * _noise(n, cx << o, cy << o, seed + o)
        total += amp
        amp *= 0.55
    return out / total


def _normal_from_height(h, strength):
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
    dy = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * strength
    n = np.dstack([-dx, -dy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return _rgb(n * 0.5 + 0.5)


def _mr(rough, metal):
    return _rgb(np.dstack([np.ones_like(rough), rough, np.ones_like(rough) * metal]))


def oak_material(name="quarter_sawn_oak", seed=3, tint=(1.0, 1.0, 1.0)):
    n = 1024
    y, x = np.mgrid[0:n, 0:n] / n
    warp = (_fbm(n, 3, 5, seed) - 0.5) * 0.09 + (_fbm(n, 9, 3, seed + 9) - 0.5) * 0.015
    u = y + warp                                              # grain runs along texture u
    rings = 0.5 + 0.5 * np.sin(TAU * (u * 23 + 2.2 * _noise(n, 1, 14, seed + 2)))
    late = rings ** 3
    fibre = _noise(n, 24, 512, seed + 4)
    pores = np.clip((_noise(n, 180, 640, seed + 5) - 0.62) * 4, 0, 1) * (0.35 + 0.65 * late)
    # medullary ray fleck, the signature of quarter-sawn oak
    fleck = _noise(n, 30, 150, seed + 6) * 0.7 + _noise(n, 70, 240, seed + 7) * 0.3
    fleck = np.clip((fleck - 0.58) * 6, 0, 1) * np.clip((_noise(n, 5, 9, seed + 8) - 0.2) * 2.2, 0, 1)
    tone = _fbm(n, 4, 4, seed + 11)
    base = np.array([0.395, 0.232, 0.098]) * np.array(tint)
    col = base * (0.84 + 0.34 * tone)[..., None]
    col = col * (1 - 0.19 * late[..., None]) * (0.90 + 0.20 * fibre)[..., None]
    col = col * (1 - 0.34 * pores[..., None])
    col = col + fleck[..., None] * np.array([0.20, 0.145, 0.072])
    rough = 0.30 + 0.14 * pores + 0.06 * (1 - tone) - 0.05 * fleck
    height = -pores * 0.6 + fibre * 0.08
    return mat_from_textures(name, _rgb(col), _mr(rough, 0.0), _normal_from_height(height, 0.55))


def brass_material(name, seed=21, base=(0.86, 0.63, 0.27), tarnish=1.0, rough=0.24):
    n = 1024
    blotch = _fbm(n, 4, 4, seed, 5)
    patina = np.clip((blotch - 0.52) * 3.4, 0, 1) * tarnish
    speck = np.clip((_noise(n, 300, 300, seed + 7) - 0.78) * 5, 0, 1) * tarnish
    brush = _noise(n, 512, 6, seed + 3)
    col = np.array(base) * (0.93 + 0.12 * _fbm(n, 9, 9, seed + 5))[..., None]
    col = col * (1 - patina[..., None]) + np.array([0.43, 0.29, 0.12]) * patina[..., None]
    col = col * (1 - 0.35 * speck[..., None]) * (0.965 + 0.07 * brush)[..., None]
    r = rough + 0.20 * patina + 0.15 * speck + 0.05 * brush
    dents = _fbm(n, 7, 7, seed + 13, 3)
    return mat_from_textures(name, _rgb(col), _mr(r, 1.0), _normal_from_height(dents, 1.6), metallic=1.0)


def horn_material():
    """u = around the bell (12 petals), image lower half = outside, upper half = inside."""
    n = 2048
    blotch = _fbm(n, 6, 6, 41, 5)
    u = np.arange(n) / n
    v = 1.0 - np.arange(n) / n                                # v=1 at image top
    t = np.where(v < 0.5, v * 2, (v - 0.5) * 2)               # 0 throat, 1 rim
    seam_d = np.abs(((u * 12 + 0.5) % 1.0) - 0.5) / 12        # distance to nearest petal seam
    seam = np.exp(-(seam_d / 0.0032) ** 2)[None, :] * np.ones((n, 1))
    patina = np.clip((blotch - 0.53) * 3.2, 0, 1)
    patina = np.clip(patina + seam * 0.55 + 0.45 * np.clip((0.28 - t) / 0.28, 0, 1)[:, None], 0, 1)
    speck = np.clip((_noise(n, 520, 520, 47) - 0.80) * 5, 0, 1)
    wipe = _noise(n, 700, 9, 43)
    col = np.array([0.88, 0.64, 0.27]) * (0.92 + 0.13 * _fbm(n, 11, 11, 45))[..., None]
    col = col * (1 - patina[..., None]) + np.array([0.40, 0.255, 0.095]) * patina[..., None]
    col *= (1 - 0.3 * speck[..., None]) * (0.96 + 0.08 * wipe)[..., None]
    # engraved double pin-stripe near the rim, inside and out
    for centre, width in ((0.855, 0.0045), (0.875, 0.0018)):
        line = np.exp(-((t - centre) / width) ** 2)[:, None]
        col *= 1 - 0.55 * line[..., None]
    r = 0.22 + 0.24 * patina + 0.12 * speck + 0.06 * wipe
    height = _fbm(n, 14, 14, 49, 3) * 0.7 - seam * 0.25
    return mat_from_textures("aged_brass_horn", _rgb(col), _mr(r, 1.0),
                             _normal_from_height(height, 2.2), metallic=1.0)


def _font(size, name="georgiab.ttf"):
    for f in (name, "timesbd.ttf", "DejaVuSerif-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _arc_text(img, text, cx, cy, radius, mid_deg, font, fill, spacing=1.0, bottom=False):
    """Text along a circle; mid_deg measured clockwise from 12 o'clock."""
    widths = [font.getlength(c) * spacing for c in text]
    total = sum(widths)
    pos = -total / 2
    for c, w in zip(text, widths):
        a = (pos + w / 2) / radius
        pos += w
        ang = math.radians(mid_deg) + (-a if bottom else a)
        x, y = cx + radius * math.sin(ang), cy - radius * math.cos(ang)
        glyph = Image.new("RGBA", (font.size * 3, font.size * 3), (0, 0, 0, 0))
        ImageDraw.Draw(glyph).text((font.size * 1.5, font.size * 1.5), c, font=font, fill=fill, anchor="mm")
        rot = -math.degrees(ang) + (180 if bottom else 0)
        glyph = glyph.rotate(rot, resample=Image.BICUBIC)
        img.paste(glyph, (int(x - font.size * 1.5), int(y - font.size * 1.5)), glyph)


def record_material():
    n = 2048
    c = n / 2
    y, x = np.mgrid[0:n, 0:n] - c + 0.5
    r = np.hypot(x, y) / c                                    # 1.0 = 127 mm
    ang = np.arctan2(y, x)
    groove = ((r > 0.415) & (r < 0.955)).astype(float)
    ridges = np.sin(r * c / 5.0 * TAU)
    # wider "land" rings give the banded look of a played shellac side
    land = np.zeros_like(r)
    for rr in (0.425, 0.56, 0.70, 0.83, 0.945):
        land = np.maximum(land, np.exp(-((r - rr) / 0.0035) ** 2))
    band = _noise(n, 1, 1, 1) * 0 + np.interp(r, np.linspace(0, 1.45, 420),
                                               np.random.default_rng(5).random(420))
    sheen = np.abs(np.cos(ang - 0.75)) ** 14
    col = np.zeros((n, n, 3)) + np.array([0.018, 0.017, 0.018])
    col += (groove * (0.010 * ridges + 0.018 * band + 0.075 * sheen * (0.45 + band)))[..., None]
    col += (land * 0.03)[..., None]
    scratches = np.clip((_noise(n, 900, 900, 61) - 0.84) * 5, 0, 1)
    col += (scratches * 0.035)[..., None]
    rough = 0.17 + groove * (0.10 + 0.07 * band) - land * 0.08 + 0.05 * _fbm(n, 8, 8, 63)

    img = Image.fromarray(_rgb(col))
    d = ImageDraw.Draw(img)
    lr = 0.375 * c

    def ring(rad, colr, width=0):
        box_ = [c - rad, c - rad, c + rad, c + rad]
        if width:
            d.ellipse(box_, outline=colr, width=width)
        else:
            d.ellipse(box_, fill=colr)

    gold, cream = (214, 172, 84), (240, 222, 176)
    ring(lr, (118, 20, 22))
    ring(lr * 0.965, gold, 7)
    ring(lr * 0.925, gold, 2)
    _arc_text(img, "AURELIA GRAND RECORD", c, c, lr * 0.78, 0, _font(50), gold, 1.04)
    _arc_text(img, "THE AURELIA TALKING MACHINE CO.", c, c, lr * 0.82, 180, _font(30), gold, 1.02, bottom=True)
    d.text((c, c - lr * 0.45), "\u2014  \u2726  \u2014", font=_font(40, "seguisym.ttf"), fill=gold, anchor="mm")
    d.text((c, c + lr * 0.26), "Evening Waltz", font=_font(62, "georgiaz.ttf"), fill=cream, anchor="mm")
    d.text((c, c + lr * 0.43), "Salon Orchestra", font=_font(34, "georgia.ttf"), fill=cream, anchor="mm")
    d.text((c - lr * 0.52, c), "No. 4127", font=_font(30, "georgia.ttf"), fill=gold, anchor="mm")
    d.text((c + lr * 0.52, c), "78 R.P.M.", font=_font(30, "georgia.ttf"), fill=gold, anchor="mm")
    ring(lr * 0.09, (60, 10, 12))

    alb = np.array(img)
    label = r < 0.375
    wear = (_fbm(n, 24, 24, 65) - 0.5) * 34
    alb = np.where(label[..., None], np.clip(alb + wear[..., None], 0, 255), alb).astype(np.uint8)
    rough = np.where(label, 0.62, rough)
    height = ridges * groove * 0.20
    return mat_from_textures("shellac_record", alb, _mr(rough, 0.0), _normal_from_height(height, 0.7))


def felt_material():
    n = 512
    f = _noise(n, 256, 256, 71) * 0.6 + _fbm(n, 12, 12, 72) * 0.4
    col = np.array([0.045, 0.16, 0.10]) * (0.6 + 0.8 * f)[..., None]
    return mat_from_textures("green_felt", _rgb(col), _mr(np.full((n, n), 0.95), 0.0),
                             _normal_from_height(f, 1.5))


def plate_material(name, lines, w=1024, h=288):
    """Engraved brass name plate; lines = [(text, y_fraction, size, font)]."""
    img = Image.new("RGB", (w, h), (205, 162, 78))
    grain = (_noise(1024, 6, 512, 81)[:h, :w] - 0.5) * 26
    img = Image.fromarray(np.clip(np.array(img) + grain[..., None], 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    ink = (38, 24, 10)
    d.rounded_rectangle([14, 14, w - 15, h - 15], 26, outline=ink, width=8)
    d.rounded_rectangle([34, 34, w - 35, h - 35], 16, outline=ink, width=3)
    for text, fy, size, font in lines:
        d.text((w / 2, h * fy), text, font=_font(size, font), fill=ink, anchor="mm")
    alb = np.array(img)
    dark = (alb.sum(axis=2) < 180).astype(float)
    height = np.array(Image.fromarray(_rgb(1 - dark)).filter(ImageFilter.GaussianBlur(1.4)), float) / 255
    return mat_from_textures(name, alb, _mr(0.30 + 0.35 * dark, 0.9), _normal_from_height(height, 1.5),
                             metallic=0.9)


def dial_material():
    n = 512
    img = Image.new("RGB", (n, n), (222, 208, 172))
    d = ImageDraw.Draw(img)
    ink = (40, 28, 16)
    d.ellipse([10, 10, n - 11, n - 11], outline=ink, width=8)
    for i in range(21):
        a = math.radians(-100 + i * 10)
        r0 = 190 if i % 5 == 0 else 208
        d.line([(n / 2 + r0 * math.sin(a), n / 2 - r0 * math.cos(a)),
                (n / 2 + 232 * math.sin(a), n / 2 - 232 * math.cos(a))], fill=ink, width=8 if i % 5 == 0 else 4)
    d.text((100, 300), "SLOW", font=_font(46), fill=ink, anchor="mm")
    d.text((412, 300), "FAST", font=_font(46), fill=ink, anchor="mm")
    d.text((256, 420), "SPEED", font=_font(40), fill=ink, anchor="mm")
    return mat_from_textures("speed_dial_face", np.array(img), _mr(np.full((n, n), 0.45), 0.0))


# ---------------------------------------------------------------- geometry helpers
def grid_shell(outer, inner, uv_out=None, uv_in=None, crease=50.0):
    """Closed thick shell from two (rows, cols, 3) surfaces that wrap in the column direction."""
    rows, cols, _ = outer.shape
    wrap = lambda a: np.concatenate([a, a[:, :1]], axis=1)    # duplicate seam column for clean UVs
    o, i = wrap(outer), wrap(inner)
    C = cols + 1
    verts = np.concatenate([o.reshape(-1, 3), i.reshape(-1, 3)])
    u = np.arange(C) / cols
    t = np.linspace(0, 1, rows)
    base_uv = np.stack(np.meshgrid(u, t), axis=-1)
    uv_o = base_uv * [1, 0.5] if uv_out is None else uv_out
    uv_i = base_uv * [1, 0.5] + [0, 0.5] if uv_in is None else uv_in
    uvs = np.concatenate([uv_o.reshape(-1, 2), uv_i.reshape(-1, 2)])
    off = rows * C
    faces = []
    for r in range(rows - 1):
        for c in range(cols):
            a, b, d_, e = r * C + c, r * C + c + 1, (r + 1) * C + c, (r + 1) * C + c + 1
            faces += [(a, b, e), (a, e, d_)]
            faces += [(off + a, off + e, off + b), (off + a, off + d_, off + e)]
    top = (rows - 1) * C
    for c in range(cols):
        faces += [(c, off + c + 1, c + 1), (c, off + c, off + c + 1)]
        faces += [(top + c, top + c + 1, off + top + c + 1), (top + c, off + top + c + 1, off + top + c)]
    m = MeshData(verts, np.array(faces), uvs, crease_angle=crease, uv_mode="preserve")
    return m.fix_winding()


def lathe(pts, seg=40, crease=38.0):
    """Revolve an (r, y) outline into a solid of revolution on the Y axis."""
    return revolve(pts, segments=seg, crease_angle=crease)


def puck(r, h, b=0.0015, seg=40):
    """Bevelled disc with its base at y=0."""
    return lathe([(0.0, 0.0), (r - b, 0.0), (r, b), (r, h - b), (r - b, h), (0.0, h)], seg)


def planar_top_uv(m, radius_x, radius_z):
    v = m.vertices
    m.uvs = np.stack([v[:, 0] / (2 * radius_x) + 0.5, 0.5 - v[:, 2] / (2 * radius_z)], axis=1)
    m.uv_mode = "preserve"
    return m


def orient(mesh, direction, origin):
    """Rotate a mesh built along +Y so +Y follows `direction`, then move to `origin`."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    ref = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 0, 1.0])
    zc = np.cross(ref, d)
    zc /= np.linalg.norm(zc)
    xc = np.cross(d, zc)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = xc, d, zc, origin
    return mesh.transform(M)


def bez(p, t):
    p = [np.array(q, float) for q in p]
    t = np.asarray(t)[:, None]
    return ((1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1]
            + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3])


def pipe(points, radius, seg=20, radius_end=None, samples=40):
    curve = Curve3D.bezier(points, samples=samples)
    return tube_along_curve(curve, radius=radius, radius_end=radius_end, segments=seg)


def ring_around(centre, direction, major, minor, major_segs=36, minor_segs=12):
    t = torus(major, minor, major_segs=major_segs, minor_segs=minor_segs, plane="xz")
    return orient(t, direction, centre)


def square_moulding(levels, fillet=0.012):
    """Stack of rounded squares [(half_width, y), ...] lofted into one moulding."""
    secs = [(Profile2D.rect(2 * w, 2 * w, fillet=max(0.003, fillet), corner_segs=5), y) for w, y in levels]
    return loft(secs, resample_count=72)


# ---------------------------------------------------------------- build
def build() -> Scene:
    s = Scene("gramophone")

    oak = oak_material()
    oak_dark = oak_material("oak_trim", seed=17, tint=(0.70, 0.66, 0.66))
    brass = brass_material("aged_brass", base=(0.85, 0.62, 0.27))
    horn_brass = horn_material()
    nickel = brass_material("nickel_plate", seed=55, base=(0.74, 0.72, 0.68), tarnish=0.55, rough=0.20)
    japan = mat_solid("black_japan", (0.016, 0.014, 0.013), metallic=0.25, roughness=0.20)
    rubber = mat_rubber((0.03, 0.028, 0.027))
    steel = mat_solid("blued_steel", (0.20, 0.22, 0.26), metallic=1.0, roughness=0.28)
    mica = mat_solid("mica", (0.50, 0.43, 0.30), metallic=0.35, roughness=0.14)
    felt = felt_material()

    def add(name, mesh, mat, **kw):
        return s.add(name, mesh, mat, **kw)

    def wood(mesh, scale=2.6):
        return mesh.with_uv("box", scale=scale)

    # ---------------- cabinet (half width 0.170, deck top at y = 0.186)
    foot = [(0.0, 0.0), (0.019, 0.0), (0.024, 0.004), (0.025, 0.010), (0.020, 0.016), (0.017, 0.019),
            (0.022, 0.023), (0.022, 0.026), (0.0, 0.026)]
    for i, (sx, sz) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1))):
        add(f"cabinet_foot_{i}", wood(lathe(foot, 32).translate(sx * 0.158, 0, sz * 0.158)), oak_dark)

    add("cabinet_plinth", wood(square_moulding([
        (0.183, 0.024), (0.187, 0.028), (0.187, 0.040), (0.184, 0.043), (0.180, 0.044),
        (0.179, 0.048), (0.176, 0.052), (0.171, 0.054), (0.168, 0.055), (0.167, 0.059)])), oak_dark)
    add("cabinet_body", wood(box(0.316, 0.110, 0.316, bevel=0.003).translate(0, 0.112, 0)), oak)
    add("cabinet_cornice", wood(square_moulding([
        (0.163, 0.163), (0.167, 0.164), (0.168, 0.167), (0.171, 0.170), (0.177, 0.172),
        (0.182, 0.175), (0.183, 0.178), (0.181, 0.1795)])), oak_dark)
    add("cabinet_deck", wood(square_moulding([
        (0.181, 0.179), (0.186, 0.181), (0.186, 0.189), (0.183, 0.192), (0.176, 0.193)])), oak)
    deck_y = 0.193

    # fluted corner columns
    flutes = []
    for k in range(192):
        a = TAU * k / 192
        ph = (a * 12 / TAU) % 1.0
        groove = math.sin(PI * min(1.0, max(0.0, (ph - 0.14) / 0.72)))
        rr = 0.0165 - 0.0030 * groove
        flutes.append((rr * math.cos(a), rr * math.sin(a)))
    shaft = extrude(Profile2D.polygon(flutes), 0.076, bevel=0.0012, bevel_segs=1)
    col_base = [(0.0, 0.0), (0.021, 0.0), (0.022, 0.003), (0.022, 0.007), (0.019, 0.009), (0.021, 0.012),
                (0.021, 0.015), (0.017, 0.018), (0.0, 0.018)]
    col_cap = [(0.0, 0.0), (0.017, 0.0), (0.020, 0.003), (0.018, 0.006), (0.022, 0.011), (0.0225, 0.014),
               (0.021, 0.016), (0.0, 0.016)]
    for i, (sx, sz) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1))):
        x, z = sx * 0.158, sz * 0.158
        add(f"column_base_{i}", wood(lathe(col_base).translate(x, 0.056, z), 3.0), oak_dark)
        add(f"column_shaft_{i}", shaft.translate(x, 0.072, z).with_uv("box", scale=3.0), oak)
        add(f"column_capital_{i}", wood(lathe(col_cap).translate(x, 0.147, z), 3.0), oak_dark)

    # framed side panels: bolection moulding + raised field on all four faces
    def framed(w, h):
        outer = Profile2D.rect(w, h, fillet=0.004)
        hole = Profile2D.rect(w - 0.022, h - 0.022, fillet=0.003)
        frame = extrude(outer.subtract(hole), 0.008, bevel=0.0028, bevel_segs=2)
        field = extrude(Profile2D.rect(w - 0.048, h - 0.040, fillet=0.003), 0.006, bevel=0.0028, bevel_segs=2)
        # profile (x, y) -> (x, z); stand it up to face +Z
        return frame.rotate(90, 0, 0), field.rotate(90, 0, 0)

    for i, (name, yaw) in enumerate((("front", 0), ("right", 90), ("back", 180), ("left", 270))):
        frame, field = framed(0.252, 0.090)
        for tag, m in (("frame", frame), ("field", field)):
            m = m.translate(0, 0, -m.vertices[:, 2].min() + 0.1568).translate(0, 0.111 - m.vertices[:, 1].mean(), 0)
            add(f"panel_{tag}_{name}", wood(m.rotate(0, yaw, 0)), oak_dark if tag == "frame" else oak)

    gilt = mat_solid("gilt_lining", (0.72, 0.53, 0.19), metallic=1.0, roughness=0.34)
    for name, yaw in (("front", 0), ("right", 90), ("back", 180), ("left", 270)):
        hw, hh_ = 0.0925, 0.0170
        loop = [(-hw, 0.111 - hh_, 0.16295), (hw, 0.111 - hh_, 0.16295), (hw, 0.111 + hh_, 0.16295),
                (-hw, 0.111 + hh_, 0.16295)]
        for j in range(4):
            p0, p1 = np.array(loop[j]), np.array(loop[(j + 1) % 4])
            mid, d_ = (p0 + p1) / 2, np.abs(p1 - p0)
            line = box(d_[0] + 0.0012 if d_[0] else 0.0012, d_[1] + 0.0012 if d_[1] else 0.0012, 0.0006,
                       bevel=0.0002, bevel_segs=1).translate(*mid)
            add(f"gilt_line_{name}_{j}", line.rotate(0, yaw, 0), gilt, allow_overlap_with=set())

    # name plate on the front field
    plate_mat = plate_material("maker_plate", [("AURELIA", 0.42, 128, "georgiab.ttf"),
                                               ("TALKING MACHINE  \u2022  TYPE III", 0.77, 46, "georgia.ttf")])
    pz = 0.1628
    add("plate_backing", box(0.112, 0.034, 0.004, bevel=0.0014).translate(0, 0.111, pz), brass)
    add("plate_face", decal_plate(0.106, 0.0298, thickness=0.001, facing="+z").translate(0, 0.111, pz + 0.0023), plate_mat)
    screw_head = lathe([(0.0, 0.0), (0.0032, 0.0), (0.0030, 0.0012), (0.0018, 0.0022), (0.0, 0.0025)], 16)
    slot = box(0.0052, 0.0008, 0.0009, bevel=0.0002, bevel_segs=1).translate(0, 0.00235, 0)
    for i, sx in enumerate((-1, 1)):
        at = (sx * 0.0595, 0.111, pz - 0.001)
        add(f"plate_screw_{i}", orient(screw_head.translate(0, 0, 0), (0, 0, 1), at), brass)
        add(f"plate_slot_{i}", orient(slot.rotate(0, 35 + 70 * i, 0), (0, 0, 1), at), japan)

    # ---------------- motor board, turntable and record
    tz = 0.008
    add("turntable_bearing", puck(0.035, 0.007, 0.002).translate(0, deck_y - 0.0005, tz), nickel)
    add("turntable_platter", lathe([
        (0.0, 0.0), (0.112, 0.0), (0.122, 0.003), (0.1252, 0.006), (0.1252, 0.0115), (0.1238, 0.013),
        (0.0, 0.013)], 96).translate(0, deck_y + 0.0055, tz), nickel)
    felt_top = deck_y + 0.0185 + 0.0025
    add("turntable_felt", planar_top_uv(puck(0.121, 0.0028, 0.0008, 96), 0.121, 0.121)
        .translate(0, deck_y + 0.0182, tz), felt)
    rec = lathe([(0.0, 0.0), (0.1262, 0.0), (0.127, 0.0008), (0.127, 0.0020), (0.1255, 0.0030),
                 (0.122, 0.0032), (0.121, 0.0028), (0.0, 0.0028)], 128)
    add("record_disc", planar_top_uv(rec, 0.127, 0.127).translate(0, felt_top, tz), record_material())
    rec_top = felt_top + 0.0028
    add("spindle_pin", lathe([(0.0, 0.0), (0.0034, 0.0), (0.0034, 0.012), (0.0022, 0.015), (0.0, 0.016)], 24)
        .translate(0, rec_top - 0.001, tz), nickel)
    add("spindle_washer", puck(0.0075, 0.0018, 0.0006, 32).translate(0, rec_top - 0.0002, tz), nickel)

    # speed regulator dial (front right of the deck) and brake lever (front left)
    dx, dz = 0.140, 0.142
    add("speed_dial_bezel", puck(0.0235, 0.004, 0.0012).translate(dx, deck_y - 0.0005, dz), brass)
    add("speed_dial_face", planar_top_uv(puck(0.020, 0.0012, 0.0003), 0.020, 0.020)
        .translate(dx, deck_y + 0.0031, dz), dial_material())
    add("speed_knob", lathe([(0.0, 0.0), (0.004, 0.0), (0.004, 0.005), (0.0075, 0.007), (0.0078, 0.012),
                             (0.0055, 0.0145), (0.0, 0.015)], 28).translate(dx, deck_y + 0.004, dz), japan)
    add("speed_pointer", box(0.0022, 0.0016, 0.019, bevel=0.0005, bevel_segs=1).translate(0, 0, -0.0085)
        .rotate(0, -28, 0).translate(dx, deck_y + 0.0062, dz), steel)
    bx, bz = -0.142, 0.138
    add("brake_boss", puck(0.010, 0.012, 0.002, 28).translate(bx, deck_y - 0.0005, bz), nickel)
    add("brake_lever", pipe([(bx, deck_y + 0.009, bz), (bx + 0.004, deck_y + 0.012, bz - 0.02),
                             (bx + 0.022, deck_y + 0.016, bz - 0.036), (bx + 0.040, deck_y + 0.017, bz - 0.043)],
                            0.0028, 14), nickel)
    add("brake_tip", sphere(0.0058, 2).translate(bx + 0.040, deck_y + 0.017, bz - 0.043), rubber)

    for i, (x, z) in enumerate(((-0.155, -0.020), (0.155, -0.020), (0.095, 0.158), (-0.095, 0.158),
                                (-0.150, -0.150), (0.150, -0.150))):
        add(f"deck_screw_{i}", screw_head.scale(1.45).translate(x, deck_y - 0.0004, z), nickel)
        add(f"deck_slot_{i}", slot.scale(1.45).rotate(0, 27 * i, 0).translate(x, deck_y - 0.0004, z), japan)

    # ---------------- winding crank on the right side
    cy, cz = 0.108, 0.012
    esc = lathe([(0.0, 0.0), (0.026, 0.0), (0.027, 0.003), (0.022, 0.005), (0.016, 0.006), (0.013, 0.011),
                 (0.0095, 0.013), (0.0, 0.013)], 40)
    add("crank_escutcheon", orient(esc, (1, 0, 0), (0.1625, cy, cz)), nickel)
    crank_path = [(0.170, cy, cz), (0.198, cy, cz), (0.2085, cy - 0.0055, cz + 0.005),
                  (0.2125, cy - 0.016, cz + 0.0148), (0.2135, cy - 0.026, cz + 0.024),
                  (0.2145, cy - 0.036, cz + 0.0332), (0.2185, cy - 0.0465, cz + 0.043),
                  (0.229, cy - 0.052, cz + 0.048), (0.240, cy - 0.052, cz + 0.048)]
    add("crank_arm", sweep(Profile2D.circle(0.0055, 20), Curve3D.catmull_rom(crank_path, samples=80)), nickel)
    hy, hz = cy - 0.052, cz + 0.048
    add("crank_collar", orient(puck(0.0085, 0.006, 0.0015, 28), (1, 0, 0), (0.224, hy, hz)), nickel)
    ys = np.linspace(0.002, 0.049, 30)
    rs = np.interp(ys, [0.002, 0.006, 0.012, 0.020, 0.028, 0.036, 0.043, 0.049],
                   [0.0095, 0.0098, 0.0082, 0.0094, 0.0118, 0.0128, 0.0116, 0.0070])
    rs[1:-1] = (rs[:-2] + 2 * rs[1:-1] + rs[2:]) / 4
    knob = lathe([(0.0, 0.0), (0.0085, 0.0)] + list(zip(rs.tolist(), ys.tolist())) + [(0.0, 0.051)], 48)
    ebony = mat_solid("ebonised_wood", (0.030, 0.018, 0.012), roughness=0.22)
    add("crank_handle", orient(knob, (1, 0, 0), (0.229, hy, hz)), ebony)
    add("crank_handle_cap", orient(sphere(0.0042, 2), (1, 0, 0), (0.279, hy, hz)), brass)

    # ---------------- back bracket (black japanned casting)
    add("bracket_flange", extrude(Profile2D.rect(0.104, 0.098, fillet=0.022), 0.012, bevel=0.003)
        .rotate(90, 0, 0).center("xyz").translate(0, 0.116, -0.168), japan)
    for i, (x, y) in enumerate(((-0.036, 0.083), (0.036, 0.083), (-0.036, 0.149), (0.036, 0.149))):
        add(f"bracket_bolt_{i}", orient(screw_head.scale(1.7), (0, 0, -1), (x, y, -0.1735)), nickel)
    pivot = np.array([0.0, 0.268, -0.170])
    arm_prof = Profile2D.rect(0.030, 0.022, fillet=0.009)
    spine = Curve3D.bezier([(0, 0.100, -0.176), (0, 0.112, -0.235), (0, 0.205, -0.222), (0, 0.245, -0.180)],
                           samples=48)
    add("bracket_arm", sweep(arm_prof, spine, up=(1, 0, 0), scale_fn=lambda t: 1.15 - 0.25 * t), japan)
    add("bracket_scroll", pipe([(0, 0.078, -0.172), (0, 0.078, -0.215), (0, 0.150, -0.232), (0, 0.182, -0.213)],
                               0.0075, 16), japan)
    add("bracket_socket", lathe([(0.0, 0.0), (0.022, 0.0), (0.027, 0.005), (0.027, 0.016), (0.021, 0.020),
                                 (0.021, 0.026), (0.0, 0.026)]).translate(0, 0.234, -0.170), japan)
    add("bracket_socket_band", ring_around((0, 0.245, -0.170), (0, 1, 0), 0.0272, 0.0030), brass)

    # ---------------- elbow: from the tone-arm pivot up into the horn throat
    throat = np.array([0.0, 0.352, -0.205])
    horn_ctrl = [throat, throat + (0.0, 0.085, -0.040), (-0.045, 0.535, -0.135), (-0.150, 0.560, 0.085)]
    tan0 = np.array(horn_ctrl[1]) - throat
    tan0 /= np.linalg.norm(tan0)
    elbow_pts = [tuple(pivot), tuple(pivot + (0, 0.035, -0.006)), tuple(throat - tan0 * 0.035), tuple(throat + tan0 * 0.004)]
    add("elbow_tube", pipe(elbow_pts, 0.0175, 32), nickel)
    add("elbow_lower_collar", ring_around(pivot + (0, 0.001, 0), (0, 1, 0), 0.0190, 0.0042), brass)
    add("elbow_coupler", orient(lathe([(0.0, -0.022), (0.0215, -0.022), (0.023, -0.019), (0.023, 0.014),
                                       (0.0205, 0.018), (0.0, 0.018)], 40), tan0, throat), brass)
    for i, off in enumerate((-0.017, 0.010)):
        add(f"elbow_coupler_bead_{i}", ring_around(throat + tan0 * off, tan0, 0.0232, 0.0022), nickel)
    add("elbow_thumbscrew", orient(puck(0.0062, 0.009, 0.0015, 20), (1, 0, 0), throat + (0.021, -0.002, 0)), nickel)

    # ---------------- morning-glory horn
    PET = 12
    ROWS, COLS = 46, PET * 10
    ts = np.linspace(0, 1, ROWS)
    ts = 1 - (1 - ts) ** 1.25                                  # denser toward the flaring rim
    path = bez(horn_ctrl, ts)
    fine = bez(horn_ctrl, np.linspace(0, 1, 600))
    arclen = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))])
    a_of = np.interp(ts, np.linspace(0, 1, 600), arclen) / arclen[-1]
    tang = bez(horn_ctrl, np.minimum(ts + 1e-3, 1)) - bez(horn_ctrl, np.maximum(ts - 1e-3, 0))
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    side = np.cross(tang, (0, 1.0, 0.0))
    bad = np.linalg.norm(side, axis=1) < 0.25
    side[bad] = (1, 0, 0)
    # parallel transport so the petals never twist
    frames_n = [np.cross((1.0, 0, 0), tang[0])]
    frames_n[0] /= np.linalg.norm(frames_n[0])
    for k in range(1, ROWS):
        v = frames_n[-1] - tang[k] * np.dot(frames_n[-1], tang[k])
        frames_n.append(v / np.linalg.norm(v))
    N = np.array(frames_n)
    B = np.cross(tang, N)
    theta = TAU * np.arange(COLS) / COLS

    def radius(a):
        return 0.0195 + 0.050 * a ** 1.6 + 0.172 * a ** 6.5

    def horn_point(k, th, offset=0.0):
        """Point(s) on row k of the horn at angle th, pushed outward by `offset`."""
        a = a_of[k]
        petal = np.abs(np.sin(th * PET / 2))                   # 0 on the seams, 1 mid petal
        flare = a ** 3
        rad = radius(a) * (1 + flare * (0.085 * petal ** 0.55 - 0.045))
        axial = a ** 8 * 0.022 * (petal ** 1.4 - 0.55)          # scalloped lip
        th = np.asarray(th)[..., None]
        rad = np.asarray(rad)[..., None]
        axial = np.asarray(axial)[..., None]
        radial = np.cos(th) * N[k] + np.sin(th) * B[k]
        return path[k] + radial * (rad + offset) + tang[k] * axial

    outer = np.stack([horn_point(k, theta) for k in range(ROWS)])
    dr = np.gradient(outer, axis=0)
    dc = np.roll(outer, -1, 1) - np.roll(outer, 1, 1)
    nrm = np.cross(dc, dr)
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    centre = path[:, None, :]
    if np.mean(np.sum(nrm[:10] * (outer[:10] - centre[:10]), axis=2)) < 0:
        nrm = -nrm
    inner = outer - nrm * 0.0016
    uv = np.stack(np.meshgrid(np.arange(COLS + 1) / COLS, a_of), axis=-1)
    add("horn_bell", grid_shell(outer, inner, uv * [1, 0.5], uv * [1, 0.5] + [0, 0.5], crease=55), horn_brass)

    # soldered seam ribs and the rolled lip
    for p in range(PET):
        th = TAU * p / PET
        pts = [tuple(horn_point(k, th, 0.0001)) for k in range(2, ROWS)]
        add(f"horn_rib_{p}", tube_along_curve(Curve3D.polyline(pts), radius=0.0014, radius_end=0.0026,
                                              segments=8), brass)
    lip_th = TAU * np.arange(COLS * 3 // 2) / (COLS * 3 // 2)
    lip = horn_point(ROWS - 1, lip_th, -0.0006)
    add("horn_lip", sweep(Profile2D.circle(0.0046, 10), Curve3D.polyline([tuple(p) for p in lip], closed=True),
                          cap=False), brass)
    for label, a_t, minor in (("throat", 0.075, 0.0034), ("mid", 0.40, 0.0030)):
        k = int(np.argmin(np.abs(a_of - a_t)))
        add(f"horn_band_{label}", ring_around(path[k], tang[k], radius(a_of[k]) + 0.0006, minor, 48), nickel)

    # horn stay: a single nickelled brace behind the elbow, from the bracket socket to a clamp on the bell tube
    k = int(np.argmin(np.abs(a_of - 0.17)))
    back = np.array([0, 0, -1.0]) - tang[k] * np.dot((0, 0, -1.0), tang[k])
    back /= np.linalg.norm(back)
    saddle = path[k] + back * (radius(a_of[k]) + 0.004)
    start = np.array([0.0, 0.246, -0.192])
    reach = saddle - start
    add("horn_stay", pipe([tuple(start), tuple(start + reach * 0.3 + (0, 0, -0.022)),
                           tuple(start + reach * 0.7 + (0, 0, -0.018)), tuple(saddle)], 0.0062, 16, radius_end=0.0050), nickel)
    add("horn_stay_clamp", ring_around(path[k], tang[k], radius(a_of[k]) + 0.0014, 0.0042, 48), japan)
    add("horn_stay_saddle", sphere(0.0085, 2).translate(*saddle), japan)
    add("horn_stay_screw", sphere(0.0050, 2).translate(*(saddle + back * 0.0080)), brass)

    # ---------------- tapered tone arm and sound box
    sb = np.array([0.074, rec_top + 0.040, 0.062])              # sound box centre
    neck = sb + (-0.010, 0.014, -0.022)
    arm_ctrl = [tuple(pivot + (0, -0.006, 0)), (0.0, 0.292, -0.085), (0.040, rec_top + 0.085, 0.005), tuple(neck)]
    add("tonearm_tube", pipe(arm_ctrl, 0.0150, 28, radius_end=0.0078, samples=56), nickel)
    add("tonearm_pivot_ball", sphere(0.0195, 3).translate(*(pivot + (0, -0.006, 0))), nickel)
    add("tonearm_pivot_pin", orient(puck(0.0055, 0.060, 0.0015, 20), (1, 0, 0), pivot + (-0.030, -0.006, 0)), brass)
    arm_end_dir = neck - np.array(arm_ctrl[2])
    arm_end_dir /= np.linalg.norm(arm_end_dir)
    add("tonearm_collar", ring_around(neck - arm_end_dir * 0.006, arm_end_dir, 0.0092, 0.0026), brass)
    add("tonearm_neck", pipe([tuple(neck - arm_end_dir * 0.004), tuple(neck + arm_end_dir * 0.010),
                              tuple(sb + (0, 0.004, -0.014)), tuple(sb + (0, 0, -0.004))], 0.0082, 16), rubber)

    face = np.array([0.20, 0.16, 1.0])                          # diaphragm normal, faces the player
    face /= np.linalg.norm(face)
    body = lathe([(0.0, -0.0085), (0.022, -0.0085), (0.027, -0.0060), (0.0285, -0.0030), (0.0285, 0.0045),
                  (0.0265, 0.0075), (0.0235, 0.0075), (0.0225, 0.0035), (0.0, 0.0035)], 48)
    add("soundbox_body", orient(body, face, sb), nickel)
    add("soundbox_gasket", ring_around(sb + face * 0.0052, face, 0.0215, 0.0016), rubber)
    rr = np.linspace(0.0214, 0.0, 28)
    hh = 0.0009 + 0.0010 * (1 - rr / 0.0214) + 0.00045 * np.sin(rr / 0.0214 * 5 * TAU)
    add("soundbox_diaphragm", orient(lathe([(0.0, 0.0), (0.0214, 0.0)] + list(zip(rr[:-1].tolist(), hh[:-1].tolist()))
                                           + [(0.0, 0.0019)], 40, crease=60), face, sb + face * 0.0033), mica)
    add("soundbox_rim_bead", ring_around(sb + face * 0.0074, face, 0.0250, 0.0014), brass)
    add("soundbox_hub", orient(puck(0.0036, 0.004, 0.001, 20), face, sb + face * 0.0045), brass)
    tip = np.array([0.079, rec_top - 0.0003, 0.080])
    holder = sb + np.array([0.003, -0.027, 0.011])
    add("needle_bar", pipe([tuple(sb + face * 0.0075), tuple(sb + face * 0.012 + (0, -0.008, 0)),
                            tuple(holder + (0, 0.010, 0.002)), tuple(holder)], 0.0020, 10, samples=24), steel)
    add("needle_chuck", orient(puck(0.0034, 0.008, 0.001, 16), tip - holder, holder - (tip - holder) * 0.12), nickel)
    ln = float(np.linalg.norm(tip - holder))
    add("needle_point", orient(lathe([(0.0, 0.0), (0.0011, 0.0), (0.0009, ln * 0.6), (0.0, ln)], 12),
                               tip - holder, holder), steel)

    # ---------------- left side: patent / serial plate (the back is taken by the bracket)
    serial = plate_material("serial_plate", [("PATENTED 1906", 0.34, 74, "georgiab.ttf"),
                                             ("SERIAL No. 18342", 0.70, 62, "georgia.ttf")])
    add("serial_backing", box(0.064, 0.022, 0.003, bevel=0.001).translate(0, 0, 0).rotate(0, -90, 0).translate(-0.1628, 0.111, 0), brass)
    add("serial_face", decal_plate(0.060, 0.019, thickness=0.001, facing="-x")
        .translate(-0.1646, 0.111, 0), serial)

    # parts that are soldered, socketed or seated into each other on the real machine
    joints = [("horn_bell", "horn_stay_clamp"), ("bracket_socket", "tonearm_pivot_ball"),
              ("elbow_tube", "elbow_coupler"), ("elbow_coupler", "elbow_coupler_bead_0"),
              ("elbow_coupler", "elbow_coupler_bead_1"), ("horn_bell", "horn_band_mid"),
              ("tonearm_tube", "tonearm_pivot_ball"), ("tonearm_tube", "tonearm_collar")]
    joints += [("horn_bell", f"horn_rib_{i}") for i in range(12)]
    for a, b in joints:
        s.allow_overlap(a, b)

    # what a game can turn, each about its own axle
    s.movable("turntable", ["turntable_platter", "turntable_felt", "record_*", "spindle_*"], pivot="spindle_pin")
    s.movable("crank", ["crank_arm", "crank_collar", "crank_handle*"], pivot="crank_escutcheon")
    s.movable("tonearm", ["tonearm_*", "soundbox_*", "needle_*"], pivot="tonearm_pivot_ball")
    s.movable("brake", ["brake_lever", "brake_tip"], pivot="brake_boss")

    s.ground_all(0.0)
    return s
