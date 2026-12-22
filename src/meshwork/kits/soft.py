"""Soft furnishings: pillows, upholstery cushions, curtains, and draped cloth. All are closed solids."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ..core.curves import Curve3D
from ..core.math3d import Vec3Like
from ..core.mesh import MeshData
from ..core.topology import weld
from ..geometry.generators import tube_along_curve


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _grid_faces(m: int, n: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing="ij")
    a = (i * n + j).ravel()
    b, c, d = a + 1, a + n + 1, a + n
    # Diagonals run towards the centre, so no triangle has all three corners on the rim.
    flip = ((i < (m - 1) / 2) != (j < (n - 1) / 2)).ravel()[:, None]
    one = np.where(flip, np.stack([a, b, d], 1), np.stack([a, b, c], 1))
    two = np.where(flip, np.stack([b, c, d], 1), np.stack([a, c, d], 1))
    return np.vstack([one, two])


def _sheet(points: np.ndarray, thickness: float, crease: float = 70.0) -> MeshData:
    """Closed cloth around an (m, n, 3) grid of points."""
    m, n = points.shape[:2]
    normal = _unit(np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1)))
    front, back = points + normal * thickness * 0.5, points - normal * thickness * 0.5
    faces = _grid_faces(m, n)
    k = m * n
    ids = np.arange(k).reshape(m, n)
    rim = np.concatenate([ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]])
    nxt = np.roll(rim, -1)
    sides = np.vstack([np.stack([rim, nxt, nxt + k], 1), np.stack([rim, nxt + k, rim + k], 1)])
    out = MeshData(np.vstack([front.reshape(-1, 3), back.reshape(-1, 3)]), np.vstack([faces[:, ::-1], faces + k, sides]), crease_angle=crease)
    return out if out.signed_volume > 0 else MeshData(out.vertices, out.faces[:, ::-1], crease_angle=crease)


def pillow(width: float = 0.48, height: float = 0.48, thickness: float = 0.17, piping: float = 0.004, seed: int = 0) -> MeshData:
    """Plump scatter pillow that stands upright and faces +Z, with pinched corners. Centred on the origin."""
    n = 30
    t = np.sin(np.linspace(-1, 1, n) * math.pi / 2)  # closer rows near the seam
    u, v = np.meshgrid(t, t, indexing="xy")
    pinch = 0.075
    x = width / 2 * u * (1 - pinch * (1 - v**2) * u**2)
    y = height / 2 * v * (1 - pinch * (1 - u**2) * v**2)
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0, 6.28, 2)
    dent = 1 - 0.10 * np.exp(-((u * 1.6) ** 2 + ((v - 0.75) * 2.0) ** 2))  # the soft chop at the top
    folds = 1 + 0.035 * np.sin(5 * u + a) * np.sin(4 * v + b)
    z = thickness / 2 * np.maximum((1 - u**2) * (1 - v**2), 0) ** 0.40 * dent * folds
    grid = _grid_faces(n, n)
    verts = np.vstack([np.stack([x, y, z], -1).reshape(-1, 3), np.stack([x, y, -z], -1).reshape(-1, 3)])
    body_v, body_f = weld(verts, np.vstack([grid, grid[:, ::-1] + n * n]))
    parts = [MeshData(body_v, body_f, crease_angle=75.0)]
    if piping > 0:
        ids = np.arange(n * n).reshape(n, n)
        rim = np.concatenate([ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]])
        parts.append(tube_along_curve(Curve3D(verts[rim], closed=True), radius=piping, segments=8))
    return MeshData.combine(parts)


def cushion(width: float = 0.70, height: float = 0.16, depth: float = 0.70, radius: float = 0.045, crown: float = 0.03, piping: float = 0.004) -> MeshData:
    """Upholstered block with a crowned top, for seats and backs. Its top faces +Y; rotate it for a back cushion."""
    half = np.array([width, height, depth]) / 2
    r = min(radius, float(half.min()) * 0.95)

    def axis(h: float) -> np.ndarray:
        core = (h - r) / h
        bend = core + (1 - core) * np.tan(np.linspace(0, math.pi / 4, 6))
        return np.concatenate([-bend[::-1], np.linspace(-core, core, 11)[1:-1], bend])

    pts, faces, total = [], [], 0
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        ga, gb = np.meshgrid(axis(half[a]), axis(half[b]), indexing="ij")
        for sign in (-1.0, 1.0):
            p = np.empty((*ga.shape, 3))
            p[..., a], p[..., b], p[..., k] = ga, gb, sign
            f = _grid_faces(*ga.shape)
            faces.append((f[:, ::-1] if sign > 0 else f) + total)
            pts.append(p.reshape(-1, 3))
            total += ga.size
    q = np.vstack(pts)
    raw = q * half
    inner = np.clip(raw, -(half - r), half - r)
    v = inner + r * _unit(raw - inner)
    u = np.clip(v / half, -1, 1)
    v[:, 1] += crown * (1 - u[:, 0] ** 2) ** 0.8 * (1 - u[:, 2] ** 2) ** 0.8 * np.clip(u[:, 1], 0, 1)
    v[:, 0] += 0.25 * crown * u[:, 0] * (1 - u[:, 1] ** 2) * (1 - u[:, 2] ** 2)
    v[:, 2] += 0.25 * crown * u[:, 2] * (1 - u[:, 1] ** 2) * (1 - u[:, 0] ** 2)
    v, f = weld(v, np.vstack(faces), 7)
    body = MeshData(v, f, crease_angle=75.0)
    if body.signed_volume < 0:
        body = MeshData(v, f[:, ::-1], crease_angle=75.0)
    parts = [body]
    if piping > 0:
        k = r * (1 - math.sqrt(0.5))  # the seam runs along the middle of the rounded edge
        for y in (half[1] - k, -half[1] + k):
            ring = []
            for sx, sz, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
                for ang in np.radians(np.linspace(start, start + 90, 7)):
                    ring.append((sx * (half[0] - r) + (r - k) * math.cos(ang), y, sz * (half[2] - r) + (r - k) * math.sin(ang)))
            parts.append(tube_along_curve(Curve3D(np.array(ring), closed=True), radius=piping, segments=8))
    return MeshData.combine(parts)


def curtain(width: float = 0.6, height: float = 2.4, folds: int = 7, depth: float = 0.09, flare: float = 1.15, thickness: float = 0.004, seed: int = 0) -> MeshData:
    """Pleated curtain that hangs from Y = 0 down to Y = -height, facing +Z. It is centred on X."""
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, folds * 14 + 1)
    phase = np.interp(s, np.linspace(0, 1, folds + 1), np.arange(folds + 1) + np.concatenate([[0], rng.uniform(-0.16, 0.16, folds - 1), [0]]))
    size = np.interp(s, np.linspace(0, 1, folds + 1), rng.uniform(0.65, 1.1, folds + 1))
    rows = []
    for t in np.linspace(0, 1, 22):
        wave = np.sin(2 * math.pi * phase + 0.5 * math.sin(3.1 * t + 1.0) * t)
        amp = depth / 2 * size * (0.55 + 0.45 * min(t * 5, 1.0)) * (1 + 0.12 * math.sin(5 * t))
        x = (s - 0.5) * width * (1 + (flare - 1) * t**1.5) + 0.22 * depth * np.sin(4 * math.pi * phase) * t
        rows.append(np.stack([x, np.full_like(s, -height * t), amp * wave], -1))
    return _sheet(np.array(rows), thickness)


def drape(path: Sequence[Vec3Like], width: float = 0.8, folds: int = 4, ripple: float = 0.012, thickness: float = 0.008, fringe: float = 0.05, seed: int = 0) -> MeshData:
    """Throw blanket or tablecloth runner that follows `path` (points on the surface below it, end to end).

    The cloth is spread sideways across the path and its folds only rise away from the surface.
    """
    curve = Curve3D.catmull_rom([tuple(map(float, p)) for p in path], samples=56)
    c = np.asarray(curve.points, dtype=np.float64)
    along = _unit(np.gradient(c, axis=0))
    span = c[-1] - c[0]
    flat = np.array([span[0], 0.0, span[2]])
    if np.linalg.norm(flat) < 1e-6:
        flat = np.array([0.0, 0.0, 1.0])
    side = _unit(np.cross([0.0, 1.0, 0.0], flat))
    out = _unit(np.cross(along, side))
    if out[int(np.argmax(c[:, 1]))][1] < 0:  # upwards where the cloth lies on top
        out = -out
    rng = np.random.default_rng(seed)
    s = np.linspace(-0.5, 0.5, max(folds, 1) * 12 + 1)
    t = np.linspace(0, 1, len(c))[:, None]
    a, b, k = rng.uniform(0, 6.28, 3)
    lift = 0.5 + 0.30 * np.sin(2 * math.pi * folds * s + a + 0.9 * np.sin(4 * t + b)) + 0.20 * np.sin(2 * math.pi * folds * 0.57 * s + k + 2.0 * t)
    grow = 0.6 + 0.8 * np.abs(2 * t - 1) ** 2  # looser towards the hanging ends
    wobble = 0.015 * width * np.sin(7 * t + b)
    pts = c[:, None] + side * (s[None, :, None] * width + wobble[..., None]) + out[:, None] * (lift * grow * ripple + thickness * 0.5 + 0.001)[..., None]
    parts = [_sheet(pts, thickness)]
    if fringe > 0:
        for row, sign in ((0, -1.0), (-1, 1.0)):
            for q in np.linspace(1, len(s) - 2, max(int(width / 0.022), 4)):
                p = pts[row, int(q)] + side * width * (q - int(q)) / len(s)
                d = along[row] * sign
                tip = p + d * fringe * rng.uniform(0.85, 1.1) + side * rng.uniform(-0.15, 0.15) * fringe
                parts.append(tube_along_curve(Curve3D.line(tuple(p - d * 0.004), tuple(tip), samples=3), radius=0.0028, radius_end=0.0018, segments=5))
    return MeshData.combine(parts)
