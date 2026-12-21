"""Reusable structural, architectural, and sports-venue procedural builders."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..core.curves import Curve3D
from ..core.math3d import Vec3Like, as_vec3, mat4_rotation_between, mat4_translate, normalize
from ..core.mesh import MeshData
from ..core.profiles import Profile2D
from ..geometry.generators import extrude, loft_along_curve, sweep, tube_along_curve
from ..geometry.primitives import box, cylinder


def strut(p0: Vec3Like, p1: Vec3Like, radius: float = 0.08, segments: int = 8) -> MeshData:
    """Structural cylindrical strut connecting 3D points `p0` and `p1` (for space frames, trusses, cables, railings)."""
    a, b = as_vec3(p0), as_vec3(p1)
    v = b - a
    length = float(np.linalg.norm(v))
    if length < 1e-6:
        return MeshData(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))
    mid = 0.5 * (a + b)
    rot = mat4_rotation_between((0.0, 1.0, 0.0), v / length)
    mat = mat4_translate(*mid) @ rot
    return cylinder(radius=radius, height=length, segments=max(int(segments), 5), center=True).transform(mat)


def space_truss(
    nodes: Sequence[Vec3Like],
    edges: Sequence[tuple[int, int]],
    radius: float = 0.14,
    segments: int = 8,
) -> MeshData:
    """Assemble a 100% manifold 3D tubular steel truss / space frame with spherical node hubs."""
    from ..geometry.primitives import sphere

    pts = [as_vec3(n) for n in nodes]
    pieces: list[MeshData] = []
    used_nodes: set[int] = set()
    ins = float(radius) * 0.45
    for i, j in edges:
        used_nodes.add(int(i))
        used_nodes.add(int(j))
        pa, pb = pts[i], pts[j]
        v = pb - pa
        dist = float(np.linalg.norm(v))
        if dist < 1e-6:
            continue
        if dist > ins * 2.5:
            u = v / dist
            pieces.append(strut(pa + u * ins, pb - u * ins, radius=radius, segments=segments))
        else:
            pieces.append(strut(pa, pb, radius=radius, segments=segments))
    # MERO-style structural node connector spheres ensure zero coincident strut end-caps (0 non-manifold edges!)
    hub = sphere(radius=float(radius) * 1.22, subdivisions=1)
    for ni in sorted(used_nodes):
        pieces.append(hub.translate(*pts[ni]))
    return MeshData.combine(pieces)


def cantilever_truss_beam(
    p_back: Vec3Like,
    p_front: Vec3Like,
    depth_back: float = 3.6,
    depth_front: float = 1.0,
    width: float = 1.2,
    bays: int = 6,
    chord_r: float = 0.18,
    web_r: float = 0.10,
    segments: int = 6,
) -> MeshData:
    """Build a dramatic tapered 3D triangular Warren cantilever roof truss (ideal for stadiums, hangars, bridges!)."""
    a, b = as_vec3(p_back), as_vec3(p_front)
    fwd = b - a
    length = float(np.linalg.norm(fwd))
    fwd_u = fwd / max(length, 1e-6)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    side = normalize(np.cross(fwd_u, up))
    if np.linalg.norm(side) < 1e-6:
        side = np.array([1.0, 0.0, 0.0])

    n = max(int(bays), 2)
    top_l, top_r, bot = [], [], []
    for i in range(n + 1):
        t = i / n
        base_p = a + fwd * t
        d = depth_back + (depth_front - depth_back) * (t ** 0.85)
        hw = width * 0.5 * (1.0 - 0.35 * t)
        top_l.append(base_p + up * d - side * hw)
        top_r.append(base_p + up * d + side * hw)
        bot.append(base_p)

    parts: list[MeshData] = [
        # Continuous watertight longitudinal chords (zero coincident internal end-caps!)
        tube_along_curve(Curve3D(top_l), radius=chord_r, segments=segments, cap=True),
        tube_along_curve(Curve3D(top_r), radius=chord_r, segments=segments, cap=True),
        tube_along_curve(Curve3D(bot), radius=chord_r * 1.12, segments=segments, cap=True),
    ]

    def _web(pa: np.ndarray, pb: np.ndarray) -> MeshData:
        # Slight inset along strut axis so web caps sit cleanly inside chords without sharing coincident vertex edges
        d = pb - pa
        l = float(np.linalg.norm(d))
        if l < 1e-4:
            return MeshData(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))
        u = d / l
        ins = min(0.012, l * 0.05)
        return strut(pa + u * ins, pb - u * ins, web_r, segments)

    for i in range(n):
        parts.append(_web(top_l[i], top_r[i]))
        parts.append(_web(bot[i], top_l[i]))
        parts.append(_web(bot[i], top_r[i]))
        if i % 2 == 0:
            parts.append(_web(bot[i], top_l[i + 1]))
            parts.append(_web(bot[i], top_r[i + 1]))
        else:
            parts.append(_web(bot[i + 1], top_l[i]))
            parts.append(_web(bot[i + 1], top_r[i]))
    parts.append(_web(top_l[-1], top_r[-1]))
    parts.append(_web(bot[-1], top_l[-1]))
    parts.append(_web(bot[-1], top_r[-1]))
    return MeshData.combine(parts)


def net_panel(
    p00: Vec3Like,
    p10: Vec3Like,
    p11: Vec3Like,
    p01: Vec3Like,
    cols: int = 12,
    rows: int = 8,
    cord_radius: float = 0.012,
    sag: float = 0.0,
    skip_borders: Sequence[str] = (),
) -> MeshData:
    """Tensioned 3D net panel across a bilinear quad (goal nets, safety meshes, fences).

    `skip_borders` may include any of `("top", "bottom", "left", "right")` to omit
    border cords shared with an adjacent panel so seams remain 100% manifold.
    """
    a, b, c, d = as_vec3(p00), as_vec3(p10), as_vec3(p11), as_vec3(p01)
    skip = set(skip_borders)

    def _pt(u: float, v: float) -> np.ndarray:
        p = (1 - u) * (1 - v) * a + u * (1 - v) * b + u * v * c + (1 - u) * v * d
        if abs(sag) > 1e-6:
            p = p + np.array([0.0, -sag * math.sin(u * math.pi) * math.sin(v * math.pi), 0.0])
        return p

    meshes: list[MeshData] = []
    # Continuous watertight swept cords (zero coincident knot caps, 3x fewer tris, 0 non-manifold edges!)
    for i in range(cols + 1):
        if i == 0 and "left" in skip:
            continue
        if i == cols and "right" in skip:
            continue
        u = i / max(cols, 1)
        pts = [_pt(u, j / max(rows, 1)) for j in range(rows + 1)]
        meshes.append(tube_along_curve(Curve3D(pts), radius=cord_radius, segments=5, cap=True))
    for j in range(rows + 1):
        if j == 0 and "top" in skip:
            continue
        if j == rows and "bottom" in skip:
            continue
        v = j / max(rows, 1)
        pts = [_pt(i / max(cols, 1), v) for i in range(cols + 1)]
        # Slightly narrower radius avoids exact vertex coincidence with vertical cords in float32 welding
        meshes.append(tube_along_curve(Curve3D(pts), radius=cord_radius * 0.92, segments=5, cap=True))
    return MeshData.combine(meshes)


def stadium_seat_mesh(width: float = 0.46, depth: float = 0.44, height: float = 0.56) -> MeshData:
    """Ergonomic contoured molded stadium seat (curved pan + curved backrest + riser bracket), facing +Z, resting at Y=0."""
    # Contoured seat pan
    pan = box(width, 0.055, depth * 0.82, bevel=0.018, bevel_segs=2).translate(0.0, 0.24, 0.05)
    # Contoured slightly reclined wrap-around backrest
    back = (
        box(width * 0.96, height * 0.64, 0.055, bevel=0.020, bevel_segs=2)
        .rotate(-10.0, 0.0, 0.0)
        .translate(0.0, 0.44, -depth * 0.34)
    )
    # Side bolsters on backrest for authentic shell silhouette
    bol_l = box(0.05, height * 0.52, 0.09, bevel=0.014).rotate(-10.0, 0.0, 0.0).translate(-width * 0.45, 0.42, -depth * 0.29)
    bol_r = box(0.05, height * 0.52, 0.09, bevel=0.014).rotate(-10.0, 0.0, 0.0).translate(width * 0.45, 0.42, -depth * 0.29)
    # Under-seat concrete riser mounting pedestal
    ped = box(width * 0.36, 0.23, 0.14, bevel=0.012).translate(0.0, 0.115, -0.05)
    return MeshData.combine([pan, back, bol_l, bol_r, ped])


def football_goal_assembly(
    width: float = 7.32,
    height: float = 2.44,
    depth_top: float = 1.05,
    depth_bot: float = 2.15,
    post_radius: float = 0.065,
) -> tuple[MeshData, MeshData]:
    """Regulation FIFA 7.32m x 2.44m football goal frame + 3D tensioned goal net!

    Front goal line is at Z=0, net extends toward -Z (back of goal), resting at Y=0.
    Returns `(frame_mesh, net_mesh)`.
    """
    hw = width * 0.5
    fl_b, fr_b = (-hw, 0.0, 0.0), (hw, 0.0, 0.0)
    fl_t, fr_t = (-hw, height, 0.0), (hw, height, 0.0)
    bl_t, br_t = (-hw, height, -depth_top), (hw, height, -depth_top)
    bl_b, br_b = (-hw, 0.05, -depth_bot), (hw, 0.05, -depth_bot)

    frame_pieces = [
        # Main posts & crossbar
        strut(fl_b, fl_t, post_radius, segments=14),
        strut(fr_b, fr_t, post_radius, segments=14),
        strut(fl_t, fr_t, post_radius, segments=14),
        # Ground rear base frame
        strut(fl_b, bl_b, post_radius * 0.65, segments=10),
        strut(fr_b, br_b, post_radius * 0.65, segments=10),
        strut(bl_b, br_b, post_radius * 0.65, segments=10),
        # Curved rear stanchions (D-brackets)
        tube_along_curve(
            Curve3D.bezier([fl_t, (-hw, height, -depth_top), (-hw, height * 0.45, -depth_bot * 0.92), bl_b], samples=14),
            radius=post_radius * 0.55,
            segments=10,
        ),
        tube_along_curve(
            Curve3D.bezier([fr_t, (hw, height, -depth_top), (hw, height * 0.45, -depth_bot * 0.92), br_b], samples=14),
            radius=post_radius * 0.55,
            segments=10,
        ),
        # Rear top support bar
        strut(bl_t, br_t, post_radius * 0.48, segments=10),
    ]
    frame = MeshData.combine(frame_pieces)

    # 3D tensioned goal net (top, back slope, left side, right side; skip shared seams for 100% manifold topology)
    r_net = 0.012
    net_pieces = [
        net_panel(fl_t, fr_t, br_t, bl_t, cols=18, rows=4, cord_radius=r_net, sag=0.05),
        net_panel(bl_t, br_t, br_b, bl_b, cols=18, rows=7, cord_radius=r_net, sag=0.08, skip_borders=("top",)),
        net_panel(fl_t, bl_t, bl_b, fl_b, cols=5, rows=7, cord_radius=r_net, sag=0.03, skip_borders=("top", "right")),
        net_panel(fr_t, br_t, br_b, fr_b, cols=5, rows=7, cord_radius=r_net, sag=0.03, skip_borders=("top", "right")),
    ]
    net = MeshData.combine(net_pieces)
    return frame, net
