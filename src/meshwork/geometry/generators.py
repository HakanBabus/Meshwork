"""High-expressiveness procedural generators: extrude, revolve/lathe, sweep, loft, tubes, string lattices, roofs."""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from typing import Callable, Sequence

import numpy as np

from ..core.curves import Curve3D, CurveFrame
from ..core.math3d import Vec3Like, as_vec3
from ..core.mesh import MeshData, make_socket
from ..core.profiles import Profile2D, triangulate_rings


def _miter_offset(ring: np.ndarray, distance: float) -> np.ndarray | None:
    """Move every edge of a ring to its left by `distance`, keeping the vertex count. None if an edge would flip."""
    edge = np.roll(ring, -1, axis=0) - ring
    length = np.linalg.norm(edge, axis=1, keepdims=True)
    if float(length.min()) < 1e-12:
        return None
    edge = edge / length
    left = np.column_stack([-edge[:, 1], edge[:, 0]])
    prev = np.roll(left, 1, axis=0)
    denom = 1.0 + np.einsum("ij,ij->i", left, prev)
    if float(denom.min()) < 0.12:
        return None
    out = ring + distance * (left + prev) / denom[:, None]
    moved = np.roll(out, -1, axis=0) - out
    if np.any(np.einsum("ij,ij->i", moved, edge) < 0.02 * length[:, 0]):
        return None
    return out


def extrude(
    profile: Profile2D,
    height: float = 1.0,
    bevel: float = 0.0,
    bevel_segs: int = 2,
    twist_deg: float = 0.0,
    scale_top: float = 1.0,
    steps: int = 1,
    center_y: bool = False,
) -> MeshData:
    """Extrude any 2D Profile2D (including concave shapes and holes) along +Y."""
    h = float(height)
    if not math.isfinite(h) or h == 0.0:
        raise ValueError(f"extrude: height must not be zero, got {height}.")
    if h < 0.0:  # the same solid, reaching down from Y = 0
        flipped = extrude(profile, -h, bevel, bevel_segs, twist_deg, scale_top, steps, center_y)
        return flipped if center_y else flipped.translate(0.0, h, 0.0)
    y0 = -h * 0.5 if center_y else 0.0
    y1 = h * 0.5 if center_y else h

    rings = [profile.points] + list(profile.holes)
    n_steps = max(int(steps), 1)
    if abs(twist_deg) > 1e-4 and n_steps < 8:
        n_steps = max(n_steps, int(abs(twist_deg) / 10.0) + 4)

    # Build vertical stations (y, scale_factor, inset_offset)
    stations: list[tuple[float, float, float]] = []
    b = min(float(bevel), h * 0.45) if bevel > 1e-7 else 0.0
    if b > 0.0 and profile.holes:  # both sides of a thin wall are beveled, so each may use under half of it
        from shapely import LinearRing

        loops = [LinearRing(ring) for ring in rings]
        b = min([b] + [0.45 * loops[i].distance(loops[j]) for i in range(len(loops)) for j in range(i)])
    mitered = b > 0.0 and all(_miter_offset(ring, b) is not None for ring in rings)
    if b > 0.0 and profile.holes and not mitered:
        for _ in range(12):  # tight corners inside a cut-out: use the largest bevel that still fits
            b *= 0.7
            if all(_miter_offset(ring, b) is not None for ring in rings):
                mitered = True
                break
        else:
            b = 0.0
    if b > 0.0:
        bs = max(int(bevel_segs), 1)
        for i in range(bs + 1):
            a = -math.pi * 0.5 + (math.pi * 0.5) * (i / bs)
            dy = b * (1.0 + math.sin(a))
            inset = b * (1.0 - math.cos(a))
            stations.append((y0 + dy, 1.0, inset))
        for k in range(1, n_steps):
            t = k / n_steps
            stations.append((y0 + b + t * (h - 2.0 * b), 1.0 + (scale_top - 1.0) * t, 0.0))
        for i in range(bs + 1):
            a = (math.pi * 0.5) * (i / bs)
            dy = b * math.sin(a)
            inset = b * (1.0 - math.cos(a))
            stations.append((y1 - b + dy, scale_top, inset))
    else:
        for k in range(n_steps + 1):
            t = k / n_steps
            stations.append((y0 + t * h, 1.0 + (scale_top - 1.0) * t, 0.0))

    # Precompute inward unit offset vectors for outer ring bevels
    verts_list: list[np.ndarray] = []
    faces_list: list[list[int]] = []

    # Build station vertex rings
    ring_offsets_per_station: list[list[tuple[int, int]]] = []
    v_cursor = 0

    for y_val, sc, inset in stations:
        t_frac = (y_val - y0) / max(h, 1e-9)
        ang = math.radians(twist_deg * t_frac)
        ca, sa = math.cos(ang), math.sin(ang)
        rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)

        station_rings = []
        for ri, r_pts in enumerate(rings):
            pts2 = r_pts.copy()
            if inset > 0.0 and mitered:
                pts2 = _miter_offset(r_pts, inset)
            elif inset > 1e-8 and ri == 0:
                try:
                    shrunk = profile.offset(-inset)
                    pts2 = shrunk.resample(len(r_pts)).points
                except Exception:
                    ctr = pts2.mean(axis=0)
                    pts2 = ctr + (pts2 - ctr) * max(0.05, 1.0 - inset)
            pts2 = (pts2 * sc) @ rot.T
            pts3 = np.column_stack([pts2[:, 0], np.full(len(pts2), y_val, dtype=np.float64), pts2[:, 1]])
            verts_list.append(pts3)
            station_rings.append((v_cursor, len(pts2)))
            v_cursor += len(pts2)
        ring_offsets_per_station.append(station_rings)

    # Side walls
    for si in range(len(stations) - 1):
        for ri in range(len(rings)):
            b0, m = ring_offsets_per_station[si][ri]
            b1, _ = ring_offsets_per_station[si + 1][ri]
            for j in range(m):
                jn = (j + 1) % m
                faces_list.append([b0 + j, b1 + j, b1 + jn])
                faces_list.append([b0 + j, b1 + jn, b0 + jn])

    # Bottom & top caps (earcut triangulation of the flattened end profiles)
    all_verts = np.vstack(verts_list)

    def _cap_station(st_idx: int, flip: bool) -> None:
        ring_slices = ring_offsets_per_station[st_idx]
        ring_2d_list = []
        global_ids = []
        for base, m in ring_slices:
            pts3 = all_verts[base : base + m]
            ring_2d_list.append(np.column_stack([pts3[:, 0], pts3[:, 2]]))
            global_ids.extend(range(base, base + m))
        tris = triangulate_rings(ring_2d_list)
        g = np.asarray(global_ids, dtype=np.int32)
        for t in tris:
            if flip:
                faces_list.append([int(g[t[0]]), int(g[t[2]]), int(g[t[1]])])
            else:
                faces_list.append([int(g[t[0]]), int(g[t[1]]), int(g[t[2]])])

    _cap_station(0, flip=False)
    _cap_station(len(stations) - 1, flip=True)

    mesh = MeshData(all_verts, np.asarray(faces_list, dtype=np.int32), crease_angle=38.0, uv_mode="box").fix_winding()
    # Sockets sit on the profile origin. A profile drawn away from its origin gets them on its own middle instead.
    lo, hi = profile.points.min(axis=0), profile.points.max(axis=0)
    x, z = (0.0, 0.0) if np.all((lo <= 1e-9) & (hi >= -1e-9)) else (lo + hi) / 2.0
    turn = math.radians(twist_deg)
    top_x, top_z = scale_top * (x * math.cos(turn) - z * math.sin(turn)), scale_top * (x * math.sin(turn) + z * math.cos(turn))
    mesh.sockets["bottom"] = make_socket("bottom", [x, y0, z], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0])
    mesh.sockets["top"] = make_socket("top", [top_x, y1, top_z], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    return mesh


def _revolve_part(pts: np.ndarray, segments: int, angle_deg: float, crease_angle: float) -> MeshData:
    """A slice of a lathe shape, closed by its flat section at both ends. An open profile is closed along the axis."""
    ring = pts[:-1] if np.allclose(pts[0], pts[-1]) else np.vstack([pts, [[0.0, pts[-1, 1]], [0.0, pts[0, 1]]]])
    ring = np.where(np.abs(ring) < 1e-9 * np.ptp(pts, axis=0).max(), 0.0, ring)
    section = Profile2D(ring).points  # counter-clockwise, without repeated points
    n = len(section)
    angles = np.radians(np.linspace(0.0, angle_deg, max(math.ceil(segments * abs(angle_deg) / 360.0), 3) + 1))
    r, y = section[:, 0], section[:, 1]
    verts = np.stack([np.outer(np.cos(angles), r), np.broadcast_to(y, (len(angles), n)), np.outer(np.sin(angles), r)], axis=-1).reshape(-1, 3)
    index = np.arange(len(verts)).reshape(len(angles), n)
    index[:, r == 0.0] = index[0, r == 0.0]  # points on the axis do not move
    a, b = index[:-1], index[1:]
    a1, b1 = np.roll(a, -1, axis=1), np.roll(b, -1, axis=1)
    walls = np.concatenate([np.stack([a, b1, b], axis=-1).reshape(-1, 3), np.stack([a, a1, b1], axis=-1).reshape(-1, 3)])
    caps = triangulate_rings([section])
    faces = np.concatenate([walls, index[0][caps][:, ::-1], index[-1][caps]])
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    return MeshData(verts, faces.astype(np.int32), crease_angle=crease_angle, uv_mode="box").fix_winding()


def revolve(
    profile_rz: Sequence[Sequence[float]],
    segments: int = 48,
    angle_deg: float = 360.0,
    cap_ends: bool = True,
    crease_angle: float = 42.0,
) -> MeshData:
    """Lathe a sequence of (radius, y) points around the Y axis with exact single-vertex axis poles (zero degenerate tris!).

    A profile whose last point repeats the first is a closed section: it makes a ring, with no end caps.
    With `angle_deg` under 360 the result is a closed slice; `cap_ends=False` leaves it an open sheet.
    """
    pts = np.asarray(profile_rz, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        raise ValueError("revolve requires at least 2 (radius, y) points")
    if not np.isfinite(pts).all() or pts[:, 0].min() < -1e-9 or pts[:, 0].max() <= 0.0:
        raise ValueError(f"revolve: points are (radius, y) with radius >= 0, got radii from {pts[:, 0].min():.4g} to {pts[:, 0].max():.4g}.")
    if not math.isfinite(angle_deg) or not 0.0 < abs(angle_deg) < 360.0001:
        raise ValueError(f"revolve: angle_deg runs from just above 0 to 360, got {angle_deg}.")
    segs = max(int(segments), 6)
    full = abs(abs(angle_deg) - 360.0) < 1e-4
    if not full and cap_ends:
        mesh = _revolve_part(pts, segs, float(angle_deg), crease_angle)
        for name, y, way in (("bottom", pts[0, 1], -1.0), ("top", pts[-1, 1], 1.0)):
            mesh.sockets[name] = make_socket(name, [0.0, float(y), 0.0], [0.0, way, 0.0], [1.0, 0.0, 0.0])
        return mesh
    closed = full and len(pts) > 3 and bool(np.allclose(pts[0], pts[-1])) and float(pts[:, 0].min()) > 0.0
    if closed:
        cap_ends = False
        x, y = pts[:, 0], pts[:, 1]
        if float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])) < 0.0:
            pts = pts[::-1]  # counter-clockwise sections face outwards
    n_ang = segs if full else segs + 1
    angles = np.linspace(0.0, math.radians(angle_deg), n_ang, endpoint=not full)

    # Detect true axis-pole endpoints (r <= 1e-3 * max_r) so they collapse cleanly to 1 pole vertex instead of N coincident verts!
    max_r = max(float(np.max(pts[:, 0])), 1e-6)
    pole_tol = max(1e-5, max_r * 1e-3)
    has_bot_pole = full and not closed and (pts[0, 0] <= pole_tol)
    has_top_pole = full and not closed and (pts[-1, 0] <= pole_tol)

    inner_start = 1 if has_bot_pole else 0
    inner_end = len(pts) - 1 if has_top_pole else len(pts)
    ring_pts = pts[inner_start:inner_end]
    n_prof = len(ring_pts)
    if n_prof < 1:
        raise ValueError("revolve needs at least 1 non-zero radius profile point")

    verts = []
    uvs = []
    for ai, a in enumerate(angles):
        ca, sa = math.cos(a), math.sin(a)
        u = ai / max(segs, 1)
        for pi in range(n_prof):
            r = max(float(ring_pts[pi, 0]), 1e-5)
            y = float(ring_pts[pi, 1])
            verts.append([r * ca, y, r * sa])
            uvs.append([u, pi / max(n_prof - 1, 1)])

    verts_arr = np.asarray(verts, dtype=np.float64)
    uvs_arr = np.asarray(uvs, dtype=np.float32)
    faces = []

    for ai in range(segs):
        an = (ai + 1) % n_ang
        for pi in range(n_prof - 1):
            a0 = ai * n_prof + pi
            a1 = ai * n_prof + pi + 1
            b0 = an * n_prof + pi
            b1 = an * n_prof + pi + 1
            faces.append([a0, b0, b1])
            faces.append([a0, b1, a1])

    if full and (cap_ends or has_bot_pole):
        c_bot = len(verts_arr)
        verts_arr = np.vstack([verts_arr, [[0.0, float(pts[0, 1]), 0.0]]])
        uvs_arr = np.vstack([uvs_arr, [[0.5, 0.0]]])
        for ai in range(segs):
            an = (ai + 1) % segs
            faces.append([c_bot, an * n_prof, ai * n_prof])

    if full and (cap_ends or has_top_pole):
        c_top = len(verts_arr)
        verts_arr = np.vstack([verts_arr, [[0.0, float(pts[-1, 1]), 0.0]]])
        uvs_arr = np.vstack([uvs_arr, [[0.5, 1.0]]])
        for ai in range(segs):
            an = (ai + 1) % segs
            faces.append([c_top, ai * n_prof + (n_prof - 1), an * n_prof + (n_prof - 1)])

    mesh = MeshData(
        vertices=verts_arr,
        faces=np.asarray(faces, dtype=np.int32),
        uvs=uvs_arr,
        crease_angle=crease_angle,
        uv_mode="cylindrical",
    ).fix_winding()
    mesh.sockets["bottom"] = make_socket("bottom", [0.0, float(pts[0, 1]), 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0])
    mesh.sockets["top"] = make_socket("top", [0.0, float(pts[-1, 1]), 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    return mesh


def _align_ring_seam(prev_ring3: np.ndarray, cur_ring3: np.ndarray) -> np.ndarray:
    """Cyclically shift cur_ring3 (preserving CCW orientation!) to minimize total squared distance to prev_ring3."""
    m = len(cur_ring3)
    best_ring = cur_ring3
    best_cost = float("inf")
    step = max(1, m // 16)
    best_s = 0
    for s in range(0, m, step):
        rolled = np.roll(cur_ring3, -s, axis=0)
        diff = prev_ring3 - rolled
        cost = float(np.sum(diff * diff))
        if cost < best_cost:
            best_cost = cost
            best_s = s
            best_ring = rolled
    for s in range(best_s - step, best_s + step + 1):
        s_mod = s % m
        rolled = np.roll(cur_ring3, -s_mod, axis=0)
        diff = prev_ring3 - rolled
        cost = float(np.sum(diff * diff))
        if cost < best_cost:
            best_cost = cost
            best_ring = rolled
    return best_ring


def _warn_if_folded(rings: np.ndarray, origins: np.ndarray, closed: bool) -> None:
    """Warn when some edge of a sweep runs backwards, because a bend is tighter than the profile is wide."""
    if closed:
        rings, origins = np.concatenate([rings, rings[:1]]), np.concatenate([origins, origins[:1]])
    along = np.diff(origins, axis=0)
    length = np.linalg.norm(along, axis=1)
    moved = np.einsum("imk,ik->im", np.diff(rings, axis=0), along) / np.maximum(length, 1e-12)[:, None] ** 2
    back = np.nonzero((moved.min(axis=1) < -0.02) & (length > 1e-9))[0]
    if len(back):
        at = ", ".join(f"{x:.3g}" for x in origins[back[0]])
        warnings.warn(f"This sweep folds over itself near ({at}): the bend is tighter than the profile is wide. Widen the bend or use a thinner profile.", stacklevel=3)


def sweep(
    profile: Profile2D,
    curve: Curve3D,
    scale_fn: Callable[[float], float | tuple[float, float]] | None = None,
    twist_deg: float = 0.0,
    twist_fn: Callable[[float], float] | None = None,
    samples: int | None = None,
    cap: bool = True,
    crease_angle: float = 48.0,
    up: Vec3Like | None = None,
) -> MeshData:
    """Sweep a 2D Profile2D along a 3D Curve3D using twist-free Parallel Transport Frames.

    Pass `up=(0, 1, 0)` to keep profile y pointing up and profile x sideways, for beams, rails, and mouldings.

    `scale_fn(t)` can return a scalar `s` or `(sx, sy)` for t in [0, 1].
    Automatically attaches `start`, `mid`, and `end` sockets!
    """
    n_samples = len(curve.points) if samples is None else max(int(samples), 3)
    frames = curve.sample_frames(n_samples)
    if up is not None:
        upright = []
        for fr in frames:
            y = as_vec3(up) - fr.tangent * float(np.dot(as_vec3(up), fr.tangent))
            if np.linalg.norm(y) < 1e-3:
                raise ValueError("sweep(up=...) cannot follow a curve that runs parallel to `up`.")
            y = y / np.linalg.norm(y)
            upright.append(replace(fr, normal=np.cross(y, fr.tangent), binormal=y))
        frames = upright
    loops = [profile.points, *profile.holes]
    base_pts = np.vstack(loops)  # (M, 2), the outline first and then every hole
    m = len(base_pts)
    after = np.concatenate([start + np.roll(np.arange(len(loop)), -1) for start, loop in zip(np.cumsum([0, *map(len, loops[:-1])]), loops)])

    rings3: list[np.ndarray] = []
    uvs_list: list[np.ndarray] = []
    ring_u = np.linspace(0.0, 1.0, m, endpoint=False)

    for i, fr in enumerate(frames):
        t = i / max(n_samples if curve.closed else (n_samples - 1), 1)
        sx, sy = 1.0, 1.0
        if scale_fn is not None:
            sc = scale_fn(t)
            if isinstance(sc, (tuple, list, np.ndarray)):
                sx, sy = float(sc[0]), float(sc[1])
            else:
                sx = sy = float(sc)
        tw = twist_fn(t) if twist_fn is not None else (twist_deg * t)
        rad = math.radians(tw)
        ca, sa = math.cos(rad), math.sin(rad)

        px = base_pts[:, 0] * sx
        py = base_pts[:, 1] * sy
        rx = px * ca - py * sa
        ry = px * sa + py * ca

        ring = fr.origin[None, :] + rx[:, None] * fr.normal[None, :] + ry[:, None] * fr.binormal[None, :]
        rings3.append(ring)
        uvs_list.append(np.column_stack([ring_u, np.full(m, t * max(curve.length, 1e-4))]))

    verts = np.vstack(rings3)
    uvs = np.vstack(uvs_list).astype(np.float32)
    faces: list[list[int]] = []

    _warn_if_folded(np.asarray(rings3), np.asarray([fr.origin for fr in frames]), curve.closed)

    n_rings = len(rings3)
    n_segs = n_rings if curve.closed else (n_rings - 1)
    for i in range(n_segs):
        inext = (i + 1) % n_rings
        b0 = i * m
        b1 = inext * m
        for j, jn in enumerate(after.tolist()):
            faces.append([b0 + j, b0 + jn, b1 + jn])
            faces.append([b0 + j, b1 + jn, b1 + j])

    if cap and not curve.closed:
        # Triangulate start and end caps via earcut on base_pts
        _, cap_tris = profile.triangulate()
        # Start cap (outward normal = -tangent)
        for tri in cap_tris:
            faces.append([int(tri[0]), int(tri[2]), int(tri[1])])
        # End cap (outward normal = +tangent)
        end_base = (n_rings - 1) * m
        for tri in cap_tris:
            faces.append([end_base + int(tri[0]), end_base + int(tri[1]), end_base + int(tri[2])])

    mesh = MeshData(
        vertices=verts,
        faces=np.asarray(faces, dtype=np.int32),
        uvs=uvs,
        crease_angle=crease_angle,
        uv_mode="box",
    ).fix_winding()

    f_start = frames[0]
    f_mid = frames[len(frames) // 2]
    f_end = frames[-1]
    mesh.sockets["start"] = make_socket("start", f_start.origin, -f_start.tangent, f_start.normal)
    mesh.sockets["mid"] = make_socket("mid", f_mid.origin, f_mid.normal, f_mid.tangent)
    mesh.sockets["end"] = make_socket("end", f_end.origin, f_end.tangent, f_end.normal)
    return mesh


def loft(
    sections: Sequence[tuple[Profile2D, CurveFrame | float | Vec3Like]],
    closed_loop: bool = False,
    cap: bool = True,
    resample_count: int | None = None,
    crease_angle: float = 48.0,
) -> MeshData:
    """Loft smoothly between arbitrary 2D cross-section profiles placed along frames or Y-heights.

    Each section entry can be:
    - `(Profile2D, CurveFrame)` — arbitrary 3D orientation along a curve!
    - `(Profile2D, y_float)` — horizontal cross-section in XZ at height Y!
    - `(Profile2D, (x, y, z))` — horizontal cross-section centered at (x, y, z)!
    """
    if len(sections) < 2:
        raise ValueError("loft requires at least 2 sections")
    if any(s[0].holes for s in sections):
        raise ValueError("loft: profiles with holes are not supported. Loft the outline and the hole, then csg_subtract(outline, hole).")

    m = resample_count or max(len(s[0].points) for s in sections)
    m = max(int(m), 8)

    rings3: list[np.ndarray] = []
    frames: list[CurveFrame] = []

    for prof, placement in sections:
        p = prof.resample(m) if len(prof.points) != m else prof
        if isinstance(placement, CurveFrame):
            fr = placement
        elif isinstance(placement, (int, float)):
            fr = CurveFrame(
                origin=np.array([0.0, float(placement), 0.0], dtype=np.float64),
                tangent=np.array([0.0, 1.0, 0.0], dtype=np.float64),
                normal=np.array([1.0, 0.0, 0.0], dtype=np.float64),
                binormal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            )
        else:
            o = as_vec3(placement)
            fr = CurveFrame(
                origin=o,
                tangent=np.array([0.0, 1.0, 0.0], dtype=np.float64),
                normal=np.array([1.0, 0.0, 0.0], dtype=np.float64),
                binormal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            )
        frames.append(fr)
        ring = fr.origin[None, :] + p.points[:, 0:1] * fr.normal[None, :] + p.points[:, 1:2] * fr.binormal[None, :]
        if rings3:
            ring = _align_ring_seam(rings3[-1], ring)
        rings3.append(ring)

    verts = np.vstack(rings3)
    faces: list[list[int]] = []
    n_rings = len(rings3)
    n_segs = n_rings if closed_loop else (n_rings - 1)
    for i in range(n_segs):
        inext = (i + 1) % n_rings
        b0 = i * m
        b1 = inext * m
        for j in range(m):
            jn = (j + 1) % m
            faces.append([b0 + j, b0 + jn, b1 + jn])
            faces.append([b0 + j, b1 + jn, b1 + j])

    if cap and not closed_loop:
        # Cap start (outward = -tangent -> flip CCW) & end (outward = +tangent -> keep CCW)
        def _cap_ring(ring_idx: int, flip: bool) -> None:
            nonlocal verts
            base = ring_idx * m
            fr = frames[ring_idx]
            pts3 = rings3[ring_idx]
            rel = pts3 - fr.origin[None, :]
            pts2 = np.column_stack([rel @ fr.normal, rel @ fr.binormal])
            area2 = float(np.sum(pts2[:, 0] * np.roll(pts2[:, 1], -1) - np.roll(pts2[:, 0], -1) * pts2[:, 1]))
            need_flip = flip if area2 >= 0.0 else (not flip)

            # Check if ring is strictly star-shaped about its centroid -> centroid fan is 100% watertight even with collinear edge points!
            ctr2 = pts2.mean(axis=0)
            rel_c = pts2 - ctr2[None, :]
            nxt_c = np.roll(rel_c, -1, axis=0)
            cross_z = rel_c[:, 0] * nxt_c[:, 1] - rel_c[:, 1] * nxt_c[:, 0]
            star_ok = (np.all(cross_z > 1e-12) if area2 >= 0.0 else np.all(cross_z < -1e-12))

            if star_ok:
                c_idx = len(verts)
                verts = np.vstack([verts, [pts3.mean(axis=0)]])
                for j in range(m):
                    jn = (j + 1) % m
                    if need_flip:
                        faces.append([c_idx, base + jn, base + j])
                    else:
                        faces.append([c_idx, base + j, base + jn])
                return

            import mapbox_earcut as earcut

            tris = earcut.triangulate_float64(pts2, np.array([m], dtype=np.uint32)).reshape(-1, 3)
            for t in tris:
                if need_flip:
                    faces.append([base + int(t[0]), base + int(t[2]), base + int(t[1])])
                else:
                    faces.append([base + int(t[0]), base + int(t[1]), base + int(t[2])])

        _cap_ring(0, flip=True)
        _cap_ring(n_rings - 1, flip=False)

    mesh = MeshData(verts, np.asarray(faces, dtype=np.int32), crease_angle=crease_angle, uv_mode="box").fix_winding()
    mesh.sockets["start"] = make_socket("start", frames[0].origin, -frames[0].tangent, frames[0].normal)
    mesh.sockets["end"] = make_socket("end", frames[-1].origin, frames[-1].tangent, frames[-1].normal)
    return mesh


def loft_along_curve(
    curve: Curve3D,
    profile_stops: Sequence[tuple[float, Profile2D]],
    samples: int = 32,
    cap: bool = True,
    resample_count: int = 24,
    crease_angle: float = 48.0,
) -> MeshData:
    """Smoothly interpolate between multiple Profile2D stops at parameter t in [0, 1] along a 3D Curve3D!

    Ideal for forged pickaxe beaks, ergonomic handles, tennis racket Y-throats, and organic tapers.
    """
    if any(p.holes for _, p in profile_stops):
        raise ValueError("loft_along_curve: profiles with holes are not supported. Loft the outline and the hole, then csg_subtract(outline, hole).")
    stops = sorted([(float(t), p.resample(resample_count)) for t, p in profile_stops], key=lambda x: x[0])
    ts = np.linspace(0.0, 1.0, max(int(samples), len(stops)), endpoint=not curve.closed)
    sections: list[tuple[Profile2D, CurveFrame]] = []

    # Pre-align stop profiles in 2D to prevent twisting
    aligned_pts = [stops[0][1].points]
    for idx in range(1, len(stops)):
        prev = aligned_pts[-1]
        cur = stops[idx][1].points
        best = cur
        best_cost = float("inf")
        for s in range(resample_count):
            rolled = np.roll(cur, -s, axis=0)
            c = float(np.sum((prev - rolled) ** 2))
            if c < best_cost:
                best_cost = c
                best = rolled
        aligned_pts.append(best)

    stop_ts = [s[0] for s in stops]
    for t in ts:
        fr = curve.frame_at(float(t))
        if t <= stop_ts[0]:
            pts = aligned_pts[0]
        elif t >= stop_ts[-1]:
            pts = aligned_pts[-1]
        else:
            k = int(np.searchsorted(stop_ts, t, side="right")) - 1
            k = max(0, min(k, len(stops) - 2))
            u = (t - stop_ts[k]) / max(stop_ts[k + 1] - stop_ts[k], 1e-9)
            # Smoothstep blend for organic curvature transitions
            u_s = u * u * (3.0 - 2.0 * u)
            pts = (1.0 - u_s) * aligned_pts[k] + u_s * aligned_pts[k + 1]
        sections.append((Profile2D(pts), fr))

    return loft(sections, closed_loop=curve.closed, cap=cap, resample_count=resample_count, crease_angle=crease_angle)


def tube_along_curve(
    curve: Curve3D,
    radius: float = 0.02,
    radius_end: float | None = None,
    segments: int = 16,
    samples: int | None = None,
    cap: bool = True,
) -> MeshData:
    """Quick circular tube swept along any Curve3D (pipes, branches, ropes, strings, rails)."""
    r1 = float(radius)
    r2 = r1 if radius_end is None else float(radius_end)
    prof = Profile2D.circle(1.0, segments=segments)
    return sweep(
        prof,
        curve,
        scale_fn=lambda t: r1 + (r2 - r1) * t,
        samples=samples,
        cap=cap,
        crease_angle=70.0,
    )


def string_lattice(
    rx: float,
    ry: float,
    mains: int = 16,
    crosses: int = 19,
    string_radius: float = 0.00085,
    weave_amp: float = 0.0006,
    center: Vec3Like = (0.0, 0.0, 0.0),
    plane: str = "xy",
    segments: int = 6,
) -> MeshData:
    """Interwoven over/under string bed clipped accurately to an ellipse (tennis rackets, nets, grates)."""
    c = as_vec3(center)
    meshes: list[MeshData] = []
    # Main strings (along vertical V axis, spaced along U)
    u_positions = np.linspace(-rx * 0.90, rx * 0.90, mains)
    v_positions = np.linspace(-ry * 0.90, ry * 0.90, crosses)

    def _to_world(u_arr: np.ndarray, v_arr: np.ndarray, w_arr: np.ndarray) -> np.ndarray:
        if plane == "xy":
            return np.column_stack([u_arr, v_arr, w_arr]) + c
        if plane == "xz":
            return np.column_stack([u_arr, w_arr, v_arr]) + c
        return np.column_stack([w_arr, u_arr, v_arr]) + c

    # Build mains
    for mi, u in enumerate(u_positions):
        ratio = (u / rx) ** 2
        if ratio >= 0.995:
            continue
        v_lim = ry * math.sqrt(max(1.0 - ratio, 0.0)) * 0.99
        vs = np.linspace(-v_lim, v_lim, crosses + 2)
        ws = np.zeros_like(vs)
        for idx, v in enumerate(vs):
            # Smooth over/under weave synchronized with cross positions
            phase = ((v / max(ry * 0.90, 1e-6)) * (crosses - 1) * 0.5) * math.pi + mi * math.pi
            ws[idx] = weave_amp * math.sin(phase)
        # Pin ends flush to center plane so strings enter grommets cleanly
        ws[0] = 0.0
        ws[-1] = 0.0
        pts = _to_world(np.full_like(vs, u), vs, ws)
        meshes.append(tube_along_curve(Curve3D(pts), radius=string_radius, segments=segments, cap=True))

    # Build crosses
    for ci, v in enumerate(v_positions):
        ratio = (v / ry) ** 2
        if ratio >= 0.995:
            continue
        u_lim = rx * math.sqrt(max(1.0 - ratio, 0.0)) * 0.99
        us = np.linspace(-u_lim, u_lim, mains + 2)
        ws = np.zeros_like(us)
        for idx, u in enumerate(us):
            phase = ((u / max(rx * 0.90, 1e-6)) * (mains - 1) * 0.5) * math.pi + ci * math.pi + math.pi
            ws[idx] = weave_amp * math.sin(phase)
        ws[0] = 0.0
        ws[-1] = 0.0
        pts = _to_world(us, np.full_like(us, v), ws)
        meshes.append(tube_along_curve(Curve3D(pts), radius=string_radius, segments=segments, cap=True))

    out = MeshData.combine(meshes)
    out.sockets["center"] = make_socket("center", c, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    return out


def roof_gable(
    width: float,
    length: float,
    pitch_height: float,
    overhang: float = 0.25,
    thickness: float = 0.14,
) -> MeshData:
    """Architectural pitched gable roof resting at y=0 at eaves bottom, ridge along Z."""
    hw = width * 0.5 + overhang
    t = thickness
    # Left & right roof slope slabs
    slope_len = math.hypot(hw, pitch_height)
    ang_deg = math.degrees(math.atan2(pitch_height, hw))

    from .primitives import box

    left_slab = (
        box(slope_len + t * 0.5, t, length + 2.0 * overhang, bevel=min(t * 0.12, 0.02))
        .rotate(0.0, 0.0, ang_deg)
        .translate(-hw * 0.5, pitch_height * 0.5 + t * 0.35, 0.0)
    )
    right_slab = (
        box(slope_len + t * 0.5, t, length + 2.0 * overhang, bevel=min(t * 0.12, 0.02))
        .rotate(0.0, 0.0, -ang_deg)
        .translate(hw * 0.5, pitch_height * 0.5 + t * 0.35, 0.0)
    )
    ridge_beam = box(t * 1.15, t * 1.15, length + 2.0 * overhang + 0.04, bevel=0.015).translate(
        0.0, pitch_height + t * 0.45, 0.0
    )
    # Gable triangular infill front & back
    gable_prof = Profile2D(np.array([[-width * 0.5, 0.0], [width * 0.5, 0.0], [0.0, pitch_height]]))
    gable_solid = extrude(gable_prof, height=length, center_y=True).rotate(90.0, 0.0, 0.0)
    # Note: rotate(+90 X) maps (x, y_extrude, z_prof) -> (x, -z_prof, y_extrude); build clean direct prism
    g_verts = np.array(
        [
            [-width * 0.5, 0.0, -length * 0.5],
            [width * 0.5, 0.0, -length * 0.5],
            [0.0, pitch_height, -length * 0.5],
            [-width * 0.5, 0.0, length * 0.5],
            [width * 0.5, 0.0, length * 0.5],
            [0.0, pitch_height, length * 0.5],
        ],
        dtype=np.float64,
    )
    g_faces = np.array(
        [
            [0, 2, 1],
            [3, 4, 5],
            [0, 1, 4],
            [0, 4, 3],
            [1, 2, 5],
            [1, 5, 4],
            [2, 0, 3],
            [2, 3, 5],
        ],
        dtype=np.int32,
    )
    gable_mesh = MeshData(g_verts, g_faces, crease_angle=35.0).fix_winding()
    _ = gable_solid
    out = MeshData.combine([left_slab, right_slab, ridge_beam, gable_mesh])
    out.sockets["bottom"] = make_socket("bottom", [0.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0])
    out.sockets["ridge"] = make_socket("ridge", [0.0, pitch_height + t, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    return out
