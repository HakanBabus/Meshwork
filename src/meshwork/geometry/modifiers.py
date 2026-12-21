"""Mesh modifiers: vectorized Loop/crease subdivision, procedural 3D displacement, deformations, shell, smoothing."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import trimesh

from ..core.math3d import normalize_rows
from ..core.mesh import MeshData
from ..core.noise import fbm3d, ridged2d, worley3d
from .csg import csg_subtract


def _smooth_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    for k in range(3):
        np.add.at(vn, faces[:, k], cross)
    return normalize_rows(vn)


def _subdivide_loop_step(verts: np.ndarray, faces: np.ndarray, crease_angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Single vectorized Loop subdivision step with dihedral crease-angle preservation!

    Edges sharper than `crease_angle` (and boundary edges) remain crisp linear creases,
    while smooth regions subdivide into silky C2-continuous organic surfaces.
    """
    V = len(verts)
    F = len(faces)

    # Compute face normals for crease detection
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = normalize_rows(np.cross(v1 - v0, v2 - v0))

    # Collect all 3F half-edges: (u, v, opp_vert, face_idx)
    e0 = np.column_stack([faces[:, 0], faces[:, 1], faces[:, 2], np.arange(F)])
    e1 = np.column_stack([faces[:, 1], faces[:, 2], faces[:, 0], np.arange(F)])
    e2 = np.column_stack([faces[:, 2], faces[:, 0], faces[:, 1], np.arange(F)])
    he = np.vstack([e0, e1, e2])

    u_min = np.minimum(he[:, 0], he[:, 1])
    u_max = np.maximum(he[:, 0], he[:, 1])
    edge_keys = u_min.astype(np.int64) * (V + 1) + u_max.astype(np.int64)

    order = np.argsort(edge_keys, kind="mergesort")
    keys_sorted = edge_keys[order]
    he_sorted = he[order]

    # Identify unique edges and pair adjacent half-edges
    uniq_mask = np.concatenate([[True], keys_sorted[1:] != keys_sorted[:-1]])
    uniq_starts = np.nonzero(uniq_mask)[0]
    uniq_counts = np.diff(np.concatenate([uniq_starts, [len(keys_sorted)]]))
    E = len(uniq_starts)

    # Map each original half-edge (3F) to unique edge index [0..E-1]
    he_to_edge = np.empty(3 * F, dtype=np.int32)
    edge_ids_sorted = np.repeat(np.arange(E, dtype=np.int32), uniq_counts)
    he_to_edge[order] = edge_ids_sorted

    # Endpoints of each unique edge
    first_he = he_sorted[uniq_starts]
    eu = first_he[:, 0]
    ev = first_he[:, 1]

    # Determine interior smooth edges vs boundary/crease edges
    is_interior = uniq_counts == 2
    cos_thresh = math.cos(math.radians(crease_angle))

    # Build odd (edge) vertices
    edge_verts = 0.5 * (verts[eu] + verts[ev])
    is_crease = ~is_interior

    interior_idx = np.nonzero(is_interior)[0]
    if len(interior_idx) > 0:
        s1 = uniq_starts[interior_idx]
        s2 = s1 + 1
        f1 = he_sorted[s1, 3]
        f2 = he_sorted[s2, 3]
        dots = np.einsum("ij,ij->i", fn[f1], fn[f2])
        smooth_local = dots >= cos_thresh
        smooth_e = interior_idx[smooth_local]
        sharp_e = interior_idx[~smooth_local]
        is_crease[sharp_e] = True

        if len(smooth_e) > 0:
            ss1 = uniq_starts[smooth_e]
            ss2 = ss1 + 1
            opp1 = he_sorted[ss1, 2]
            opp2 = he_sorted[ss2, 2]
            edge_verts[smooth_e] = (
                0.375 * (verts[eu[smooth_e]] + verts[ev[smooth_e]])
                + 0.125 * (verts[opp1] + verts[opp2])
            )

    # Update even (original) vertices
    # Count total neighbors and crease neighbors per vertex
    deg = np.zeros(V, dtype=np.int32)
    nbr_sum = np.zeros((V, 3), dtype=np.float64)
    np.add.at(deg, eu, 1)
    np.add.at(deg, ev, 1)
    np.add.at(nbr_sum, eu, verts[ev])
    np.add.at(nbr_sum, ev, verts[eu])

    crease_deg = np.zeros(V, dtype=np.int32)
    crease_sum = np.zeros((V, 3), dtype=np.float64)
    c_idx = np.nonzero(is_crease)[0]
    if len(c_idx) > 0:
        cu, cv = eu[c_idx], ev[c_idx]
        np.add.at(crease_deg, cu, 1)
        np.add.at(crease_deg, cv, 1)
        np.add.at(crease_sum, cu, verts[cv])
        np.add.at(crease_sum, cv, verts[cu])

    new_even = verts.copy()
    # Smooth interior vertices: Loop rule
    smooth_v = (crease_deg == 0) & (deg >= 3)
    if np.any(smooth_v):
        n = deg[smooth_v].astype(np.float64)
        beta = np.where(n == 3, 3.0 / 16.0, 3.0 / (8.0 * n))
        new_even[smooth_v] = (1.0 - n * beta)[:, None] * verts[smooth_v] + beta[:, None] * nbr_sum[smooth_v]

    # Crease/boundary vertices with exactly 2 crease neighbors: 1/8, 6/8, 1/8 rule
    crease2_v = crease_deg == 2
    if np.any(crease2_v):
        new_even[crease2_v] = 0.75 * verts[crease2_v] + 0.125 * crease_sum[crease2_v]
    # Corners (crease_deg >= 3) stay pinned at original position!

    # Assemble subdivided faces: 4 triangles per original triangle
    e_f0 = V + he_to_edge[:F]
    e_f1 = V + he_to_edge[F : 2 * F]
    e_f2 = V + he_to_edge[2 * F : 3 * F]
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]

    t0 = np.column_stack([a, e_f0, e_f2])
    t1 = np.column_stack([b, e_f1, e_f0])
    t2 = np.column_stack([c, e_f2, e_f1])
    t3 = np.column_stack([e_f0, e_f1, e_f2])

    new_verts = np.vstack([new_even, edge_verts])
    new_faces = np.vstack([t0, t1, t2, t3]).astype(np.int32)
    return new_verts, new_faces


def subdivide(mesh: MeshData, levels: int = 1, crease_angle: float = 42.0) -> MeshData:
    """Smooth Loop subdivision with automatic sharp-edge crease preservation."""
    tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=True)
    verts = np.asarray(tm.vertices, dtype=np.float64)
    faces = np.asarray(tm.faces, dtype=np.int32)
    for _ in range(max(int(levels), 1)):
        verts, faces = _subdivide_loop_step(verts, faces, float(crease_angle))
    return MeshData(
        vertices=verts,
        faces=faces,
        crease_angle=mesh.crease_angle,
        uv_mode=mesh.uv_mode,
        uv_scale=mesh.uv_scale,
        sockets=dict(mesh.sockets),
    ).fix_winding()


def displace(
    mesh: MeshData,
    strength: float = 0.008,
    scale: float = 12.0,
    kind: str = "fbm",
    octaves: int = 4,
    seed: int = 0,
    mask_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> MeshData:
    """Vectorized 3D procedural vertex displacement along normals.

    `kind`: `"fbm"` (organic rock/wood), `"hammered"` (forged iron dimples),
    `"worley"` (faceted stone), `"ridged"` (craggy rock), `"bark"` (vertical wood/bark ridges).
    """
    out = mesh.copy()
    verts = out.vertices
    norms = _smooth_vertex_normals(verts, out.faces)
    p = verts * float(scale)

    if kind == "hammered":
        d = worley3d(p[:, 0], p[:, 1], p[:, 2], seed=seed)
        # Concave smooth hammer strikes
        field = -np.clip(1.0 - d * 1.4, 0.0, 1.0) ** 2 + 0.15 * fbm3d(p[:, 0], p[:, 1], p[:, 2], octaves=2, seed=seed + 7)
    elif kind == "worley":
        d = worley3d(p[:, 0], p[:, 1], p[:, 2], seed=seed)
        field = (d - 0.5) * 1.6
    elif kind == "ridged":
        f = fbm3d(p[:, 0], p[:, 1], p[:, 2], octaves=octaves, seed=seed)
        field = (1.0 - np.abs(f)) ** 2 - 0.5
    elif kind == "bark":
        field = fbm3d(p[:, 0] * 1.8, p[:, 1] * 0.25, p[:, 2] * 1.8, octaves=octaves, seed=seed)
    else:
        field = fbm3d(p[:, 0], p[:, 1], p[:, 2], octaves=octaves, seed=seed)

    if mask_fn is not None:
        mask = np.asarray(mask_fn(verts), dtype=np.float64).reshape(-1)
        field = field * mask

    out.vertices = verts + norms * (field * float(strength))[:, None]
    return out.fix_winding()


def deform_taper(
    mesh: MeshData,
    axis: str = "y",
    start_scale: float = 1.0,
    end_scale: float = 0.5,
    power: float = 1.0,
) -> MeshData:
    """Parametric taper along `axis` (`x`, `y`, `z`)."""
    ax = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    other = [i for i in (0, 1, 2) if i != ax]
    out = mesh.copy()
    bmin, bmax = out.bounds
    span = max(float(bmax[ax] - bmin[ax]), 1e-9)
    t = np.clip((out.vertices[:, ax] - bmin[ax]) / span, 0.0, 1.0) ** float(power)
    sc = start_scale + (end_scale - start_scale) * t
    c = out.center_point
    for o in other:
        out.vertices[:, o] = c[o] + (out.vertices[:, o] - c[o]) * sc
    return out


def deform_bulge(
    mesh: MeshData,
    amount: float = 0.2,
    axis: str = "y",
    center_t: float = 0.5,
    width: float = 0.3,
) -> MeshData:
    """Gaussian swell/pinch along `axis` (ideal for ergonomic handles & organic forms)."""
    ax = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    other = [i for i in (0, 1, 2) if i != ax]
    out = mesh.copy()
    bmin, bmax = out.bounds
    span = max(float(bmax[ax] - bmin[ax]), 1e-9)
    t = (out.vertices[:, ax] - bmin[ax]) / span
    bump = 1.0 + float(amount) * np.exp(-0.5 * ((t - float(center_t)) / max(float(width), 1e-4)) ** 2)
    c = out.center_point
    for o in other:
        out.vertices[:, o] = c[o] + (out.vertices[:, o] - c[o]) * bump
    return out


def deform_bend(mesh: MeshData, angle_deg: float = 30.0, along_axis: str = "x", bend_toward: str = "y") -> MeshData:
    """Smooth circular-arc bend of a mesh along `along_axis` curving toward `bend_toward`."""
    if abs(angle_deg) < 1e-4:
        return mesh.copy()
    a_idx = {"x": 0, "y": 1, "z": 2}[along_axis.lower()]
    b_idx = {"x": 0, "y": 1, "z": 2}[bend_toward.lower()]
    out = mesh.copy()
    bmin, bmax = out.bounds
    L = max(float(bmax[a_idx] - bmin[a_idx]), 1e-9)
    mid_a = 0.5 * (bmin[a_idx] + bmax[a_idx])
    mid_b = 0.5 * (bmin[b_idx] + bmax[b_idx])

    rad_total = math.radians(angle_deg)
    R = L / rad_total

    u = out.vertices[:, a_idx] - mid_a
    v = out.vertices[:, b_idx] - mid_b
    theta = u / R
    r_eff = R - v

    new_u = r_eff * np.sin(theta)
    new_v = R - r_eff * np.cos(theta)
    out.vertices[:, a_idx] = mid_a + new_u
    out.vertices[:, b_idx] = mid_b + new_v
    return out.fix_winding()


def deform_twist(mesh: MeshData, angle_deg: float = 90.0, axis: str = "y") -> MeshData:
    """Twist a mesh linearly along `axis`."""
    ax = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    o0, o1 = [i for i in (0, 1, 2) if i != ax]
    out = mesh.copy()
    bmin, bmax = out.bounds
    span = max(float(bmax[ax] - bmin[ax]), 1e-9)
    t = (out.vertices[:, ax] - bmin[ax]) / span - 0.5
    ang = t * math.radians(angle_deg)
    ca, sa = np.cos(ang), np.sin(ang)
    c = out.center_point
    x = out.vertices[:, o0] - c[o0]
    y = out.vertices[:, o1] - c[o1]
    out.vertices[:, o0] = c[o0] + x * ca - y * sa
    out.vertices[:, o1] = c[o1] + x * sa + y * ca
    return out


def smooth_taubin(mesh: MeshData, iterations: int = 3, lam: float = 0.45, mu: float = -0.48) -> MeshData:
    """Volume-preserving Taubin smoothing (removes jagged facets without shrinking the solid)."""
    tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=True)
    verts = np.asarray(tm.vertices, dtype=np.float64)
    faces = np.asarray(tm.faces, dtype=np.int32)
    V = len(verts)

    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    u = np.concatenate([edges[:, 0], edges[:, 1]])
    v = np.concatenate([edges[:, 1], edges[:, 0]])
    deg = np.bincount(u, minlength=V).astype(np.float64)
    deg = np.maximum(deg, 1.0)

    def _step(pts: np.ndarray, factor: float) -> np.ndarray:
        avg = np.zeros_like(pts)
        np.add.at(avg, u, pts[v])
        avg /= deg[:, None]
        return pts + factor * (avg - pts)

    for _ in range(max(int(iterations), 1)):
        verts = _step(verts, lam)
        verts = _step(verts, mu)

    return MeshData(
        vertices=verts,
        faces=faces,
        crease_angle=mesh.crease_angle,
        uv_mode=mesh.uv_mode,
        uv_scale=mesh.uv_scale,
        sockets=dict(mesh.sockets),
    ).fix_winding()


def shell(mesh: MeshData, thickness: float = 0.01) -> MeshData:
    """Hollow out a solid mesh by offsetting inward and subtracting cleanly via Manifold3D."""
    tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=True)
    verts = np.asarray(tm.vertices, dtype=np.float64)
    faces = np.asarray(tm.faces, dtype=np.int32)
    norms = _smooth_vertex_normals(verts, faces)
    inner = MeshData(verts - norms * float(thickness), faces).fix_winding()
    return csg_subtract(mesh, inner)
