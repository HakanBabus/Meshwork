"""Watertight CSG boolean operations backed by C++ Manifold3D."""

from __future__ import annotations

import manifold3d as m3d
import numpy as np

from ..core.math3d import Vec3Like, as_vec3, normalize
from ..core.mesh import MeshData
from ..core.topology import is_closed, weld


def _to_manifold(mesh: MeshData) -> m3d.Manifold:
    """Convert MeshData to a clean Manifold3D solid, auto-merging duplicate vertices."""
    if not mesh.triangle_count or not mesh.vertex_count or not np.isfinite(mesh.vertices).all():
        raise ValueError("CSG requires a nonempty manifold solid with finite vertices.")

    def convert(v: np.ndarray, f: np.ndarray) -> m3d.Manifold:
        solid = m3d.Mesh(vert_properties=np.ascontiguousarray(v, dtype=np.float32), tri_verts=np.ascontiguousarray(f, dtype=np.uint32))
        solid.merge()
        return m3d.Manifold(solid)

    # Older Manifold3D versions return an empty result. Newer versions can raise instead.
    manifold_error = getattr(m3d, "ManifoldError", ValueError)
    verts, faces = weld(mesh.vertices, mesh.faces)
    if mesh.signed_volume < 0.0 and is_closed(faces):
        faces = faces[:, ::-1]
    try:
        man = convert(verts, faces)
    except manifold_error:
        man = m3d.Manifold()
    if man.is_empty() or man.volume() <= 0.0:
        fixed = mesh.repair(weld_tol=0.0)
        try:
            man = convert(fixed.vertices, fixed.faces)
        except manifold_error as exc:
            raise ValueError(f"CSG requires a nonempty manifold solid; operand could not be converted ({exc}).") from exc
    if man.is_empty() or man.volume() <= 0.0:
        raise ValueError(f"CSG requires a nonempty manifold solid; operand could not be converted ({man.status()}).")
    return man


def _from_manifold(man: m3d.Manifold, template: MeshData | None = None) -> MeshData:
    def _extract(m: m3d.Manifold) -> tuple[np.ndarray, np.ndarray]:
        out_m = m.to_mesh()
        return np.asarray(out_m.vert_properties[:, :3], dtype=np.float64), np.asarray(out_m.tri_verts, dtype=np.int32)

    # Always run an ultra-fine 20um simplify() pass on CSG output to eliminate near-collinear
    # boolean sliver triangles BEFORE downstream transforms/float32 GLB quantization!
    m_clean = man.simplify(2e-5)
    if not m_clean.is_empty():
        man = m_clean
    verts, faces = _extract(man)
    if len(faces) > 0:
        v32 = verts.astype(np.float32).astype(np.float64)
        areas = 0.5 * np.linalg.norm(np.cross(v32[faces[:, 1]] - v32[faces[:, 0]], v32[faces[:, 2]] - v32[faces[:, 0]]), axis=1)
        if np.any(areas <= 1e-11):
            for eps in (5e-5, 1e-4, 2e-4):
                m_s = man.simplify(eps)
                if m_s.is_empty():
                    break
                vs, fs = _extract(m_s)
                if len(fs) == 0:
                    break
                vs32 = vs.astype(np.float32).astype(np.float64)
                a2 = 0.5 * np.linalg.norm(np.cross(vs32[fs[:, 1]] - vs32[fs[:, 0]], vs32[fs[:, 2]] - vs32[fs[:, 0]]), axis=1)
                verts, faces = vs, fs
                if not np.any(a2 <= 1e-11):
                    break

    crease = 38.0 if template is None else template.crease_angle
    uv_mode = "box" if template is None else template.uv_mode
    uv_scale = 1.0 if template is None else template.uv_scale
    sockets = {} if template is None else dict(template.sockets)
    return MeshData(
        vertices=verts,
        faces=faces,
        crease_angle=crease,
        uv_mode=uv_mode,
        uv_scale=uv_scale,
        sockets=sockets,
    )


def csg_union(base: MeshData, *others: MeshData) -> MeshData:
    """Exact watertight boolean union (base + others)."""
    acc = _to_manifold(base)
    for o in others:
        acc = acc + _to_manifold(o)
    if acc.is_empty():
        raise ValueError("CSG union produced an empty mesh.")
    return _from_manifold(acc, template=base)


def csg_subtract(base: MeshData, *cutters: MeshData) -> MeshData:
    """Exact watertight boolean difference (base - cutters)."""
    acc = _to_manifold(base)
    for c in cutters:
        acc = acc - _to_manifold(c)
    if acc.is_empty():
        raise ValueError("CSG subtract removed the entire mesh (result is empty).")
    return _from_manifold(acc, template=base)


def csg_intersect(base: MeshData, *others: MeshData) -> MeshData:
    """Exact watertight boolean intersection (base & others)."""
    acc = _to_manifold(base)
    for o in others:
        acc = acc ^ _to_manifold(o)
    if acc.is_empty():
        raise ValueError("CSG intersect produced an empty mesh (shapes do not overlap).")
    return _from_manifold(acc, template=base)


def csg_hull(*meshes: MeshData) -> MeshData:
    """Exact 3D convex hull across one or more meshes."""
    if not meshes:
        raise ValueError("csg_hull requires at least one mesh")
    man_list = [_to_manifold(m) for m in meshes]
    hulled = m3d.Manifold.batch_hull(man_list)
    return _from_manifold(hulled, template=meshes[0])


def csg_slice(mesh: MeshData, normal: Vec3Like = (0.0, 1.0, 0.0), offset: float = 0.0) -> MeshData:
    """Trim mesh keeping the half-space where dot(p, normal) <= offset."""
    n = normalize(as_vec3(normal))
    man = _to_manifold(mesh)
    trimmed = man.trim_by_plane((-n).tolist(), -float(offset))  # Manifold keeps the side the normal points to
    if trimmed.is_empty():
        raise ValueError(f"csg_slice removed the entire mesh: nothing lies below offset {offset} along {n.round(3).tolist()}.")
    return _from_manifold(trimmed, template=mesh)
