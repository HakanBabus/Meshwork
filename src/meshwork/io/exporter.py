"""Scene export and game LODs."""

from __future__ import annotations

from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ..core.mesh import MeshData
from ..scene.scene import Scene
from .formats import WRITERS


def _thin_leaves(mesh: MeshData, ratio: float) -> MeshData | None:
    """Fewer, larger leaves for foliage made of separate four-corner leaves. None for any other mesh."""
    n = len(mesh.vertices) // 4
    if len(mesh.vertices) != len(mesh.faces) or len(mesh.vertices) != 4 * n or not np.array_equal(mesh.faces // 4, np.arange(n).repeat(4)[:, None].repeat(3, axis=1)):
        return None
    keep = np.unique(np.linspace(0, n - 1, max(int(n * ratio), 1)).astype(int))
    leaves = mesh.vertices.reshape(n, 4, 3)[keep]
    grow = min((n / len(keep)) ** 0.5, 2.0)
    leaves = leaves[:, :1] + (leaves - leaves[:, :1]) * grow
    faces = mesh.faces.reshape(n, 4, 3)[keep] % 4 + 4 * np.arange(len(keep))[:, None, None]
    out = mesh.copy()
    out.vertices, out.faces = leaves.reshape(-1, 3), faces.reshape(-1, 3).astype(np.int32)
    if mesh.vertex_colors is not None:
        out.vertex_colors = mesh.vertex_colors.reshape(n, 4, 4)[keep].reshape(-1, 4)
    return out


def _surface_data(mesh: MeshData) -> np.ndarray | None:
    """Texture coordinates and colours stored per vertex, which have to follow the surface when it is reduced."""
    n = len(mesh.vertices)
    columns = []
    if mesh.uv_mode == "preserve" and mesh.uvs is not None and len(mesh.uvs) == n:
        columns.append(mesh.uvs)
    if mesh.vertex_colors is not None and len(mesh.vertex_colors) == n:
        columns.append(mesh.vertex_colors)
    return np.hstack(columns) if columns else None


def _solid_with_data(mesh: MeshData, data: np.ndarray) -> Any:
    """A Manifold solid whose vertices carry `data`. Copies of a vertex along a texture seam stay separate but are linked."""
    import manifold3d as m3d

    keys = np.round(mesh.vertices * 1e8).astype(np.int64)
    _, first, group = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    lead = first[group.reshape(-1)]
    copies = np.flatnonzero(lead != np.arange(len(lead)))
    corner = lead[mesh.faces]
    whole = (corner[:, 0] != corner[:, 1]) & (corner[:, 1] != corner[:, 2]) & (corner[:, 2] != corner[:, 0])
    return m3d.Manifold(
        m3d.Mesh(
            vert_properties=np.hstack([mesh.vertices[lead], data]).astype(np.float32),
            tri_verts=mesh.faces[whole].astype(np.uint32),
            merge_from_vert=copies.astype(np.uint32),
            merge_to_vert=lead[copies].astype(np.uint32),
        )
    )


def simplify_scene(scene: Scene, ratio: float) -> Scene:
    """Return a copy with roughly `ratio` of the triangles, for game LODs. Parts keep their names, UV mode, and materials."""
    from ..geometry.csg import _to_manifold

    span = float(np.linalg.norm(np.subtract(*scene.bounds()[::-1])))
    done: dict[int, Any] = {}

    def reduce(mesh: Any, scale: float, limit: float = 0.02) -> Any:
        if id(mesh) in done:
            return done[id(mesh)]
        out = _thin_leaves(mesh, ratio) if mesh.triangle_count >= 40 else None
        if out is not None:
            done[id(mesh)] = out
            return out
        out = mesh
        if mesh.triangle_count > 60 and mesh.uv_mode != "xatlas":
            try:
                data = _surface_data(mesh)
                solid = _to_manifold(mesh) if data is None else _solid_with_data(mesh, data)
                tol = 2e-5 * span / scale
                while tol < limit * span / scale:  # never move a surface by more than this share of the model
                    slim = solid.simplify(tol)
                    if slim.is_empty():
                        break
                    raw = slim.to_mesh()
                    out = mesh.copy()
                    out.vertices = np.asarray(raw.vert_properties[:, :3], dtype=np.float64)
                    out.faces = np.asarray(raw.tri_verts, dtype=np.int32)
                    out.uvs = out.vertex_colors = None
                    if data is not None:
                        kept = np.asarray(raw.vert_properties[:, 3:], dtype=np.float64)
                        if mesh.uv_mode == "preserve" and mesh.uvs is not None:
                            out.uvs = kept[:, :2]
                        if mesh.vertex_colors is not None:
                            out.vertex_colors = np.clip(kept[:, -mesh.vertex_colors.shape[1] :], 0.0, 1.0)
                    if out.triangle_count <= ratio * mesh.triangle_count:
                        break
                    tol *= 1.7
            except (ValueError, RuntimeError):
                out = mesh
        done[id(mesh)] = out
        return out

    def size(m: np.ndarray) -> float:
        return max(abs(float(np.linalg.det(np.asarray(m)[:3, :3]))) ** (1 / 3), 1e-9)

    lod = copy(scene)
    lod.moving = {k: replace(m, pivot=tuple(scene.pivot_point(m.pivot))) for k, m in scene.moving.items()}  # LODs turn about the same points
    lod.parts = {}
    for name, part in scene.parts.items():
        lod.parts[name] = copy(part)
        lod.parts[name].mesh = reduce(part.mesh, size(part.transform), 0.002 if "terrain" in part.tags else 0.02)  # things stand on terrain
    lod.instances = {}
    for name, grp in scene.instances.items():
        lod.instances[name] = copy(grp)
        scale = size(grp.transforms[0]) if grp.transforms else 1.0
        pieces = [copy(pc) for pc in grp.pieces]
        for pc in pieces:
            pc.mesh = reduce(pc.mesh, scale)
        lod.instances[name].pieces = pieces
    return lod


def export_scene(scene: Scene, path: str | Path, texture_limit: int | None = None, merge: bool = False) -> Path:
    """Write `.glb`, `.gltf`, `.obj`, `.stl`, `.ply`, `.3mf`, `.usdz`, or `.step`, chosen by the file extension.

    `texture_limit` caps texture size in pixels for GLB, glTF, and USDZ.
    `merge` joins GLB and glTF parts by material, for few draw calls in a game. Groups from `scene.movable()` stay separate.
    """
    out = Path(path)
    ext = out.suffix.lower()
    if ext not in WRITERS:
        raise ValueError(f"Unsupported format '{ext}'. Use one of: {', '.join(WRITERS)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if ext in (".glb", ".gltf"):
        WRITERS[ext](scene, out, texture_limit, merge)
    elif texture_limit and ext == ".usdz":
        WRITERS[ext](scene, out, texture_limit)
    else:
        WRITERS[ext](scene, out)
    return out


def scene_to_trimesh_scene(scene: Scene) -> Any:
    """Convert to a `trimesh.Scene` with transforms, shared geometry, and materials."""
    import io
    import tempfile

    import trimesh

    with tempfile.TemporaryDirectory() as tmp:
        data = export_scene(scene, Path(tmp) / "scene.glb").read_bytes()
    return trimesh.load(io.BytesIO(data), file_type="glb", force="scene")
