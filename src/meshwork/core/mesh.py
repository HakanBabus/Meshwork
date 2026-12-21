"""Core MeshData container: geometry, semantic sockets, smooth/crease normals, auto-UVs, repair."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import trimesh

from .math3d import (
    Vec3Like,
    as_vec3,
    mat4_rotate_euler,
    mat4_scale,
    mat4_translate,
    normalize,
    normalize_rows,
    orthonormal_basis,
    transform_points,
    transform_vectors,
)


@dataclass(frozen=True)
class Socket:
    """Named attachment / mating frame in local or world coordinates.

    Convention:
    - `origin`: 3D anchor point
    - `normal`: outward-facing attachment axis (e.g. +Y for `top`, -Y for `bottom`)
    - `tangent`: secondary alignment direction orthogonal to `normal`
    """

    name: str
    origin: np.ndarray
    normal: np.ndarray
    tangent: np.ndarray

    def __post_init__(self) -> None:
        o = as_vec3(self.origin)
        t, _, n = orthonormal_basis(self.normal, self.tangent)
        object.__setattr__(self, "origin", o)
        object.__setattr__(self, "normal", n)
        object.__setattr__(self, "tangent", t)

    @property
    def bitangent(self) -> np.ndarray:
        return normalize(np.cross(self.normal, self.tangent))

    def transformed(self, mat4: np.ndarray) -> Socket:
        new_o = transform_points(self.origin[None, :], mat4)[0]
        # Normal matrix for non-uniform scale safety
        lin = mat4[:3, :3]
        try:
            n_mat = np.linalg.inv(lin).T
        except np.linalg.LinAlgError:
            n_mat = lin
        new_n = normalize(n_mat @ self.normal)
        new_t = normalize(lin @ self.tangent)
        return Socket(self.name, new_o, new_n, new_t)


def make_socket(name: str, origin: Vec3Like, normal: Vec3Like, tangent: Vec3Like | None = None) -> Socket:
    t, _, n = orthonormal_basis(normal, tangent)
    return Socket(name=name, origin=as_vec3(origin), normal=n, tangent=t)


@dataclass
class MeshData:
    """Core triangle mesh with optional UVs, vertex colors, sharp-edge crease angle, and named sockets."""

    vertices: np.ndarray  # (V, 3) float64
    faces: np.ndarray  # (F, 3) int32
    uvs: np.ndarray | None = None  # (V, 2) float32
    vertex_colors: np.ndarray | None = None  # (V, 4) float32 in [0, 1]
    crease_angle: float = 38.0  # Degrees: edges sharper than this split normals cleanly
    uv_mode: str = "box"  # "box" | "cylindrical" | "planar_y" | "xatlas" | "preserve"
    uv_scale: float = 1.0
    sockets: dict[str, Socket] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int32).reshape(-1, 3)
        if self.uvs is not None:
            self.uvs = np.asarray(self.uvs, dtype=np.float32).reshape(-1, 2)
        if self.vertex_colors is not None:
            self.vertex_colors = np.asarray(self.vertex_colors, dtype=np.float32).reshape(-1, 4)

    def copy(self) -> MeshData:
        return MeshData(
            vertices=self.vertices.copy(),
            faces=self.faces.copy(),
            uvs=None if self.uvs is None else self.uvs.copy(),
            vertex_colors=None if self.vertex_colors is None else self.vertex_colors.copy(),
            crease_angle=self.crease_angle,
            uv_mode=self.uv_mode,
            uv_scale=self.uv_scale,
            sockets=dict(self.sockets),
        )

    # --- Metrics ---
    @property
    def vertex_count(self) -> int:
        return int(len(self.vertices))

    @property
    def triangle_count(self) -> int:
        return int(len(self.faces))

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.vertices) == 0:
            z = np.zeros(3, dtype=np.float64)
            return z, z.copy()
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    @property
    def size(self) -> np.ndarray:
        bmin, bmax = self.bounds
        return bmax - bmin

    @property
    def center_point(self) -> np.ndarray:
        bmin, bmax = self.bounds
        return (bmin + bmax) * 0.5

    @property
    def signed_volume(self) -> float:
        if len(self.faces) == 0:
            return 0.0
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)

    @property
    def volume(self) -> float:
        return abs(self.signed_volume)

    @property
    def surface_area(self) -> float:
        if len(self.faces) == 0:
            return 0.0
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        return float(0.5 * np.sum(np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)))

    @property
    def is_watertight(self) -> bool:
        if len(self.faces) < 4:
            return False
        tm = self.to_trimesh(process=True)
        return bool(tm.is_watertight)

    # --- Semantic Sockets ---
    def with_socket(
        self,
        name: str,
        origin: Vec3Like,
        normal: Vec3Like,
        tangent: Vec3Like | None = None,
    ) -> MeshData:
        out = self.copy()
        out.sockets[name] = make_socket(name, origin, normal, tangent)
        return out

    def get_socket(self, name: str) -> Socket:
        if name in self.sockets:
            return self.sockets[name]
        bmin, bmax = self.bounds
        c = (bmin + bmax) * 0.5
        builtin = {
            "center": (c, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
            "top": ([c[0], bmax[1], c[2]], (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
            "bottom": ([c[0], bmin[1], c[2]], (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),
            "front": ([c[0], c[1], bmax[2]], (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            "back": ([c[0], c[1], bmin[2]], (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0)),
            "right": ([bmax[0], c[1], c[2]], (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
            "left": ([bmin[0], c[1], c[2]], (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        }
        if name in builtin:
            o, n, t = builtin[name]
            return make_socket(name, o, n, t)
        avail = sorted(set(builtin.keys()) | set(self.sockets.keys()))
        raise KeyError(f"Unknown socket '{name}'. Available: {', '.join(avail)}")

    def list_sockets(self) -> list[str]:
        return sorted({"center", "top", "bottom", "front", "back", "right", "left"} | set(self.sockets.keys()))

    # --- Transforms (fluent, immutable-style) ---
    def transform(self, mat4: np.ndarray) -> MeshData:
        det = float(np.linalg.det(mat4[:3, :3]))
        verts = transform_points(self.vertices, mat4)
        faces = self.faces[:, [0, 2, 1]].copy() if det < 0.0 else self.faces.copy()
        new_sockets = {k: s.transformed(mat4) for k, s in self.sockets.items()}
        return MeshData(
            vertices=verts,
            faces=faces,
            uvs=None if self.uvs is None else self.uvs.copy(),
            vertex_colors=None if self.vertex_colors is None else self.vertex_colors.copy(),
            crease_angle=self.crease_angle,
            uv_mode=self.uv_mode,
            uv_scale=self.uv_scale,
            sockets=new_sockets,
        )

    def translate(self, x: float, y: float, z: float) -> MeshData:
        return self.transform(mat4_translate(x, y, z))

    def rotate(self, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> MeshData:
        return self.transform(mat4_rotate_euler(rx, ry, rz))

    def scale(self, sx: float, sy: float | None = None, sz: float | None = None) -> MeshData:
        return self.transform(mat4_scale(sx, sy, sz))

    def mirror(self, axis: str = "x") -> MeshData:
        s = {"x": (-1.0, 1.0, 1.0), "y": (1.0, -1.0, 1.0), "z": (1.0, 1.0, -1.0)}
        if axis.lower() not in s:
            raise ValueError(f"axis must be x, y, or z, got '{axis}'")
        return self.scale(*s[axis.lower()])

    def center(self, axes: str = "xyz") -> MeshData:
        c = self.center_point
        dx = -c[0] if "x" in axes else 0.0
        dy = -c[1] if "y" in axes else 0.0
        dz = -c[2] if "z" in axes else 0.0
        return self.translate(dx, dy, dz)

    def ground(self, y: float = 0.0) -> MeshData:
        bmin, _ = self.bounds
        return self.translate(0.0, y - float(bmin[1]), 0.0)

    def with_crease(self, angle_deg: float) -> MeshData:
        out = self.copy()
        out.crease_angle = float(angle_deg)
        return out

    def with_uv(self, mode: str = "box", scale: float = 1.0) -> MeshData:
        out = self.copy()
        out.uv_mode = mode
        out.uv_scale = float(scale)
        return out

    # --- Winding & Repair ---
    def fix_winding(self) -> MeshData:
        """Ensure consistent outward triangle winding and drop float32 zero-area/degenerate triangles."""
        out = self.copy()
        if len(out.faces) == 0:
            return out
        # Drop triangles with duplicate vertex indices or zero area in float32 precision
        f = out.faces
        non_dup = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
        v32 = out.vertices.astype(np.float32).astype(np.float64)
        v0 = v32[f[:, 0]]
        v1 = v32[f[:, 1]]
        v2 = v32[f[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        valid = non_dup & (areas > 1e-11)
        if not np.all(valid):
            out.faces = f[valid]
        if len(out.faces) >= 4 and out.signed_volume < -1e-12:
            tm = trimesh.Trimesh(vertices=out.vertices, faces=out.faces, process=True)
            if tm.is_watertight and tm.volume < 0.0:
                out.faces = out.faces[:, [0, 2, 1]]
        return out

    def topology_stats(self) -> dict[str, int | bool]:
        """Exact Meshy / STL-repair-grade topology health metrics evaluated in float32 export precision."""
        if len(self.faces) == 0:
            return {
                "faces": 0,
                "open_edges": 0,
                "non_manifold_edges": 0,
                "inverted_edges": 0,
                "zero_area_tris": 0,
                "shells": 0,
                "watertight": False,
            }
        v32 = self.vertices.astype(np.float32).astype(np.float64)
        f = self.faces
        v0, v1, v2 = v32[f[:, 0]], v32[f[:, 1]], v32[f[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        zero_area = int(np.sum(areas < 1e-10))

        # Weld spatially coincident float32 vertices (exact STL/GLB validator behavior)
        tm = trimesh.Trimesh(vertices=v32, faces=f, process=True)
        if len(tm.faces) == 0:
            return {
                "faces": 0,
                "open_edges": 0,
                "non_manifold_edges": 0,
                "inverted_edges": 0,
                "zero_area_tris": zero_area,
                "shells": 0,
                "watertight": False,
            }
        dir_edges = tm.edges  # (3F, 2) directed half-edges
        undir = np.sort(dir_edges, axis=1)
        _, inv, counts = np.unique(undir, axis=0, return_inverse=True, return_counts=True)
        open_edges = int(np.sum(counts == 1))
        non_manifold_edges = int(np.sum(counts > 2))

        # Count inverted shared edges: pairs of faces traversing an interior edge in the SAME direction
        inverted_edges = 0
        two_mask = counts == 2
        if np.any(two_mask):
            # Sort half-edges by undirected edge id
            order = np.argsort(inv, kind="mergesort")
            inv_s = inv[order]
            de_s = dir_edges[order]
            starts = np.nonzero(np.concatenate([[True], inv_s[1:] != inv_s[:-1]]))[0]
            pair_starts = starts[two_mask]
            same_dir = (de_s[pair_starts, 0] == de_s[pair_starts + 1, 0]) & (de_s[pair_starts, 1] == de_s[pair_starts + 1, 1])
            inverted_edges = int(np.sum(same_dir))

        shells = int(len(trimesh.graph.connected_components(tm.face_adjacency, nodes=np.arange(len(tm.faces))))) if len(tm.faces) > 0 else 0
        watertight = (open_edges == 0) and (non_manifold_edges == 0) and (inverted_edges == 0) and (zero_area == 0)
        return {
            "faces": int(len(tm.faces)),
            "open_edges": open_edges,
            "non_manifold_edges": non_manifold_edges,
            "inverted_edges": inverted_edges,
            "zero_area_tris": zero_area,
            "shells": shells,
            "watertight": bool(watertight),
        }

    def repair(self, force_manifold: bool = False, weld_tol: float = 1e-5) -> MeshData:
        """Clean degenerate/zero-area triangles, collapse micro-sliver edges, fill holes, and fix winding."""
        if len(self.faces) == 0:
            return self.copy()
        v = np.asarray(self.vertices, dtype=np.float32).astype(np.float64)
        f = np.asarray(self.faces, dtype=np.int32)
        # First exact float32 position weld (no grid-boundary straddling)
        tm0 = trimesh.Trimesh(vertices=v, faces=f, process=True)
        v = np.asarray(tm0.vertices, dtype=np.float64)
        f = np.asarray(tm0.faces, dtype=np.int32)

        # Collapse connected micro-edges (< weld_tol) via union-find:
        # Collapses legacy micro-ring bevel caps cleanly to 1 apex vertex with ZERO open holes and
        # NEVER merges separate nearby surfaces or thin fins!
        if weld_tol > 0.0 and len(f) > 0:
            edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
            lens = np.linalg.norm(v[edges[:, 1]] - v[edges[:, 0]], axis=1)
            short = edges[lens < float(weld_tol)]
            if len(short) > 0:
                parent = np.arange(len(v), dtype=np.int32)

                def _find(x: int) -> int:
                    while parent[x] != x:
                        parent[x] = parent[parent[x]]
                        x = int(parent[x])
                    return x

                for a, b in short:
                    ra, rb = _find(int(a)), _find(int(b))
                    if ra != rb:
                        parent[rb] = ra
                roots = np.array([_find(i) for i in range(len(v))], dtype=np.int32)
                f = roots[f]
                valid = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
                f = f[valid]

        v32 = v.astype(np.float32).astype(np.float64)
        tm = trimesh.Trimesh(vertices=v32, faces=f, process=True)
        if len(tm.faces) >= 4:
            try:
                trimesh.repair.fill_holes(tm)
            except Exception:
                pass
            try:
                trimesh.repair.fix_winding(tm)
                trimesh.repair.fix_inversion(tm)
            except Exception:
                pass
            if tm.is_watertight and tm.volume < 0.0:
                tm.invert()

        out = MeshData(
            vertices=np.asarray(tm.vertices, dtype=np.float64),
            faces=np.asarray(tm.faces, dtype=np.int32),
            crease_angle=self.crease_angle,
            uv_mode="box" if self.uv_mode == "preserve" else self.uv_mode,
            uv_scale=self.uv_scale,
            sockets=dict(self.sockets),
        )
        if force_manifold:
            try:
                from ..geometry.csg import _from_manifold, _to_manifold

                man = _to_manifold(out)
                if not man.is_empty():
                    cand = _from_manifold(man, template=out)
                    if cand.topology_stats()["zero_area_tris"] > 0:
                        for eps in (1e-5, 2e-5, 5e-5, 1e-4):
                            m_s = man.simplify(eps)
                            if m_s.is_empty():
                                break
                            c2 = _from_manifold(m_s, template=out)
                            cand = c2
                            if c2.topology_stats()["watertight"]:
                                break
                    out = cand
            except Exception:
                pass

        # Drop any residual degenerate zero-area triangles ONLY if doing so does not open closed edges
        if len(out.faces) > 0:
            ov32 = out.vertices.astype(np.float32).astype(np.float64)
            v0, v1, v2 = ov32[out.faces[:, 0]], ov32[out.faces[:, 1]], ov32[out.faces[:, 2]]
            areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
            keep = areas > 1e-12
            if not np.all(keep):
                cand = MeshData(
                    vertices=out.vertices,
                    faces=out.faces[keep],
                    crease_angle=out.crease_angle,
                    uv_mode=out.uv_mode,
                    uv_scale=out.uv_scale,
                    sockets=dict(out.sockets),
                )
                if cand.topology_stats()["open_edges"] <= out.topology_stats()["open_edges"]:
                    out = cand
        return out

    # --- Combine & Booleans convenience ---
    @classmethod
    def combine(cls, meshes: Iterable[MeshData]) -> MeshData:
        items = [m for m in meshes if m is not None and m.triangle_count > 0]
        if not items:
            return cls(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))
        if len(items) == 1:
            return items[0].copy()
        verts_list = []
        faces_list = []
        uvs_list = []
        vcol_list = []
        has_uvs = all(m.uvs is not None for m in items)
        has_vcols = all(m.vertex_colors is not None for m in items)
        offset = 0
        merged_sockets: dict[str, Socket] = {}
        for m in items:
            verts_list.append(m.vertices)
            faces_list.append(m.faces + offset)
            if has_uvs:
                uvs_list.append(m.uvs)
            if has_vcols:
                vcol_list.append(m.vertex_colors)
            merged_sockets.update(m.sockets)
            offset += len(m.vertices)
        return cls(
            vertices=np.vstack(verts_list),
            faces=np.vstack(faces_list),
            uvs=np.vstack(uvs_list) if has_uvs else None,
            vertex_colors=np.vstack(vcol_list) if has_vcols else None,
            crease_angle=items[0].crease_angle,
            uv_mode=items[0].uv_mode,
            uv_scale=items[0].uv_scale,
            sockets=merged_sockets,
        )

    def merge(self, other: MeshData) -> MeshData:
        return MeshData.combine([self, other])

    # --- Conversion ---
    def to_trimesh(self, process: bool = False) -> trimesh.Trimesh:
        return trimesh.Trimesh(vertices=self.vertices, faces=self.faces, process=process)

    @classmethod
    def from_trimesh(cls, tm: trimesh.Trimesh, crease_angle: float = 38.0) -> MeshData:
        uvs = None
        if hasattr(tm.visual, "uv") and tm.visual.uv is not None and len(tm.visual.uv) == len(tm.vertices):
            uvs = np.asarray(tm.visual.uv, dtype=np.float32)
        return cls(
            vertices=np.asarray(tm.vertices, dtype=np.float64),
            faces=np.asarray(tm.faces, dtype=np.int32),
            uvs=uvs,
            crease_angle=crease_angle,
        )

    # --- Render/Export Preparation: Crease-Split Normals & Auto-UVs ---
    def prepare_for_render(
        self,
        crease_angle: float | None = None,
        uv_mode: str | None = None,
        uv_scale: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Return (verts_f32, faces_i32, normals_f32, uvs_f32, vcolors_f32_or_None) with crisp crease normals and clean UVs.

        Vectorized corner-normal computation:
        - Smoothly blends adjacent face normals whose dihedral angle <= crease_angle.
        - Splits hard creases (> crease_angle) cleanly for sharp metallic/beveled specular highlights.
        - Computes seamless UVs according to `uv_mode` if not already preserved.
        """
        if len(self.faces) == 0:
            z3 = np.zeros((0, 3), dtype=np.float32)
            z2 = np.zeros((0, 2), dtype=np.float32)
            zi = np.zeros((0, 3), dtype=np.int32)
            return z3, zi, z3, z2, None

        angle = self.crease_angle if crease_angle is None else float(crease_angle)
        mode = self.uv_mode if uv_mode is None else uv_mode
        scale = self.uv_scale if uv_scale is None else float(uv_scale)

        verts = self.vertices
        faces = self.faces
        # Only drop exact duplicate-index triangles in prepare_for_render so we never tear open a closed mesh.
        valid_f = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
        if not np.all(valid_f):
            faces = faces[valid_f]
            if len(faces) == 0:
                z3 = np.zeros((0, 3), dtype=np.float32)
                z2 = np.zeros((0, 2), dtype=np.float32)
                zi = np.zeros((0, 3), dtype=np.int32)
                return z3, zi, z3, z2, None
        F = len(faces)

        # Face normals & areas
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        area2 = np.linalg.norm(cross, axis=1, keepdims=True)
        face_normals = cross / np.where(area2 < 1e-15, 1.0, area2)

        # Unroll per-corner arrays (3*F)
        corner_v_idx = faces.reshape(-1)  # (3F,)
        corner_pos = verts[corner_v_idx]  # (3F, 3)
        corner_face_idx = np.repeat(np.arange(F, dtype=np.int32), 3)
        corner_fn = face_normals[corner_face_idx]  # (3F, 3)

        if angle <= 0.5:
            # Pure flat shading
            corner_normals = corner_fn
        elif angle >= 179.5:
            # Pure smooth area-weighted shading
            V = len(verts)
            v_norm = np.zeros((V, 3), dtype=np.float64)
            weighted = cross  # magnitude = 2 * area
            for k in range(3):
                np.add.at(v_norm, faces[:, k], weighted)
            v_norm = normalize_rows(v_norm)
            corner_normals = v_norm[corner_v_idx]
        else:
            # True vectorized crease-angle corner normals
            cos_thresh = float(np.cos(np.radians(angle)))
            V = len(verts)
            # First compute smooth vertex normals; where all incident faces agree with vertex normal, fast-path!
            v_norm = np.zeros((V, 3), dtype=np.float64)
            for k in range(3):
                np.add.at(v_norm, faces[:, k], cross)
            v_norm = normalize_rows(v_norm)

            dots = np.einsum("ij,ij->i", corner_fn, v_norm[corner_v_idx])
            # Identify vertices that have at least one sharp incident corner
            sharp_corner = dots < cos_thresh
            if not np.any(sharp_corner):
                corner_normals = v_norm[corner_v_idx]
            else:
                corner_normals = v_norm[corner_v_idx].copy()
                sharp_verts = np.unique(corner_v_idx[sharp_corner])
                # Build adjacency only for sharp vertices (typically small fraction of mesh)
                # Group corners by vertex id using argsort for fast slicing
                is_sharp_c = np.isin(corner_v_idx, sharp_verts)
                sc_indices = np.nonzero(is_sharp_c)[0]
                sc_vids = corner_v_idx[sc_indices]
                order = np.argsort(sc_vids, kind="mergesort")
                sc_indices = sc_indices[order]
                sc_vids = sc_vids[order]
                splits = np.nonzero(np.diff(sc_vids))[0] + 1
                groups = np.split(sc_indices, splits)
                for grp in groups:
                    g_fn = corner_fn[grp]  # (k, 3)
                    g_w = cross[corner_face_idx[grp]]  # area-weighted
                    # Pairwise dot products (k, k)
                    sim = g_fn @ g_fn.T >= cos_thresh
                    blended = sim.astype(np.float64) @ g_w
                    corner_normals[grp] = normalize_rows(blended)

        # Compute UVs on unrolled corners (no seam artifacts!)
        if mode == "preserve" and self.uvs is not None and len(self.uvs) == len(verts):
            corner_uvs = self.uvs[corner_v_idx].astype(np.float32)
        elif mode == "xatlas":
            import xatlas

            vmapping, indices, uvs_xa = xatlas.parametrize(
                verts.astype(np.float32), faces.astype(np.uint32)
            )
            # Re-map xatlas output cleanly
            xa_verts = verts[vmapping].astype(np.float32)
            xa_faces = indices.astype(np.int32)
            xa_normals = np.zeros_like(xa_verts, dtype=np.float64)
            v0x = xa_verts[xa_faces[:, 0]]
            v1x = xa_verts[xa_faces[:, 1]]
            v2x = xa_verts[xa_faces[:, 2]]
            cx = np.cross(v1x - v0x, v2x - v0x)
            for k in range(3):
                np.add.at(xa_normals, xa_faces[:, k], cx)
            xa_normals = normalize_rows(xa_normals).astype(np.float32)
            xa_vcol = None if self.vertex_colors is None else self.vertex_colors[vmapping].astype(np.float32)
            return xa_verts, xa_faces, xa_normals, (uvs_xa * scale).astype(np.float32), xa_vcol
        elif mode == "planar_y":
            bmin, bmax = self.bounds
            span = np.maximum(bmax - bmin, 1e-6)
            u = (corner_pos[:, 0] - bmin[0]) / span[0]
            # Standard OpenGL/glTF bottom-left convention: -Z (North/Top) -> v=1, +Z (South/Bottom) -> v=0
            v = 1.0 - (corner_pos[:, 2] - bmin[2]) / span[2]
            corner_uvs = (np.column_stack([u, v]) * scale).astype(np.float32)
        elif mode == "cylindrical":
            c = self.center_point
            rel = corner_pos - c
            ang = np.arctan2(rel[:, 2], rel[:, 0]) / (2.0 * np.pi) + 0.5
            h = rel[:, 1]
            corner_uvs = (np.column_stack([ang, h]) * scale).astype(np.float32)
        else:
            # Signed world-scale Triplanar / Box UV projection (v=0 bottom, v=1 top; u runs left->right on EVERY face!)
            # Guarantees text/logos on back (-Z), right (+X), left (-X), front (+Z), and top (+Y) NEVER mirror or flip!
            abs_n = np.abs(corner_fn)
            dom_x = (abs_n[:, 0] >= abs_n[:, 1]) & (abs_n[:, 0] >= abs_n[:, 2])
            dom_y = (~dom_x) & (abs_n[:, 1] >= abs_n[:, 2])
            u_x = np.where(corner_fn[:, 0] >= 0.0, -corner_pos[:, 2], corner_pos[:, 2])
            u_y = corner_pos[:, 0]
            u_z = np.where(corner_fn[:, 2] >= 0.0, corner_pos[:, 0], -corner_pos[:, 0])
            v_y = np.where(corner_fn[:, 1] >= 0.0, -corner_pos[:, 2], corner_pos[:, 2])
            u = np.where(dom_x, u_x, np.where(dom_y, u_y, u_z))
            v = np.where(dom_x, corner_pos[:, 1], np.where(dom_y, v_y, corner_pos[:, 1]))
            corner_uvs = (np.column_stack([u, v]) * scale).astype(np.float32)

        corner_vcols = None
        if self.vertex_colors is not None and len(self.vertex_colors) == len(verts):
            corner_vcols = self.vertex_colors[corner_v_idx].astype(np.float32)

        # Weld identical (pos, normal, uv[, vcolor]) corners so exported GLBs are clean shared-vertex indexed meshes!
        p_f32 = corner_pos.astype(np.float32)
        n_f32 = corner_normals.astype(np.float32)
        u_f32 = corner_uvs.astype(np.float32)

        # Use exact source vertex ID (corner_v_idx) so distinct micro-scale vertices are NEVER accidentally
        # collapsed by coarse coordinate rounding, while identical smooth/UV corners weld cleanly!
        qv = corner_v_idx.astype(np.int64)[:, None]
        qn = np.round(n_f32 * 1e3).astype(np.int64)
        qu = np.round(u_f32 * 1e4).astype(np.int64)
        if corner_vcols is not None:
            qc = np.round(corner_vcols * 255.0).astype(np.int64)
            keys = np.hstack([qv, qn, qu, qc])
        else:
            keys = np.hstack([qv, qn, qu])

        # Structured byte view for super-fast 1D np.unique
        keys_c = np.ascontiguousarray(keys)
        row_dtype = np.dtype((np.void, keys_c.dtype.itemsize * keys_c.shape[1]))
        _, first_idx, inv_idx = np.unique(keys_c.view(row_dtype).ravel(), return_index=True, return_inverse=True)

        w_verts = p_f32[first_idx]
        w_normals = n_f32[first_idx]
        w_uvs = u_f32[first_idx]
        w_vcols = None if corner_vcols is None else corner_vcols[first_idx]
        out_faces = inv_idx.astype(np.int32).reshape(F, 3)
        return w_verts, out_faces, w_normals, w_uvs, w_vcols
