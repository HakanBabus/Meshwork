"""Exact contact between solids: who touches whom, measured on real surfaces instead of bounding boxes."""

from __future__ import annotations

from functools import cached_property

import manifold3d as m3d
import numpy as np

from ..core.topology import LazyModule, inside, is_closed, surface_distance, weld

shapely = LazyModule("shapely")


class Solid:
    """Triangles in world space, with an exact solid when the mesh is closed."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, manifold: m3d.Manifold | None = None) -> None:
        self.vertices, self.faces = weld(vertices, faces)
        self.closed = is_closed(self.faces)
        if manifold is not None:
            self.manifold = manifold

    @cached_property
    def manifold(self) -> m3d.Manifold | None:
        faces = self.faces
        if not self.closed:
            return None
        tri = self.vertices[faces]
        if np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) < 0.0:
            faces = faces[:, ::-1]
        try:
            made = m3d.Manifold(m3d.Mesh(vert_properties=np.ascontiguousarray(self.vertices, dtype=np.float32), tri_verts=np.ascontiguousarray(faces, dtype=np.uint32)))
        except (ValueError, getattr(m3d, "ManifoldError", ValueError)):
            return None
        return None if made.is_empty() else made

    def piece(self, faces: np.ndarray) -> Solid:
        """Some faces of this solid as a solid of their own. The vertices are welded already."""
        used, index = np.unique(faces, return_inverse=True)
        out = object.__new__(Solid)
        out.vertices, out.faces = self.vertices[used], index.reshape(-1, 3).astype(np.int32)
        out.closed = self.closed or is_closed(out.faces)
        return out

    def placed(self, matrix: np.ndarray) -> Solid:
        out = object.__new__(Solid)
        out.vertices, out.faces, out.closed = self.vertices @ matrix[:3, :3].T + matrix[:3, 3], self.faces, self.closed
        if self.manifold is not None:
            out.manifold = self.manifold.transform(np.asarray(matrix[:3], dtype=np.float64))
        else:
            out.manifold = None
        return out


def _crosses(a: np.ndarray, b: np.ndarray, block: int = 400_000) -> bool:
    """True when an edge of triangle soup `a` passes through a triangle of `b`."""
    start = a.reshape(-1, 3)
    way = a[:, [1, 2, 0]].reshape(-1, 3) - start
    e1, e2 = b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]
    step = max(block // max(len(b), 1), 1)
    for i in range(0, len(start), step):
        d, s = way[i : i + step, None], start[i : i + step, None] - b[:, 0]
        h = np.cross(d, e2)
        det = np.einsum("tj,ptj->pt", e1, h)
        f = 1.0 / np.where(np.abs(det) > 1e-18, det, np.inf)
        u = f * np.einsum("ptj,ptj->pt", s, h)
        q = np.cross(s, e1)
        v = f * np.einsum("ptj,ptj->pt", np.broadcast_to(d, q.shape), q)
        t = f * np.einsum("tj,ptj->pt", e2, q)
        if np.any((np.abs(det) > 1e-18) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)):
            return True
    return False


def gap(a: Solid, b: Solid, reach: float) -> float:
    """Smallest distance between two solids, 0 when they meet or overlap, `inf` when it is more than `reach`."""
    if a.manifold is not None and b.manifold is not None:
        found = float(a.manifold.min_gap(b.manifold, reach))
        return found if found < reach else float("inf")
    near = []
    for one, two in ((a, b), (b, a)):
        lo, hi = two.vertices.min(axis=0) - reach, two.vertices.max(axis=0) + reach
        tri = one.vertices[one.faces]
        near.append(tri[np.all((tri.min(axis=1) <= hi) & (tri.max(axis=1) >= lo), axis=1)])
    if not len(near[0]) or not len(near[1]):
        return float("inf")
    if _crosses(near[0], near[1]) or _crosses(near[1], near[0]):
        return 0.0
    for one, two in ((a, b), (b, a)):
        if two.closed and inside(one.vertices[:1], two.vertices, two.faces)[0]:
            return 0.0
    best = min(surface_distance(np.unique(s.reshape(-1, 3), axis=0), t) for s, t in (near, near[::-1]))
    return best if best < reach else float("inf")


def box_pairs(lo: np.ndarray, hi: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs `i < j` of boxes closer than `reach` on every axis."""
    flat = shapely.box(lo[:, 0] - reach, lo[:, 2] - reach, hi[:, 0] + reach, hi[:, 2] + reach)
    i, j = shapely.STRtree(shapely.box(lo[:, 0], lo[:, 2], hi[:, 0], hi[:, 2])).query(flat)
    keep = (i < j) & (lo[i, 1] - reach <= hi[j, 1]) & (lo[j, 1] - reach <= hi[i, 1])
    return i[keep], j[keep]


class Groups:
    """Union-find over numbered things."""

    def __init__(self, count: int) -> None:
        self.parent = list(range(count))

    def root(self, i: int) -> int:
        parent = self.parent
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(self, i: int, j: int) -> None:
        a, b = self.root(i), self.root(j)
        if a != b:
            self.parent[max(a, b)] = min(a, b)
