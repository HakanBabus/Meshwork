"""Vectorized mesh topology in plain NumPy: welding, edge checks, shells, and containment."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np


class LazyModule:
    """Import a heavy library on first use, so starting Meshwork stays fast."""

    def __init__(self, name: str) -> None:
        self.__dict__["_name"] = name

    def __getattr__(self, attr: str) -> Any:
        name = self.__dict__["_name"]
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(f"This feature needs '{name}'. Install it with: uv sync --all-extras (in a clone), or pip install trimesh scipy networkx") from exc
        return getattr(module, attr)


shapely = LazyModule("shapely")


def _order(columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort integer rows. Returns the order and a mask that marks the first row of each distinct group."""
    order = np.lexsort(columns.T[::-1])
    rows = columns[order]
    first = np.ones(len(rows), dtype=bool)
    first[1:] = np.any(rows[1:] != rows[:-1], axis=1)
    return order, first


def weld(vertices: np.ndarray, faces: np.ndarray, digits: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices that share a position. Vertices keep their original order; faces are only renumbered."""
    if not len(vertices) or not len(faces):
        return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)
    keys = np.round(np.asarray(vertices, dtype=np.float64) * 10.0**digits).astype(np.int64)
    order, first = _order(keys)
    lead = order[first]  # lexsort is stable, so this is the earliest copy
    group = np.empty(len(keys), dtype=np.int64)
    group[order] = np.cumsum(first) - 1
    used = np.zeros(len(lead), dtype=bool)
    used[group[faces]] = True
    rank = np.full(len(lead), -1, dtype=np.int64)
    kept = np.nonzero(used)[0]
    kept = kept[np.argsort(lead[kept])]
    rank[kept] = np.arange(len(kept))
    return np.asarray(vertices, dtype=np.float64)[lead[kept]], rank[group[faces]].astype(np.int32)


def edge_groups(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Half-edges sorted by undirected edge: `(directed, face_of, start_of_each_edge, use_count)`."""
    directed = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).astype(np.int64)
    key = directed.min(axis=1) * (int(faces.max()) + 1) + directed.max(axis=1)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    start = np.nonzero(np.concatenate([[True], ks[1:] != ks[:-1]]))[0]
    return directed[order], order // 3, start, np.diff(np.append(start, len(ks)))


def components(count: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Label the connected components of a graph with `count` nodes and edges `a`-`b`."""
    parent = np.arange(count)
    while True:
        low = np.minimum(parent[a], parent[b])
        new = parent.copy()
        np.minimum.at(new, parent[a], low)
        np.minimum.at(new, parent[b], low)
        while True:
            jump = new[new]
            if np.array_equal(jump, new):
                break
            new = jump
        if np.array_equal(new, parent):
            return np.unique(parent, return_inverse=True)[1].reshape(-1)
        parent = new


def face_shells(faces: np.ndarray) -> np.ndarray:
    """Shell label per face. Faces belong together when they share an edge used exactly twice."""
    _, face_of, start, uses = edge_groups(faces)
    pair = start[uses == 2]
    return components(len(faces), face_of[pair], face_of[pair + 1])


def is_closed(faces: np.ndarray) -> bool:
    """True when every edge joins exactly two faces."""
    return len(faces) > 0 and bool(np.all(edge_groups(faces)[3] == 2))


def inside(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Which points lie inside a closed mesh: count the surfaces straight above each point, signed by their direction."""
    out = np.zeros(len(points), dtype=bool)
    if not len(points) or not len(faces):
        return out
    size = np.ptp(vertices, axis=0).max() or 1.0
    p = np.asarray(points, dtype=np.float64) + size * np.array([1.37e-7, 0.0, 2.11e-7])  # never exactly on an edge
    tri = vertices[faces]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = (b[:, 2] - a[:, 2]) * (c[:, 0] - a[:, 0]) - (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2])
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    keep = np.nonzero((area != 0.0) & np.all(lo[:, ::2] <= p[:, ::2].max(axis=0), axis=1) & np.all(hi[:, ::2] >= p[:, ::2].min(axis=0), axis=1))[0]
    if not len(keep):
        return out
    tree = shapely.STRtree(shapely.box(lo[keep, 0], lo[keep, 2], hi[keep, 0], hi[keep, 2]))
    i, k = tree.query(shapely.points(p[:, 0], p[:, 2]))
    k = keep[k]
    q, a, b, c, area = p[i], a[k], b[k], c[k], area[k]

    def side(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return ((u[:, 2] - q[:, 2]) * (v[:, 0] - q[:, 0]) - (u[:, 0] - q[:, 0]) * (v[:, 2] - q[:, 2])) / area

    wa, wb, wc = side(b, c), side(c, a), side(a, b)
    above = (wa >= 0) & (wb >= 0) & (wc >= 0) & (wa * a[:, 1] + wb * b[:, 1] + wc * c[:, 1] > q[:, 1])
    return np.abs(np.bincount(i[above], np.sign(area[above]), len(p))) > 0.5


def nearest(points: np.ndarray, targets: np.ndarray, skip_self: bool = False) -> np.ndarray:
    """Distance from each point to its nearest target."""
    origin = targets.mean(axis=0)
    a, b = points - origin, targets - origin
    bb = np.einsum("ij,ij->i", b, b)
    out = np.empty(len(a))
    step = max(int(4e6 // max(len(b), 1)), 1)
    for i in range(0, len(a), step):
        block = a[i : i + step]
        d2 = np.einsum("ij,ij->i", block, block)[:, None] + bb - 2.0 * block @ b.T
        if skip_self:
            d2[np.arange(len(block)), np.arange(i, i + len(block))] = np.inf
        out[i : i + step] = np.linalg.norm(block - b[np.argmin(d2, axis=1)], axis=1)
    return out


def orient(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Give every shell consistent winding that faces outwards."""
    n = len(faces)
    directed, face_of, start, uses = edge_groups(faces)
    pair = start[uses == 2]
    a, b = face_of[pair], face_of[pair + 1]
    clash = directed[pair, 0] == directed[pair + 1, 0]
    # Each face appears twice, as drawn and flipped. Links join the versions that agree with each other.
    label = components(2 * n, np.concatenate([a, a + n]), np.concatenate([np.where(clash, b + n, b), np.where(clash, b, b + n)]))
    shell = np.unique(np.minimum(label[:n], label[n:]), return_inverse=True)[1].reshape(-1)
    root = np.full(int(shell.max()) + 1, n)
    np.minimum.at(root, shell, np.arange(n))
    flip = label[:n] != label[root[shell]]
    out = np.where(flip[:, None], faces[:, ::-1], faces)
    tri = vertices[out]
    volume = np.bincount(shell, np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])))
    return np.where((volume < 0.0)[shell][:, None], out[:, ::-1], out).astype(np.int32)


def fill_small_holes(faces: np.ndarray) -> np.ndarray:
    """Close holes bounded by three or four edges."""
    directed, _, start, uses = edge_groups(faces)
    after = {int(b): int(a) for a, b in directed[start[uses == 1]]}  # walk against the border, so new faces match
    added = []
    while after:
        loop = [next(iter(after))]
        while (nxt := after.pop(loop[-1], None)) is not None and nxt != loop[0]:
            loop.append(nxt)
        if nxt is not None and len(loop) in (3, 4):
            added += [[loop[0], loop[i], loop[i + 1]] for i in range(1, len(loop) - 1)]
    return np.vstack([faces, np.array(added, dtype=faces.dtype)]) if added else faces


def surface_distance(points: np.ndarray, tri: np.ndarray, block: int = 200_000) -> float:
    """Smallest distance from any point to any triangle of a (T, 3, 3) array."""
    best = np.inf
    if not len(points) or not len(tri):
        return best
    a = tri[:, 0]
    normal = np.cross(tri[:, 1] - a, tri[:, 2] - a)
    size = np.linalg.norm(normal, axis=1)
    flat = size > 1e-18
    unit = normal / np.where(flat, size, 1.0)[:, None]
    step = max(block // len(tri), 1)
    for i in range(0, len(points), step):
        p = points[i : i + step, None]
        height = np.abs(np.einsum("ptj,tj->pt", p - a, unit))
        over = np.broadcast_to(flat, height.shape).copy()
        for k in range(3):
            corner, edge = tri[:, k], tri[:, (k + 1) % 3] - tri[:, k]
            rel = p - corner
            over &= np.einsum("ptj,tj->pt", rel, np.cross(unit, edge)) >= 0.0
            t = np.clip(np.einsum("ptj,tj->pt", rel, edge) / np.maximum(np.einsum("tj,tj->t", edge, edge), 1e-30), 0.0, 1.0)
            best = min(best, float(np.sqrt(np.min(np.sum((rel - t[..., None] * edge) ** 2, axis=2)))))
        if over.any():
            best = min(best, float(height[over].min()))
    return best
