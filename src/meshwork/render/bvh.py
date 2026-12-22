"""Vectorized binned-SAH BVH builder (whole tree levels at a time, no per-triangle Python loops)."""

from __future__ import annotations

import numpy as np

_BINS = 12
_MAX_DEPTH = 40


def _area(mn: np.ndarray, mx: np.ndarray) -> np.ndarray:
    d = np.maximum(mx - mn, 0.0)
    return d[..., 0] * d[..., 1] + d[..., 1] * d[..., 2] + d[..., 2] * d[..., 0]


def build_bvh(
    pmin: np.ndarray, pmax: np.ndarray, leaf_size: int = 4
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a BVH over primitive AABBs.

    Returns `(node_min, node_max, first, count, order)`. An inner node has `count == 0` and children at
    `first` and `first + 1`. A leaf covers `order[first:first + count]`.
    """
    n = len(pmin)
    if n == 0:
        raise ValueError("Cannot build a BVH over zero primitives.")
    pmin = np.asarray(pmin, dtype=np.float32)
    pmax = np.asarray(pmax, dtype=np.float32)
    cen = (pmin + pmax) * 0.5

    order = np.arange(n, dtype=np.int64)
    cap = 2 * n + 1
    nmin = np.zeros((cap, 3), dtype=np.float32)
    nmax = np.zeros((cap, 3), dtype=np.float32)
    first = np.zeros(cap, dtype=np.int64)
    count = np.zeros(cap, dtype=np.int64)
    total = 1
    ids, starts, sizes = np.array([0]), np.array([0]), np.array([n])

    for depth in range(_MAX_DEPTH + 1):
        k = len(ids)
        # Concatenated slot ranges of every active node, in node order.
        seg = np.concatenate([[0], np.cumsum(sizes)])
        slots = np.arange(seg[-1]) + np.repeat(starts - seg[:-1], sizes)
        node_of = np.repeat(np.arange(k), sizes)
        prim = order[slots]
        lo, hi, ce = pmin[prim], pmax[prim], cen[prim]
        nmin[ids] = np.minimum.reduceat(lo, seg[:-1], axis=0)
        nmax[ids] = np.maximum.reduceat(hi, seg[:-1], axis=0)
        cmin = np.minimum.reduceat(ce, seg[:-1], axis=0)
        ext = np.maximum.reduceat(ce, seg[:-1], axis=0) - cmin

        best_cost = np.full(k, np.inf)
        best_axis = np.zeros(k, dtype=np.int64)
        best_bin = np.zeros(k, dtype=np.int64)
        bins = np.empty((len(prim), 3), dtype=np.int64)
        for ax in range(3):
            e = ext[:, ax]
            scale = np.where(e > 1e-12, _BINS / np.maximum(e, 1e-12), 0.0)
            b = np.clip(((ce[:, ax] - cmin[node_of, ax]) * scale[node_of]).astype(np.int64), 0, _BINS - 1)
            bins[:, ax] = b
            key = node_of * _BINS + b
            srt = np.argsort(key, kind="stable")
            ks = key[srt]
            cut = np.nonzero(np.concatenate([[True], ks[1:] != ks[:-1]]))[0]
            bmin = np.full((k * _BINS, 3), np.inf, dtype=np.float32)
            bmax = np.full((k * _BINS, 3), -np.inf, dtype=np.float32)
            bmin[ks[cut]] = np.minimum.reduceat(lo[srt], cut, axis=0)
            bmax[ks[cut]] = np.maximum.reduceat(hi[srt], cut, axis=0)
            bmin = bmin.reshape(k, _BINS, 3)
            bmax = bmax.reshape(k, _BINS, 3)
            lcnt = np.cumsum(np.bincount(key, minlength=k * _BINS).reshape(k, _BINS), axis=1)[:, :-1]
            rcnt = sizes[:, None] - lcnt
            with np.errstate(invalid="ignore"):
                la = _area(np.minimum.accumulate(bmin, axis=1), np.maximum.accumulate(bmax, axis=1))[:, :-1]
                ra = _area(
                    np.minimum.accumulate(bmin[:, ::-1], axis=1)[:, ::-1],
                    np.maximum.accumulate(bmax[:, ::-1], axis=1)[:, ::-1],
                )[:, 1:]
                cost = np.where((lcnt > 0) & (rcnt > 0), la * lcnt + ra * rcnt, np.inf)
            j = np.argmin(cost, axis=1)
            c = cost[np.arange(k), j]
            better = c < best_cost
            best_cost[better] = c[better]
            best_axis[better] = ax
            best_bin[better] = j[better]

        leaf_cost = _area(nmin[ids], nmax[ids]) * np.maximum(sizes - 0.8, 0.2)
        split = (sizes > leaf_size) | ((sizes > 1) & (best_cost < leaf_cost))
        if depth == _MAX_DEPTH:
            split[:] = False
        leaves = ~split
        first[ids[leaves]] = starts[leaves]
        count[ids[leaves]] = sizes[leaves]
        if not split.any():
            break

        # Partition primitives. Nodes whose centroids coincide fall back to a median split.
        side = bins[np.arange(len(prim)), best_axis[node_of]] > best_bin[node_of]
        degenerate = ~np.isfinite(best_cost)
        if degenerate.any():
            local = np.arange(len(prim)) - seg[node_of]
            side = np.where(degenerate[node_of], local >= (sizes[node_of] // 2), side)
        keep = split[node_of]
        perm = np.argsort(node_of[keep] * 2 + side[keep], kind="stable")
        order[slots[keep]] = prim[keep][perm]

        s = np.nonzero(split)[0]
        n_right = np.bincount(node_of[keep], weights=side[keep], minlength=k).astype(np.int64)[s]
        n_left = sizes[s] - n_right
        child = total + 2 * np.arange(len(s))
        first[ids[s]] = child
        total += 2 * len(s)
        ids = np.stack([child, child + 1], axis=1).ravel()
        starts = np.stack([starts[s], starts[s] + n_left], axis=1).ravel()
        sizes = np.stack([n_left, n_right], axis=1).ravel()

    return nmin[:total], nmax[:total], first[:total], count[:total], order


def pack_nodes(
    nmin: np.ndarray, nmax: np.ndarray, first: np.ndarray, count: np.ndarray, node_base: int, prim_base: int
) -> np.ndarray:
    """Pack into 32-byte GPU nodes: `min.xyz, uint first | max.xyz, uint count`."""
    out = np.zeros((len(nmin), 8), dtype=np.float32)
    out[:, 0:3] = nmin
    out[:, 4:7] = nmax
    view = out.view(np.uint32)
    view[:, 3] = np.where(count > 0, first + prim_base, first + node_base)
    view[:, 7] = count
    return out
