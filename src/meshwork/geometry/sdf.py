"""Composable Signed Distance Fields (SDF) with smooth organic CSG blends & Surface Nets polygonizer."""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..core.math3d import Vec3Like, as_vec3, mat4_rotate_euler, mat4_translate
from ..core.mesh import MeshData
from ..core.noise import fbm3d

SDFFunc = Callable[[np.ndarray], np.ndarray]


class SDF:
    """Implicit Signed Distance Field f(P) <= 0 inside, > 0 outside — ideal for seamless organic unions!"""

    def __init__(self, fn: SDFFunc) -> None:
        self._fn = fn

    def eval(self, points: np.ndarray) -> np.ndarray:
        return self._fn(points)

    # --- Primitives ---
    @classmethod
    def sphere(cls, radius: float = 0.5, center: Vec3Like = (0.0, 0.0, 0.0)) -> SDF:
        c = as_vec3(center)
        r = float(radius)
        return cls(lambda p: np.linalg.norm(p - c, axis=-1) - r)

    @classmethod
    def ellipsoid(cls, rx: float, ry: float, rz: float, center: Vec3Like = (0.0, 0.0, 0.0)) -> SDF:
        c = as_vec3(center)
        rad = np.array([float(rx), float(ry), float(rz)], dtype=np.float64)

        def _f(p: np.ndarray) -> np.ndarray:
            q = p - c
            k0 = np.linalg.norm(q / rad, axis=-1)
            k1 = np.linalg.norm(q / (rad * rad), axis=-1)
            return np.where(k1 > 1e-12, k0 * (k0 - 1.0) / k1, -min(rad))

        return cls(_f)

    @classmethod
    def box(cls, w: float, h: float, d: float, round_r: float = 0.0, center: Vec3Like = (0.0, 0.0, 0.0)) -> SDF:
        c = as_vec3(center)
        b = np.array([w * 0.5 - round_r, h * 0.5 - round_r, d * 0.5 - round_r], dtype=np.float64)
        rr = float(round_r)

        def _f(p: np.ndarray) -> np.ndarray:
            q = np.abs(p - c) - b
            out = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
            inn = np.minimum(np.maximum(q[..., 0], np.maximum(q[..., 1], q[..., 2])), 0.0)
            return out + inn - rr

        return cls(_f)

    @classmethod
    def capsule(cls, a: Vec3Like, b: Vec3Like, radius: float, radius_b: float | None = None) -> SDF:
        pa, pb = as_vec3(a), as_vec3(b)
        ba = pb - pa
        ba_dot = max(float(np.dot(ba, ba)), 1e-12)
        ra = float(radius)
        rb = ra if radius_b is None else float(radius_b)

        def _f(p: np.ndarray) -> np.ndarray:
            pax = p - pa
            h = np.clip(np.sum(pax * ba, axis=-1) / ba_dot, 0.0, 1.0)
            dist = np.linalg.norm(pax - h[..., None] * ba, axis=-1)
            r = ra + (rb - ra) * h
            return dist - r

        return cls(_f)

    @classmethod
    def torus(cls, major_r: float, minor_r: float, center: Vec3Like = (0.0, 0.0, 0.0)) -> SDF:
        c = as_vec3(center)
        R, r = float(major_r), float(minor_r)

        def _f(p: np.ndarray) -> np.ndarray:
            q = p - c
            qx = np.hypot(q[..., 0], q[..., 2]) - R
            return np.hypot(qx, q[..., 1]) - r

        return cls(_f)

    # --- Operations ---
    def union(self, other: SDF) -> SDF:
        return SDF(lambda p: np.minimum(self._fn(p), other._fn(p)))

    def subtract(self, other: SDF) -> SDF:
        return SDF(lambda p: np.maximum(self._fn(p), -other._fn(p)))

    def intersect(self, other: SDF) -> SDF:
        return SDF(lambda p: np.maximum(self._fn(p), other._fn(p)))

    def smooth_union(self, other: SDF, k: float = 0.05) -> SDF:
        """Polynomial smooth-min union (IQ smin) — creates seamless organic fillets between intersecting shapes!"""
        kk = max(float(k), 1e-6)

        def _f(p: np.ndarray) -> np.ndarray:
            a = self._fn(p)
            b = other._fn(p)
            h = np.clip(0.5 + 0.5 * (b - a) / kk, 0.0, 1.0)
            return b * (1.0 - h) + a * h - kk * h * (1.0 - h)

        return SDF(_f)

    def smooth_subtract(self, other: SDF, k: float = 0.05) -> SDF:
        kk = max(float(k), 1e-6)

        def _f(p: np.ndarray) -> np.ndarray:
            a = self._fn(p)
            b = other._fn(p)
            h = np.clip(0.5 - 0.5 * (a + b) / kk, 0.0, 1.0)
            return a * (1.0 - h) + (-b) * h + kk * h * (1.0 - h)

        return SDF(_f)

    def translate(self, x: float, y: float, z: float) -> SDF:
        off = np.array([float(x), float(y), float(z)], dtype=np.float64)
        return SDF(lambda p: self._fn(p - off))

    def rotate(self, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> SDF:
        inv_r = mat4_rotate_euler(rx, ry, rz)[:3, :3].T
        return SDF(lambda p: self._fn(p @ inv_r.T))

    def displace_fbm(self, strength: float = 0.02, scale: float = 6.0, octaves: int = 3, seed: int = 0) -> SDF:
        def _f(p: np.ndarray) -> np.ndarray:
            q = p * float(scale)
            return self._fn(p) + float(strength) * fbm3d(q[..., 0], q[..., 1], q[..., 2], octaves=octaves, seed=seed)

        return SDF(_f)

    # --- Fast Vectorized Surface Nets Mesher ---
    def to_mesh(
        self,
        bounds_min: Vec3Like,
        bounds_max: Vec3Like,
        resolution: int = 48,
        smooth_iters: int = 2,
    ) -> MeshData:
        """Polygonize SDF using vectorized Dual Surface Nets — fast, clean quads->tris, zero dependencies!"""
        bmin = as_vec3(bounds_min)
        bmax = as_vec3(bounds_max)
        span = bmax - bmin
        max_s = max(float(np.max(span)), 1e-6)
        res = max(int(resolution), 12)
        nx = max(int(round(res * span[0] / max_s)), 8)
        ny = max(int(round(res * span[1] / max_s)), 8)
        nz = max(int(round(res * span[2] / max_s)), 8)

        xs = np.linspace(bmin[0], bmax[0], nx + 1)
        ys = np.linspace(bmin[1], bmax[1], ny + 1)
        zs = np.linspace(bmin[2], bmax[2], nz + 1)
        dx, dy, dz = xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]

        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.stack([gx, gy, gz], axis=-1)
        val = self.eval(pts)  # (nx+1, ny+1, nz+1)

        # Find active cells where 8 corners straddle zero
        c000 = val[:-1, :-1, :-1]
        c100 = val[1:, :-1, :-1]
        c010 = val[:-1, 1:, :-1]
        c110 = val[1:, 1:, :-1]
        c001 = val[:-1, :-1, 1:]
        c101 = val[1:, :-1, 1:]
        c011 = val[:-1, 1:, 1:]
        c111 = val[1:, 1:, 1:]

        cmin = np.minimum.reduce([c000, c100, c010, c110, c001, c101, c011, c111])
        cmax = np.maximum.reduce([c000, c100, c010, c110, c001, c101, c011, c111])
        active = (cmin <= 0.0) & (cmax > 0.0)

        ai, aj, ak = np.nonzero(active)
        if len(ai) == 0:
            raise ValueError("SDF surface is empty within the specified bounds.")

        # Map active cells to vertex IDs
        cell_to_vid = np.full((nx, ny, nz), -1, dtype=np.int32)
        cell_to_vid[ai, aj, ak] = np.arange(len(ai), dtype=np.int32)

        # Estimate dual vertex position inside each active cell by averaging zero-crossing edge interpolations
        corners_off = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [1, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [0, 1, 1],
                [1, 1, 1],
            ],
            dtype=np.int32,
        )
        cube_edges = [
            (0, 1), (2, 3), (4, 5), (6, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        c_vals = np.stack([val[ai + ox, aj + oy, ak + oz] for ox, oy, oz in corners_off], axis=1)  # (N_act, 8)
        v_sum = np.zeros((len(ai), 3), dtype=np.float64)
        v_cnt = np.zeros(len(ai), dtype=np.float64)

        for e0, e1 in cube_edges:
            va = c_vals[:, e0]
            vb = c_vals[:, e1]
            cross = (va <= 0.0) != (vb <= 0.0)
            if not np.any(cross):
                continue
            denom = va[cross] - vb[cross]
            t = np.where(np.abs(denom) > 1e-12, va[cross] / denom, 0.5)
            t = np.clip(t, 0.0, 1.0)
            p_loc = corners_off[e0] * (1.0 - t[:, None]) + corners_off[e1] * t[:, None]
            v_sum[cross] += p_loc
            v_cnt[cross] += 1.0

        v_local = v_sum / np.maximum(v_cnt[:, None], 1.0)
        verts = np.column_stack(
            [
                bmin[0] + (ai + v_local[:, 0]) * dx,
                bmin[1] + (aj + v_local[:, 1]) * dy,
                bmin[2] + (ak + v_local[:, 2]) * dz,
            ]
        )

        # Emit quads for every interior sign-changing grid edge along X, Y, Z
        faces_chunks: list[np.ndarray] = []

        # X-edges: (i -> i+1) at (j, k) for j in 1..ny-1, k in 1..nz-1
        ex_v0 = val[:-1, 1:-1, 1:-1]
        ex_v1 = val[1:, 1:-1, 1:-1]
        ex_cross = (ex_v0 <= 0.0) != (ex_v1 <= 0.0)
        xi, xj, xk = np.nonzero(ex_cross)
        if len(xi) > 0:
            xj1 = xj + 1
            xk1 = xk + 1
            q0 = cell_to_vid[xi, xj1 - 1, xk1 - 1]
            q1 = cell_to_vid[xi, xj1, xk1 - 1]
            q2 = cell_to_vid[xi, xj1, xk1]
            q3 = cell_to_vid[xi, xj1 - 1, xk1]
            valid = (q0 >= 0) & (q1 >= 0) & (q2 >= 0) & (q3 >= 0)
            flip = ex_v0[xi, xj, xk] > 0.0
            for mask, order in ((valid & ~flip, (q0, q1, q2, q3)), (valid & flip, (q0, q3, q2, q1))):
                if np.any(mask):
                    a, b, c, d = [arr[mask] for arr in order]
                    faces_chunks.append(np.column_stack([a, b, c]))
                    faces_chunks.append(np.column_stack([a, c, d]))

        # Y-edges: (j -> j+1) at (i, k) for i in 1..nx-1, k in 1..nz-1
        ey_v0 = val[1:-1, :-1, 1:-1]
        ey_v1 = val[1:-1, 1:, 1:-1]
        ey_cross = (ey_v0 <= 0.0) != (ey_v1 <= 0.0)
        yi, yj, yk = np.nonzero(ey_cross)
        if len(yi) > 0:
            yi1 = yi + 1
            yk1 = yk + 1
            q0 = cell_to_vid[yi1 - 1, yj, yk1 - 1]
            q1 = cell_to_vid[yi1 - 1, yj, yk1]
            q2 = cell_to_vid[yi1, yj, yk1]
            q3 = cell_to_vid[yi1, yj, yk1 - 1]
            valid = (q0 >= 0) & (q1 >= 0) & (q2 >= 0) & (q3 >= 0)
            flip = ey_v0[yi, yj, yk] > 0.0
            for mask, order in ((valid & ~flip, (q0, q1, q2, q3)), (valid & flip, (q0, q3, q2, q1))):
                if np.any(mask):
                    a, b, c, d = [arr[mask] for arr in order]
                    faces_chunks.append(np.column_stack([a, b, c]))
                    faces_chunks.append(np.column_stack([a, c, d]))

        # Z-edges: (k -> k+1) at (i, j) for i in 1..nx-1, j in 1..ny-1
        ez_v0 = val[1:-1, 1:-1, :-1]
        ez_v1 = val[1:-1, 1:-1, 1:]
        ez_cross = (ez_v0 <= 0.0) != (ez_v1 <= 0.0)
        zi, zj, zk = np.nonzero(ez_cross)
        if len(zi) > 0:
            zi1 = zi + 1
            zj1 = zj + 1
            q0 = cell_to_vid[zi1 - 1, zj1 - 1, zk]
            q1 = cell_to_vid[zi1, zj1 - 1, zk]
            q2 = cell_to_vid[zi1, zj1, zk]
            q3 = cell_to_vid[zi1 - 1, zj1, zk]
            valid = (q0 >= 0) & (q1 >= 0) & (q2 >= 0) & (q3 >= 0)
            flip = ez_v0[zi, zj, zk] > 0.0
            for mask, order in ((valid & ~flip, (q0, q1, q2, q3)), (valid & flip, (q0, q3, q2, q1))):
                if np.any(mask):
                    a, b, c, d = [arr[mask] for arr in order]
                    faces_chunks.append(np.column_stack([a, b, c]))
                    faces_chunks.append(np.column_stack([a, c, d]))

        faces = np.vstack(faces_chunks).astype(np.int32)
        mesh = MeshData(verts, faces, crease_angle=75.0, uv_mode="box").fix_winding()
        if smooth_iters > 0:
            from .modifiers import smooth_taubin

            mesh = smooth_taubin(mesh, iterations=smooth_iters)
        return mesh
