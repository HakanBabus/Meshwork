"""Parametric 3D curves with arc-length sampling and Rotation-Minimizing Parallel Transport Frames."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .math3d import (
    Vec3Like,
    as_vec3,
    mat4_rotate_euler,
    mat4_scale,
    mat4_translate,
    normalize,
    parallel_transport_frames,
    transform_points,
)


@dataclass(frozen=True)
class CurveFrame:
    """Orthonormal 3D frame along a curve: origin, tangent (forward), normal (local X), binormal (local Y)."""

    origin: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    binormal: np.ndarray


class Curve3D:
    """Parametric 3D curve supporting sweeps, lofts, curve arrays, rivers, roads, and socket queries."""

    def __init__(
        self,
        points: Sequence[Vec3Like] | np.ndarray,
        closed: bool = False,
        initial_normal: Vec3Like | None = None,
    ) -> None:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(pts) < 2:
            raise ValueError("Curve3D requires at least 2 points")
        if closed and np.linalg.norm(pts[0] - pts[-1]) < 1e-9 and len(pts) > 2:
            pts = pts[:-1]
        self._points = pts
        self.closed = bool(closed)
        self._initial_normal = None if initial_normal is None else as_vec3(initial_normal)

        # Compute cumulative arc lengths
        loop_pts = np.vstack([pts, pts[0:1]]) if self.closed else pts
        diffs = np.diff(loop_pts, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        self._cumlen = np.concatenate([[0.0], np.cumsum(seg_lens)])
        self.length = float(self._cumlen[-1])
        self._tangents, self._normals, self._binormals = parallel_transport_frames(
            self._points, closed=self.closed, initial_normal=self._initial_normal
        )

    @property
    def points(self) -> np.ndarray:
        return self._points

    # --- Constructors ---
    @classmethod
    def line(cls, p0: Vec3Like, p1: Vec3Like, samples: int = 8, initial_normal: Vec3Like | None = None) -> Curve3D:
        a, b = as_vec3(p0), as_vec3(p1)
        t = np.linspace(0.0, 1.0, max(samples, 2))[:, None]
        return cls((1.0 - t) * a + t * b, closed=False, initial_normal=initial_normal)

    @classmethod
    def polyline(cls, points: Sequence[Vec3Like], closed: bool = False, samples_per_seg: int = 1) -> Curve3D:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if samples_per_seg <= 1:
            return cls(pts, closed=closed)
        out = []
        n = len(pts)
        seg_count = n if closed else n - 1
        for i in range(seg_count):
            a = pts[i]
            b = pts[(i + 1) % n]
            ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)[:, None]
            out.append((1.0 - ts) * a + ts * b)
        if not closed:
            out.append(pts[-1:])
        return cls(np.vstack(out), closed=closed)

    @classmethod
    def bezier(cls, control_points: Sequence[Vec3Like], samples: int = 48, initial_normal: Vec3Like | None = None) -> Curve3D:
        """Exact Bezier curve of arbitrary degree (quadratic, cubic, quartic, ...)."""
        ctrl = np.asarray(control_points, dtype=np.float64).reshape(-1, 3)
        deg = len(ctrl) - 1
        if deg < 1:
            raise ValueError("Bezier curve requires at least 2 control points")
        ts = np.linspace(0.0, 1.0, max(samples, 4))
        pts = np.zeros((len(ts), 3), dtype=np.float64)
        for i in range(deg + 1):
            binom = math.comb(deg, i)
            basis = binom * ((1.0 - ts) ** (deg - i)) * (ts ** i)
            pts += basis[:, None] * ctrl[i]
        return cls(pts, closed=False, initial_normal=initial_normal)

    @classmethod
    def catmull_rom(
        cls,
        points: Sequence[Vec3Like],
        closed: bool = False,
        samples: int = 64,
        alpha: float = 0.5,
        initial_normal: Vec3Like | None = None,
    ) -> Curve3D:
        """Centripetal Catmull-Rom spline passing smoothly through every control point."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = len(pts)
        if n < 2:
            raise ValueError("Catmull-Rom needs at least 2 points")
        if n == 2:
            return cls.line(pts[0], pts[1], samples=samples, initial_normal=initial_normal)

        if closed:
            ext = np.vstack([pts[-1:], pts, pts[:2]])
            n_segs = n
        else:
            p_start = 2.0 * pts[0] - pts[1]
            p_end = 2.0 * pts[-1] - pts[-2]
            ext = np.vstack([p_start[None, :], pts, p_end[None, :]])
            n_segs = n - 1

        per_seg = max(samples // n_segs, 4)
        out = []
        for i in range(n_segs):
            p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
            t0 = 0.0
            t1 = t0 + max(float(np.linalg.norm(p1 - p0)), 1e-6) ** alpha
            t2 = t1 + max(float(np.linalg.norm(p2 - p1)), 1e-6) ** alpha
            t3 = t2 + max(float(np.linalg.norm(p3 - p2)), 1e-6) ** alpha

            end_flag = (not closed) and (i == n_segs - 1)
            ts = np.linspace(t1, t2, per_seg + (1 if end_flag else 0), endpoint=end_flag)[:, None]

            a1 = (t1 - ts) / (t1 - t0) * p0 + (ts - t0) / (t1 - t0) * p1
            a2 = (t2 - ts) / (t2 - t1) * p1 + (ts - t1) / (t2 - t1) * p2
            a3 = (t3 - ts) / (t3 - t2) * p2 + (ts - t2) / (t3 - t2) * p3
            b1 = (t2 - ts) / (t2 - t0) * a1 + (ts - t0) / (t2 - t0) * a2
            b2 = (t3 - ts) / (t3 - t1) * a2 + (ts - t1) / (t3 - t1) * a3
            c = (t2 - ts) / (t2 - t1) * b1 + (ts - t1) / (t2 - t1) * b2
            out.append(c)

        return cls(np.vstack(out), closed=closed, initial_normal=initial_normal)

    @classmethod
    def arc(
        cls,
        radius: float,
        start_deg: float = 0.0,
        end_deg: float = 180.0,
        plane: str = "xy",
        center: Vec3Like = (0.0, 0.0, 0.0),
        samples: int = 36,
    ) -> Curve3D:
        c = as_vec3(center)
        ang = np.linspace(math.radians(start_deg), math.radians(end_deg), max(samples, 4))
        u = np.cos(ang) * radius
        v = np.sin(ang) * radius
        z = np.zeros_like(u)
        if plane == "xy":
            pts = np.column_stack([u, v, z]) + c
            init_n = (0.0, 0.0, 1.0)
        elif plane == "xz":
            pts = np.column_stack([u, z, v]) + c
            init_n = (0.0, 1.0, 0.0)
        elif plane == "yz":
            pts = np.column_stack([z, u, v]) + c
            init_n = (1.0, 0.0, 0.0)
        else:
            raise ValueError(f"Unknown plane '{plane}'")
        closed = abs(abs(end_deg - start_deg) - 360.0) < 1e-4
        if closed:
            pts = pts[:-1]
        return cls(pts, closed=closed, initial_normal=init_n)

    @classmethod
    def circle(cls, radius: float, plane: str = "xz", center: Vec3Like = (0.0, 0.0, 0.0), samples: int = 64) -> Curve3D:
        return cls.arc(radius, 0.0, 360.0, plane=plane, center=center, samples=samples + 1)

    @classmethod
    def ellipse(
        cls,
        rx: float,
        ry: float,
        plane: str = "xy",
        center: Vec3Like = (0.0, 0.0, 0.0),
        samples: int = 72,
    ) -> Curve3D:
        c = as_vec3(center)
        ang = np.linspace(0.0, 2.0 * math.pi, max(samples, 12), endpoint=False)
        u = np.cos(ang) * rx
        v = np.sin(ang) * ry
        z = np.zeros_like(u)
        if plane == "xy":
            pts = np.column_stack([u, v, z]) + c
            init_n = (0.0, 0.0, 1.0)
        elif plane == "xz":
            pts = np.column_stack([u, z, v]) + c
            init_n = (0.0, 1.0, 0.0)
        elif plane == "yz":
            pts = np.column_stack([z, u, v]) + c
            init_n = (1.0, 0.0, 0.0)
        else:
            raise ValueError(f"Unknown plane '{plane}'")
        return cls(pts, closed=True, initial_normal=init_n)

    @classmethod
    def helix(
        cls,
        radius: float,
        height: float,
        turns: float,
        radius_end: float | None = None,
        axis: str = "y",
        samples: int = 128,
    ) -> Curve3D:
        r2 = radius if radius_end is None else radius_end
        t = np.linspace(0.0, 1.0, max(samples, 16))
        ang = t * turns * 2.0 * math.pi
        r = radius + (r2 - radius) * t
        h = t * height
        if axis == "y":
            pts = np.column_stack([r * np.cos(ang), h, r * np.sin(ang)])
        elif axis == "z":
            pts = np.column_stack([r * np.cos(ang), r * np.sin(ang), h])
        elif axis == "x":
            pts = np.column_stack([h, r * np.cos(ang), r * np.sin(ang)])
        else:
            raise ValueError(f"Unknown axis '{axis}'")
        return cls(pts, closed=False)

    # --- Sampling & Frames ---
    def point_at(self, t: float) -> np.ndarray:
        """Arc-length normalized position at t in [0, 1]."""
        return self.frame_at(t).origin

    def frame_at(self, t: float) -> CurveFrame:
        """Arc-length normalized Rotation-Minimizing Frame at t in [0, 1]."""
        t_clamped = float(np.clip(t, 0.0, 1.0))
        s = t_clamped * self.length
        loop_pts = np.vstack([self._points, self._points[0:1]]) if self.closed else self._points
        idx = int(np.searchsorted(self._cumlen, s, side="right")) - 1
        idx = max(0, min(idx, len(loop_pts) - 2))
        s0, s1 = self._cumlen[idx], self._cumlen[idx + 1]
        u = 0.0 if (s1 - s0) < 1e-12 else (s - s0) / (s1 - s0)

        p = (1.0 - u) * loop_pts[idx] + u * loop_pts[idx + 1]
        i0 = idx % len(self._points)
        i1 = (idx + 1) % len(self._points)
        tan = normalize((1.0 - u) * self._tangents[i0] + u * self._tangents[i1])
        nor = (1.0 - u) * self._normals[i0] + u * self._normals[i1]
        nor = normalize(nor - float(np.dot(nor, tan)) * tan)
        binor = normalize(np.cross(tan, nor))
        return CurveFrame(origin=p, tangent=tan, normal=nor, binormal=binor)

    def sample_frames(self, count: int) -> list[CurveFrame]:
        ts = np.linspace(0.0, 1.0, max(count, 2), endpoint=not self.closed)
        return [self.frame_at(float(t)) for t in ts]

    def resample(self, count: int) -> Curve3D:
        ts = np.linspace(0.0, 1.0, max(count, 2), endpoint=not self.closed)
        pts = np.array([self.point_at(float(t)) for t in ts], dtype=np.float64)
        return Curve3D(pts, closed=self.closed, initial_normal=self._initial_normal)

    # --- Transforms ---
    def transform(self, mat4: np.ndarray) -> Curve3D:
        pts = transform_points(self._points, mat4)
        init_n = None
        if self._initial_normal is not None:
            init_n = normalize(mat4[:3, :3] @ self._initial_normal)
        return Curve3D(pts, closed=self.closed, initial_normal=init_n)

    def translate(self, x: float, y: float, z: float) -> Curve3D:
        return self.transform(mat4_translate(x, y, z))

    def rotate(self, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> Curve3D:
        return self.transform(mat4_rotate_euler(rx, ry, rz))

    def scale(self, sx: float, sy: float | None = None, sz: float | None = None) -> Curve3D:
        return self.transform(mat4_scale(sx, sy, sz))

    def reverse(self) -> Curve3D:
        return Curve3D(self._points[::-1].copy(), closed=self.closed, initial_normal=self._initial_normal)
