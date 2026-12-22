"""2D parametric cross-section profiles with Shapely boolean & fillet support."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .topology import LazyModule

shapely = LazyModule("shapely")


def _ensure_ccw(pts: np.ndarray) -> np.ndarray:
    x = pts[:, 0]
    y = pts[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if area2 < 0.0:
        return pts[::-1].copy()
    return pts.copy()


def _dedup_ring(pts: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("Profile2D requires at least 3 points")
    if np.linalg.norm(pts[0] - pts[-1]) < tol:
        pts = pts[:-1]
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > tol:
            keep.append(i)
    pts = pts[keep]
    if len(pts) >= 3 and np.linalg.norm(pts[0] - pts[-1]) < tol:
        pts = pts[:-1]
    return pts


def triangulate_rings(rings: list[np.ndarray]) -> np.ndarray:
    """Triangulate an outer ring and its holes so that every boundary vertex is used (needed for watertight caps)."""
    import mapbox_earcut as earcut

    pts = np.vstack(rings).astype(np.float64)
    ends = np.cumsum([len(r) for r in rings], dtype=np.uint32)
    tris = earcut.triangulate_float64(pts, ends).reshape(-1, 3).astype(np.int32)
    a, b, c = (pts[tris[:, k]] for k in range(3))
    area2 = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    span = float(np.ptp(pts, axis=0).max())
    if len(tris) == len(pts) + 2 * (len(rings) - 1) - 2 and float(area2.min()) > 1e-9 * span * span:
        return tris
    # Earcut can emit flat triangles where vertices line up across a hole. Constrained Delaunay does not.
    parts = shapely.constrained_delaunay_triangles(shapely.Polygon(rings[0], rings[1:])).geoms
    corners = np.array([np.asarray(t.exterior.coords)[:3] for t in parts]).reshape(-1, 2)
    if not len(corners):
        return tris
    index = np.argmin(((corners[:, None] - pts[None]) ** 2).sum(-1), axis=1).reshape(-1, 3)
    a, b, c = (pts[index[:, k]] for k in range(3))
    flip = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) < (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    index[flip] = index[flip][:, ::-1]
    return index.astype(np.int32)


@dataclass(frozen=True)
class Profile2D:
    """Closed 2D cross-section (CCW outer loop + optional CW holes) for extrude, sweep, loft, revolve."""

    points: np.ndarray  # (N, 2) CCW
    holes: tuple[np.ndarray, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        pts = _ensure_ccw(_dedup_ring(self.points))
        object.__setattr__(self, "points", pts)
        clean_holes = []
        for h in self.holes:
            h_pts = _dedup_ring(h)
            # Ensure CW for holes
            x, y = h_pts[:, 0], h_pts[:, 1]
            area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
            if area2 > 0.0:
                h_pts = h_pts[::-1].copy()
            clean_holes.append(h_pts)
        object.__setattr__(self, "holes", tuple(clean_holes))

    # --- Constructors ---
    @classmethod
    def circle(cls, radius: float, segments: int = 32) -> Profile2D:
        angles = np.linspace(0.0, 2.0 * math.pi, max(segments, 6), endpoint=False)
        pts = np.column_stack([np.cos(angles) * radius, np.sin(angles) * radius])
        return cls(pts)

    @classmethod
    def ellipse(cls, rx: float, ry: float, segments: int = 32) -> Profile2D:
        angles = np.linspace(0.0, 2.0 * math.pi, max(segments, 8), endpoint=False)
        pts = np.column_stack([np.cos(angles) * rx, np.sin(angles) * ry])
        return cls(pts)

    @classmethod
    def rect(cls, width: float, height: float, fillet: float = 0.0, corner_segs: int = 6) -> Profile2D:
        hw, hh = width * 0.5, height * 0.5
        if fillet <= 1e-9:
            pts = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float64)
            return cls(pts)
        r = min(fillet, hw * 0.98, hh * 0.98)
        cs = max(corner_segs, 2)
        corners = [
            (hw - r, -hh + r, -math.pi * 0.5, 0.0),
            (hw - r, hh - r, 0.0, math.pi * 0.5),
            (-hw + r, hh - r, math.pi * 0.5, math.pi),
            (-hw + r, -hh + r, math.pi, math.pi * 1.5),
        ]
        pts_list = []
        for cx, cy, a0, a1 in corners:
            ang = np.linspace(a0, a1, cs, endpoint=True)
            pts_list.append(np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)]))
        return cls(np.vstack(pts_list))

    @classmethod
    def stadium(cls, width: float, height: float, segments: int = 24) -> Profile2D:
        r = min(width, height) * 0.5
        return cls.rect(width, height, fillet=r, corner_segs=max(segments // 4, 4))

    @classmethod
    def octagon(cls, width: float, height: float | None = None, chamfer: float = 0.28) -> Profile2D:
        """Octagonal profile (ideal for ergonomic tennis racket grips & tool shafts)."""
        h = width if height is None else height
        hw, hh = width * 0.5, h * 0.5
        cx = hw * np.clip(chamfer, 0.05, 0.48)
        cy = hh * np.clip(chamfer, 0.05, 0.48)
        pts = np.array(
            [
                [-hw + cx, -hh],
                [hw - cx, -hh],
                [hw, -hh + cy],
                [hw, hh - cy],
                [hw - cx, hh],
                [-hw + cx, hh],
                [-hw, hh - cy],
                [-hw, -hh + cy],
            ],
            dtype=np.float64,
        )
        return cls(pts)

    @classmethod
    def ngon(cls, sides: int, radius: float, rotation_deg: float = 0.0) -> Profile2D:
        s = max(int(sides), 3)
        a0 = math.radians(rotation_deg)
        angles = a0 + np.linspace(0.0, 2.0 * math.pi, s, endpoint=False)
        pts = np.column_stack([np.cos(angles) * radius, np.sin(angles) * radius])
        return cls(pts)

    @classmethod
    def diamond(cls, width: float, height: float, bevel: float = 0.0) -> Profile2D:
        """Diamond / faceted blade cross-section (pickaxe beak, sword, chisel)."""
        hw, hh = width * 0.5, height * 0.5
        if bevel <= 1e-9:
            pts = np.array([[0.0, -hh], [hw, 0.0], [0.0, hh], [-hw, 0.0]], dtype=np.float64)
            return cls(pts)
        b = np.clip(bevel, 0.01, 0.45)
        pts = np.array(
            [
                [-hw * b, -hh],
                [hw * b, -hh],
                [hw, -hh * b],
                [hw, hh * b],
                [hw * b, hh],
                [-hw * b, hh],
                [-hw, hh * b],
                [-hw, -hh * b],
            ],
            dtype=np.float64,
        )
        return cls(pts)

    @classmethod
    def airfoil(cls, width: float, thickness: float, segments: int = 28) -> Profile2D:
        """Aerodynamic rounded-diamond / NACA-like cross-section (racket frames, blades, wings)."""
        n = max(segments, 12)
        t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        # Superellipse + slight teardrop asymmetry for sleek sport-frame aerodynamics
        cx = np.cos(t)
        sy = np.sin(t)
        x = np.sign(cx) * (np.abs(cx) ** 0.85) * (width * 0.5)
        y = np.sign(sy) * (np.abs(sy) ** 0.85) * (thickness * 0.5) * (1.0 - 0.14 * cx)
        return cls(np.column_stack([x, y]))

    @classmethod
    def ring(cls, outer_radius: float, inner_radius: float, segments: int = 32) -> Profile2D:
        outer = cls.circle(outer_radius, segments)
        inner = cls.circle(inner_radius, segments)
        return cls(outer.points, holes=(inner.points[::-1],))

    @classmethod
    def arch(cls, width: float, total_height: float, spring_height: float | None = None, segments: int = 24) -> Profile2D:
        """Architectural arch profile (bottom y=0 to total_height)."""
        hw = width * 0.5
        sh = (total_height - hw) if spring_height is None else spring_height
        sh = max(0.0, min(sh, total_height - 1e-4))
        arch_h = total_height - sh
        ang = np.linspace(0.0, math.pi, max(segments, 8))
        arc_pts = np.column_stack([hw * np.cos(ang), sh + arch_h * np.sin(ang)])
        pts = np.vstack([[[-hw, 0.0], [hw, 0.0]], arc_pts])
        return cls(pts)

    @classmethod
    def star(cls, num_points: int, r_outer: float, r_inner: float) -> Profile2D:
        n = max(int(num_points), 3) * 2
        angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        radii = np.where(np.arange(n) % 2 == 0, r_outer, r_inner)
        return cls(np.column_stack([np.cos(angles) * radii, np.sin(angles) * radii]))

    @classmethod
    def polygon(cls, points: Sequence[Sequence[float]], fillet: float = 0.0, corner_segs: int = 4) -> Profile2D:
        pts = _ensure_ccw(_dedup_ring(np.asarray(points, dtype=np.float64)))
        if len(pts) < 3 or not np.isfinite(pts).all():
            raise ValueError("Profile2D.polygon needs at least 3 different, finite points.")
        if not shapely.is_valid(shapely.Polygon(pts)):
            raise ValueError(f"Profile2D.polygon: the outline crosses itself ({shapely.is_valid_reason(shapely.Polygon(pts))}). List the points in order around the shape.")
        if fillet <= 1e-9:
            return cls(pts)
        # Round corners via Shapely buffer(-r).buffer(+r)
        poly = shapely.Polygon(pts)
        rounded = poly.buffer(-fillet, join_style=2).buffer(fillet, quad_segs=max(corner_segs, 3))
        if rounded.is_empty or not isinstance(rounded, shapely.Polygon):
            return cls(pts)
        return cls(np.asarray(rounded.exterior.coords[:-1], dtype=np.float64))

    # --- Operations ---
    def to_shapely(self) -> Any:
        return shapely.Polygon(self.points, holes=[h for h in self.holes])

    @classmethod
    def from_shapely(cls, poly: Any) -> Profile2D:
        if poly.is_empty:
            raise ValueError("Empty 2D polygon result")
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        ext = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
        holes = tuple(np.asarray(r.coords[:-1], dtype=np.float64) for r in poly.interiors)
        return cls(ext, holes=holes)

    def scale(self, sx: float, sy: float | None = None) -> Profile2D:
        sy = sx if sy is None else sy
        s = np.array([sx, sy], dtype=np.float64)
        return Profile2D(self.points * s, holes=tuple(h * s for h in self.holes))

    def translate(self, dx: float, dy: float) -> Profile2D:
        d = np.array([dx, dy], dtype=np.float64)
        return Profile2D(self.points + d, holes=tuple(h + d for h in self.holes))

    def rotate(self, deg: float) -> Profile2D:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return Profile2D(self.points @ rot.T, holes=tuple(h @ rot.T for h in self.holes))

    def offset(self, distance: float, quad_segs: int = 8) -> Profile2D:
        return Profile2D.from_shapely(self.to_shapely().buffer(distance, quad_segs=quad_segs))

    def union(self, other: Profile2D) -> Profile2D:
        return Profile2D.from_shapely(self.to_shapely().union(other.to_shapely()))

    def subtract(self, other: Profile2D) -> Profile2D:
        return Profile2D.from_shapely(self.to_shapely().difference(other.to_shapely()))

    def intersect(self, other: Profile2D) -> Profile2D:
        return Profile2D.from_shapely(self.to_shapely().intersection(other.to_shapely()))

    def resample(self, count: int) -> Profile2D:
        """Resample outer boundary to exact `count` arc-length-uniform vertices (crucial for clean lofts!)."""
        pts = self.points
        closed = np.vstack([pts, pts[0:1]])
        seg_lens = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total = float(cum[-1])
        if total < 1e-12:
            return self
        targets = np.linspace(0.0, total, max(count, 3), endpoint=False)
        xs = np.interp(targets, cum, closed[:, 0])
        ys = np.interp(targets, cum, closed[:, 1])
        return Profile2D(np.column_stack([xs, ys]))

    def triangulate(self) -> tuple[np.ndarray, np.ndarray]:
        """Triangulate 2D profile (supporting arbitrary concave shapes & holes) via mapbox-earcut."""
        rings = [self.points] + list(self.holes)
        all_pts = np.vstack(rings).astype(np.float64)
        return all_pts, triangulate_rings(rings)
