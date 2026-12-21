"""Procedural terrain heightfields: fBm/ridged mountains, hydraulic erosion, river/road carving, pads, scatter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..core.math3d import normalize
from ..core.mesh import MeshData, make_socket
from ..core.noise import fbm2d, ridged2d


@dataclass(frozen=True)
class ScatterPoint:
    """Terrain-snapped placement sample ready for instancing."""

    x: float
    y: float
    z: float
    normal: np.ndarray
    scale: float
    yaw_deg: float


class TerrainField:
    """Rich procedural terrain heightfield with erosion, river/road carving, building pads, and scatter queries."""

    def __init__(
        self,
        size_x: float = 60.0,
        size_z: float = 60.0,
        resolution: int = 128,
        height_scale: float = 8.0,
        ridge_weight: float = 0.45,
        frequency: float = 0.04,
        octaves: int = 5,
        seed: int = 42,
        valley_bowl: float = 0.0,
    ) -> None:
        self.size_x = float(size_x)
        self.size_z = float(size_z)
        self.res = max(int(resolution), 16)
        self.seed = int(seed)

        self.xs = np.linspace(-self.size_x * 0.5, self.size_x * 0.5, self.res)
        self.zs = np.linspace(-self.size_z * 0.5, self.size_z * 0.5, self.res)
        self.xx, self.zz = np.meshgrid(self.xs, self.zs, indexing="xy")

        f = fbm2d(self.xx * frequency, self.zz * frequency, octaves=octaves, seed=seed) * 0.5 + 0.5
        r = ridged2d(self.xx * frequency * 0.9, self.zz * frequency * 0.9, octaves=octaves, seed=seed + 333)
        h = ((1.0 - ridge_weight) * f + ridge_weight * r) * float(height_scale)

        if valley_bowl > 0.0:
            # Raise edges into dramatic amphitheater / alpine valley framing the playable center
            nx = self.xx / (self.size_x * 0.5)
            nz = self.zz / (self.size_z * 0.5)
            rad = np.clip(np.hypot(nx, nz), 0.0, 1.4)
            h += (rad ** 2.2) * float(valley_bowl) * float(height_scale)

        self.heights = h.astype(np.float64)
        self.river_mask = np.zeros_like(self.heights, dtype=np.float64)
        self.road_mask = np.zeros_like(self.heights, dtype=np.float64)
        self.pad_mask = np.zeros_like(self.heights, dtype=np.float64)
        self.water_level: float | None = None

    def erode(self, iterations: int = 80, strength: float = 0.25) -> TerrainField:
        """Fast vectorized cellular hydraulic + thermal erosion for natural gullies and smooth ridges."""
        h = self.heights.copy()
        water = np.zeros_like(h)
        sediment = np.zeros_like(h)
        rain = 0.015
        evap = 0.92
        cap_k = 0.08 * strength
        erode_k = 0.28 * strength
        dep_k = 0.25 * strength

        for _ in range(max(int(iterations), 1)):
            water += rain
            total = h + water
            pad = np.pad(total, 1, mode="edge")
            dn = np.maximum(0.0, total - pad[:-2, 1:-1])
            ds = np.maximum(0.0, total - pad[2:, 1:-1])
            dw = np.maximum(0.0, total - pad[1:-1, :-2])
            de = np.maximum(0.0, total - pad[1:-1, 2:])
            slope = dn + ds + dw + de

            cap = slope * cap_k * water
            diff = cap - sediment
            delta = np.where(diff > 0.0, diff * erode_k, diff * dep_k)
            delta = np.clip(delta, -0.05, 0.05)
            h -= delta
            sediment += delta

            # Subtle thermal talus smoothing
            hp = np.pad(h, 1, mode="edge")
            avg = 0.25 * (hp[:-2, 1:-1] + hp[2:, 1:-1] + hp[1:-1, :-2] + hp[1:-1, 2:])
            h = h + 0.04 * (avg - h)
            water *= evap

        self.heights = h
        return self

    def _dist_to_polyline(self, pts_xz: Sequence[Sequence[float]]) -> np.ndarray:
        pts = np.asarray(pts_xz, dtype=np.float64).reshape(-1, 2)
        min_d2 = np.full_like(self.xx, 1e18)
        for i in range(len(pts) - 1):
            ax, az = pts[i]
            bx, bz = pts[i + 1]
            dx, dz = bx - ax, bz - az
            l2 = max(dx * dx + dz * dz, 1e-12)
            t = np.clip(((self.xx - ax) * dx + (self.zz - az) * dz) / l2, 0.0, 1.0)
            px = ax + t * dx
            pz = az + t * dz
            d2 = (self.xx - px) ** 2 + (self.zz - pz) ** 2
            min_d2 = np.minimum(min_d2, d2)
        return np.sqrt(min_d2)

    def carve_river(
        self,
        points_xz: Sequence[Sequence[float]],
        width: float = 4.5,
        depth: float = 2.0,
        bank_width: float = 4.0,
        bed_level: float | None = None,
    ) -> TerrainField:
        """Carve a winding river channel into the terrain and set the matching water level."""
        dist = self._dist_to_polyline(points_xz)
        half_w = width * 0.5
        t = np.clip((dist - half_w) / max(bank_width, 0.2), 0.0, 1.0)
        # Smoothstep profile: 1 in river channel -> 0 outside banks
        blend = 1.0 - (t * t * (3.0 - 2.0 * t))

        if bed_level is None:
            channel_pts = self.heights[dist <= half_w + 0.5]
            base = float(np.percentile(channel_pts, 25)) if len(channel_pts) > 0 else float(np.median(self.heights))
            target_bed = base - depth
        else:
            target_bed = float(bed_level)

        self.heights = self.heights * (1.0 - blend) + target_bed * blend
        self.river_mask = np.maximum(self.river_mask, np.clip(1.0 - dist / (half_w + bank_width * 0.45), 0.0, 1.0))
        self.water_level = target_bed + depth * 0.52
        # Keep non-river terrain above water_level so stray puddles don't leak far from the channel
        dry_area = dist > (half_w + bank_width * 0.95)
        self.heights = np.where(dry_area, np.maximum(self.heights, self.water_level + 0.30), self.heights)
        return self

    def carve_road(
        self,
        points_xz: Sequence[Sequence[float]],
        width: float = 2.6,
        bank_width: float = 2.0,
        flatten_strength: float = 0.65,
    ) -> TerrainField:
        """Grade and paint a cobblestone/dirt path along a 2D XZ polyline."""
        dist = self._dist_to_polyline(points_xz)
        half_w = width * 0.5
        t = np.clip((dist - half_w) / max(bank_width, 0.2), 0.0, 1.0)
        blend = (1.0 - (t * t * (3.0 - 2.0 * t))) * flatten_strength

        # Smooth height slightly along road corridor for realistic grading
        hp = np.pad(self.heights, 2, mode="edge")
        smooth_h = (
            hp[:-4, 2:-2] + hp[4:, 2:-2] + hp[2:-2, :-4] + hp[2:-2, 4:] + self.heights * 2.0
        ) / 6.0
        # Never sink road below water level
        if self.water_level is not None:
            smooth_h = np.maximum(smooth_h, self.water_level + 0.35)
        self.heights = self.heights * (1.0 - blend) + smooth_h * blend
        road_paint = np.clip(1.0 - np.clip((dist - half_w * 0.75) / max(half_w * 0.6, 0.2), 0.0, 1.0), 0.0, 1.0)
        # Don't paint road underwater
        if self.water_level is not None:
            road_paint = np.where(self.heights > self.water_level + 0.15, road_paint, 0.0)
        self.road_mask = np.maximum(self.road_mask, road_paint)
        return self

    def flatten_pad(
        self,
        x: float,
        z: float,
        radius: float = 4.0,
        blend_width: float = 2.5,
        target_y: float | None = None,
    ) -> float:
        """Flatten a circular building pad cleanly and return its exact elevation."""
        dist = np.hypot(self.xx - float(x), self.zz - float(z))
        y_val = self.elevation_at(x, z) if target_y is None else float(target_y)
        if self.water_level is not None:
            y_val = max(y_val, self.water_level + 0.45)
        t = np.clip((dist - radius) / max(blend_width, 0.2), 0.0, 1.0)
        blend = 1.0 - (t * t * (3.0 - 2.0 * t))
        self.heights = self.heights * (1.0 - blend) + y_val * blend
        self.pad_mask = np.maximum(self.pad_mask, (dist <= radius + blend_width * 0.5).astype(np.float64))
        return float(y_val)

    def elevation_at(self, x: float, z: float) -> float:
        """Exact bilinear interpolated terrain elevation at world (x, z)."""
        fx = (float(x) + self.size_x * 0.5) / self.size_x * (self.res - 1)
        fz = (float(z) + self.size_z * 0.5) / self.size_z * (self.res - 1)
        fx = float(np.clip(fx, 0.0, self.res - 1.0001))
        fz = float(np.clip(fz, 0.0, self.res - 1.0001))
        ix, iz = int(fx), int(fz)
        tx, tz = fx - ix, fz - iz
        h00 = self.heights[iz, ix]
        h10 = self.heights[iz, ix + 1]
        h01 = self.heights[iz + 1, ix]
        h11 = self.heights[iz + 1, ix + 1]
        return float((1 - tx) * (1 - tz) * h00 + tx * (1 - tz) * h10 + (1 - tx) * tz * h01 + tx * tz * h11)

    def normal_at(self, x: float, z: float) -> np.ndarray:
        eps = max(self.size_x, self.size_z) / self.res
        hx = (self.elevation_at(x + eps, z) - self.elevation_at(x - eps, z)) / (2.0 * eps)
        hz = (self.elevation_at(x, z + eps) - self.elevation_at(x, z - eps)) / (2.0 * eps)
        return normalize(np.array([-hx, 1.0, -hz], dtype=np.float64))

    def slope_deg_at(self, x: float, z: float) -> float:
        n = self.normal_at(x, z)
        return float(math.degrees(math.acos(np.clip(n[1], -1.0, 1.0))))

    def scatter_points(
        self,
        count: int,
        seed: int = 101,
        min_spacing: float = 2.2,
        min_y: float | None = None,
        max_y: float | None = None,
        max_slope_deg: float = 34.0,
        scale_range: tuple[float, float] = (0.8, 1.3),
        avoid_water: bool = True,
        avoid_roads: bool = True,
        avoid_pads: bool = True,
        avoid_zones: Sequence[tuple[float, float, float]] = (),
        margin: float = 2.5,
    ) -> list[ScatterPoint]:
        """Deterministic blue-noise-like scatter respecting slope, water, roads, building pads, and spacing."""
        rng = np.random.default_rng(int(seed))
        results: list[ScatterPoint] = []
        hx = self.size_x * 0.5 - margin
        hz = self.size_z * 0.5 - margin
        min_d2 = float(min_spacing) ** 2
        attempts = max(count * 35, 300)

        for _ in range(attempts):
            if len(results) >= count:
                break
            x = float(rng.uniform(-hx, hx))
            z = float(rng.uniform(-hz, hz))

            ix = int(np.clip((x + self.size_x * 0.5) / self.size_x * (self.res - 1), 0, self.res - 1))
            iz = int(np.clip((z + self.size_z * 0.5) / self.size_z * (self.res - 1), 0, self.res - 1))

            if avoid_roads and self.road_mask[iz, ix] > 0.15:
                continue
            if avoid_pads and self.pad_mask[iz, ix] > 0.15:
                continue
            if avoid_water and self.river_mask[iz, ix] > 0.2:
                continue

            y = self.elevation_at(x, z)
            if avoid_water and self.water_level is not None and y <= self.water_level + 0.25:
                continue
            if min_y is not None and y < min_y:
                continue
            if max_y is not None and y > max_y:
                continue

            slope = self.slope_deg_at(x, z)
            if slope > max_slope_deg:
                continue

            blocked = False
            for ax, az, ar in avoid_zones:
                if (x - ax) ** 2 + (z - az) ** 2 < ar * ar:
                    blocked = True
                    break
            if blocked:
                continue

            for sp in results:
                if (x - sp.x) ** 2 + (z - sp.z) ** 2 < min_d2:
                    blocked = True
                    break
            if blocked:
                continue

            sc = float(rng.uniform(scale_range[0], scale_range[1]))
            yaw = float(rng.uniform(0.0, 360.0))
            results.append(ScatterPoint(x=x, y=y, z=z, normal=self.normal_at(x, z), scale=sc, yaw_deg=yaw))

        return results

    def to_mesh(self, skirt_depth: float = 2.0, snow_ratio: float = 0.78) -> MeshData:
        """Convert terrain to a solid block mesh with automatic biome vertex colors (grass, rock, sand, road, snow)."""
        R = self.res
        verts_top = np.column_stack([self.xx.ravel(), self.heights.ravel(), self.zz.ravel()])
        u = (self.xx.ravel() + self.size_x * 0.5) / self.size_x
        v = (self.zz.ravel() + self.size_z * 0.5) / self.size_z
        uvs_top = np.column_stack([u, v]).astype(np.float32)

        # Compute per-vertex slope & normalized height for lush biome coloring
        gy, gx = np.gradient(self.heights, self.size_z / (R - 1), self.size_x / (R - 1))
        slope_cos = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
        slope_deg = np.degrees(np.arccos(np.clip(slope_cos, 0.0, 1.0)))

        hmin, hmax = float(self.heights.min()), float(self.heights.max())
        h_norm = (self.heights - hmin) / max(hmax - hmin, 1e-6)
        micro = fbm2d(self.xx * 0.25, self.zz * 0.25, octaves=3, seed=self.seed + 77) * 0.08

        # Base alpine meadow green with subtle warmth variation
        col = np.zeros((R, R, 4), dtype=np.float64)
        grass_low = np.array([0.23, 0.39, 0.17])
        grass_hi = np.array([0.33, 0.44, 0.20])
        t_g = np.clip(h_norm * 1.4 + micro, 0.0, 1.0)[..., None]
        col[..., :3] = grass_low * (1.0 - t_g) + grass_hi * t_g
        col[..., 3] = 1.0

        # Riverbed gravel / sand
        sand_col = np.array([0.56, 0.50, 0.38])
        river_w = np.clip(self.river_mask * 1.35, 0.0, 1.0)[..., None]
        col[..., :3] = col[..., :3] * (1.0 - river_w) + sand_col * river_w

        # Steep rocky cliffs
        rock_col = np.array([0.41, 0.40, 0.38]) + micro[..., None] * 0.45
        rock_w = np.clip((slope_deg - 24.0) / 18.0, 0.0, 1.0)[..., None]
        col[..., :3] = col[..., :3] * (1.0 - rock_w) + rock_col * rock_w

        # Snow caps on high gentle peaks
        snow_col = np.array([0.90, 0.92, 0.95])
        snow_w = (np.clip((h_norm + micro * 0.5 - snow_ratio) / 0.14, 0.0, 1.0) * np.clip((48.0 - slope_deg) / 18.0, 0.0, 1.0))[..., None]
        col[..., :3] = col[..., :3] * (1.0 - snow_w) + snow_col * snow_w

        # Cobblestone / packed dirt road
        road_col = np.array([0.55, 0.49, 0.41]) + micro[..., None] * 0.35
        road_w = np.clip(self.road_mask * 1.15, 0.0, 1.0)[..., None]
        col[..., :3] = col[..., :3] * (1.0 - road_w) + road_col * road_w

        vcols_top = np.clip(col.reshape(-1, 4), 0.0, 1.0).astype(np.float32)

        # Grid triangles (upward winding: cross(v1-v0, v2-v0) points +Y)
        r = np.arange(R - 1)[:, None]
        c = np.arange(R - 1)[None, :]
        i0 = r * R + c
        i1 = i0 + 1
        i2 = i0 + R
        i3 = i2 + 1
        t1 = np.stack([i0, i2, i1], axis=-1).reshape(-1, 3)
        t2 = np.stack([i1, i2, i3], axis=-1).reshape(-1, 3)
        faces_list = [t1, t2]

        verts_list = [verts_top]
        uvs_list = [uvs_top]
        vcols_list = [vcols_top]

        if skirt_depth > 0.0:
            base_y = hmin - float(skirt_depth)
            skirt_col = np.array([0.24, 0.22, 0.20, 1.0], dtype=np.float32)
            # Duplicate perimeter top vertices so skirt walls have crisp vertical normals & solid dark earth color!
            perim_top = (
                list(range(0, R))
                + [row * R + (R - 1) for row in range(1, R)]
                + [((R - 1) * R + col_i) for col_i in range(R - 2, -1, -1)]
                + [row * R for row in range(R - 2, 0, -1)]
            )
            n_p = len(perim_top)
            top_dup_start = len(verts_top)
            top_dup_verts = verts_top[perim_top].copy()
            bot_start = top_dup_start + n_p
            bot_verts = verts_top[perim_top].copy()
            bot_verts[:, 1] = base_y
            verts_list.append(top_dup_verts)
            verts_list.append(bot_verts)
            uvs_list.append(uvs_top[perim_top])
            uvs_list.append(uvs_top[perim_top])
            vcols_list.append(np.tile(skirt_col, (n_p, 1)))
            vcols_list.append(np.tile(skirt_col, (n_p, 1)))

            wall_faces = []
            for k in range(n_p):
                kn = (k + 1) % n_p
                t0_i, t1_i = top_dup_start + k, top_dup_start + kn
                b0_i, b1_i = bot_start + k, bot_start + kn
                # Outward normal on perimeter skirt: (t1 - t0) x (b0 - t0) points outward;
                # edge t0->t1 opposes top surface boundary edge i1->i0, and b1->b0 opposes bottom cap b0->b1.
                wall_faces.append([t0_i, t1_i, b1_i])
                wall_faces.append([t0_i, b1_i, b0_i])
            c_idx = bot_start + n_p
            verts_list.append(np.array([[0.0, base_y, 0.0]]))
            uvs_list.append(np.array([[0.5, 0.5]], dtype=np.float32))
            vcols_list.append(skirt_col[None, :])
            for k in range(n_p):
                kn = (k + 1) % n_p
                # Outward downward (-Y) winding for bottom cap: (b0 - c) x (b1 - c) points -Y
                wall_faces.append([c_idx, bot_start + k, bot_start + kn])
            faces_list.append(np.asarray(wall_faces, dtype=np.int32))

        mesh = MeshData(
            vertices=np.vstack(verts_list),
            faces=np.vstack(faces_list).astype(np.int32),
            uvs=np.vstack(uvs_list),
            vertex_colors=np.vstack(vcols_list),
            crease_angle=55.0,
            uv_mode="preserve",
        )
        mesh.sockets["center"] = make_socket("center", [0.0, self.elevation_at(0.0, 0.0), 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
        return mesh

    def water_mesh(self, level: float | None = None, margin: float = 0.2, thickness: float = 0.12) -> MeshData:
        """Build a watertight water slab spanning submerged areas at `self.water_level`."""
        from .primitives import plane

        wl = self.water_level if level is None else float(level)
        if wl is None:
            wl = float(np.percentile(self.heights, 18))
        return plane(self.size_x - margin, self.size_z - margin, segs_x=24, segs_z=24, y=wl, thickness=thickness)
