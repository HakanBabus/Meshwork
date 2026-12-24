"""Scene graph with named Parts, semantic Sockets, spatial mates, terrain snapping, and GPU instancing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from ..core.curves import Curve3D
from ..core.math3d import (
    Vec3Like,
    as_vec3,
    mat4_from_frame,
    mat4_identity,
    mat4_rotate_axis_angle,
    mat4_rotate_euler,
    mat4_rotation_between,
    mat4_scale,
    mat4_translate,
    normalize,
    orthonormal_basis,
)
from ..core.mesh import MeshData, Socket, make_socket
from ..core.topology import nearest
from ..geometry.terrain import ScatterPoint, TerrainField
from ..materials.pbr import Material, mat_solid, mat_terrain_biome, mat_water


@dataclass
class Part:
    """Named 3D object inside a Scene with world transform, PBR material, sockets, and overlap rules."""

    name: str
    mesh: MeshData
    material: Material
    transform: np.ndarray = field(default_factory=mat4_identity)
    parent: str | None = None
    tags: set[str] = field(default_factory=set)
    allow_overlap_with: set[str] = field(default_factory=set)
    metadata: dict[str, Any] = field(default_factory=dict)

    def world_mesh(self) -> MeshData:
        return self.mesh.transform(self.transform)

    def world_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.world_mesh().bounds

    @property
    def size(self) -> np.ndarray:
        bmin, bmax = self.world_bounds()
        return bmax - bmin

    @property
    def center(self) -> np.ndarray:
        bmin, bmax = self.world_bounds()
        return (bmin + bmax) * 0.5

    def define_socket(
        self,
        name: str,
        origin: Vec3Like,
        normal: Vec3Like,
        tangent: Vec3Like | None = None,
    ) -> Part:
        """Define a named attachment socket in local part coordinates."""
        self.mesh.sockets[name] = make_socket(name, origin, normal, tangent)
        return self

    def world_socket(self, name: str) -> Socket:
        """Return a named socket (custom or built-in top/bottom/front/back/left/right/center) in world coordinates."""
        if name in self.mesh.sockets:
            return self.mesh.sockets[name].transformed(self.transform)
        # Built-in axis-aligned sockets are computed on the world-transformed mesh so 'top' is always world +Y!
        return self.world_mesh().get_socket(name)

    def local_socket(self, name: str) -> Socket:
        return self.mesh.get_socket(name)

    def translate(self, dx: float, dy: float, dz: float) -> Part:
        self.transform = mat4_translate(dx, dy, dz) @ self.transform
        return self

    def rotate(self, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0, about_center: bool = True) -> Part:
        r = mat4_rotate_euler(rx, ry, rz)
        if about_center:
            c = self.center
            self.transform = mat4_translate(*c) @ r @ mat4_translate(*(-c)) @ self.transform
        else:
            self.transform = r @ self.transform
        return self

    def set_pose(
        self,
        pos: Vec3Like = (0.0, 0.0, 0.0),
        rot: Vec3Like = (0.0, 0.0, 0.0),
        scale: float | Vec3Like = 1.0,
    ) -> Part:
        p = as_vec3(pos)
        r = as_vec3(rot)
        if isinstance(scale, (int, float)):
            s = mat4_scale(float(scale))
        else:
            sv = as_vec3(scale)
            s = mat4_scale(sv[0], sv[1], sv[2])
        self.transform = mat4_translate(*p) @ mat4_rotate_euler(*r) @ s
        return self


@dataclass
class TemplatePiece:
    """One sub-mesh + material belonging to an instanced asset (e.g. tree trunk + tree foliage)."""

    suffix: str
    mesh: MeshData
    material: Material


@dataclass
class InstanceGroup:
    """GPU/glTF-instanced group sharing template geometry across many world transforms & optional per-instance RGBA tints."""

    name: str
    pieces: list[TemplatePiece]
    transforms: list[np.ndarray]
    colors: list[tuple[float, float, float, float]] | None = None
    tags: set[str] = field(default_factory=lambda: {"instanced"})

    @property
    def instance_count(self) -> int:
        return len(self.transforms)

    @property
    def triangles_per_instance(self) -> int:
        return sum(p.mesh.triangle_count for p in self.pieces)

    @property
    def total_triangles(self) -> int:
        return self.triangles_per_instance * self.instance_count

    def template_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        mins, maxs = [], []
        for pc in self.pieces:
            if pc.mesh.triangle_count > 0:
                b0, b1 = pc.mesh.bounds
                mins.append(b0)
                maxs.append(b1)
        if not mins:
            z = np.zeros(3, dtype=np.float64)
            return z, z.copy()
        return np.vstack(mins).min(axis=0), np.vstack(maxs).max(axis=0)


class Scene:
    """Agent-native semantic 3D scene with sockets, mates, terrain, instancing, audit, render, and export."""

    def __init__(self, name: str = "untitled") -> None:
        self.name = str(name)
        self.parts: dict[str, Part] = {}
        self.instances: dict[str, InstanceGroup] = {}
        self.terrain: TerrainField | None = None
        self.terrain_part_name: str | None = None
        self.metadata: dict[str, Any] = {}
        self.moving: dict[str, tuple[tuple[str, ...], str | tuple[float, float, float]]] = {}

    def _resolve_part(self, part_or_name: Part | str) -> Part:
        if isinstance(part_or_name, Part):
            return part_or_name
        if part_or_name not in self.parts:
            avail = ", ".join(sorted(self.parts.keys()))
            raise KeyError(f"Unknown part '{part_or_name}'. Available parts: [{avail}]")
        return self.parts[part_or_name]

    def _claim(self, name: str, replace: bool = False) -> str:
        """A name can be used once, so that nothing disappears without a word."""
        name = str(name)
        if not replace and (name in self.parts or name in self.instances):
            raise ValueError(f"'{name}' is already in the scene. Use another name, or pass replace=True to swap it.")
        return name

    # --- Adding Geometry ---
    def add(
        self,
        name: str,
        mesh: MeshData,
        material: Material | None = None,
        pos: Vec3Like = (0.0, 0.0, 0.0),
        rot: Vec3Like = (0.0, 0.0, 0.0),
        scale: float | Vec3Like = 1.0,
        parent: str | None = None,
        tags: Iterable[str] = (),
        allow_overlap_with: Iterable[str] = (),
        replace: bool = False,
    ) -> Part:
        """Add a named Part. `replace=True` swaps an existing part of that name."""
        self._claim(name, replace)
        mat = material if material is not None else mat_solid(f"mat_{name}")
        p = Part(
            name=str(name),
            mesh=mesh.copy(),
            material=mat,
            parent=parent,
            tags=set(tags),
            allow_overlap_with=set(allow_overlap_with),
        )
        p.set_pose(pos=pos, rot=rot, scale=scale)
        self.parts[p.name] = p
        return p

    def remove(self, name: str) -> bool:
        removed = False
        if name in self.parts:
            del self.parts[name]
            removed = True
        if name in self.instances:
            del self.instances[name]
            removed = True
        if name == self.terrain_part_name and removed:
            self.terrain = self.terrain_part_name = None
        return removed

    def add_terrain(
        self,
        terrain: TerrainField,
        name: str = "terrain",
        material: Material | None = None,
        skirt_depth: float = 2.0,
        snow_ratio: float = 0.78,
        add_water: bool = True,
        water_material: Material | None = None,
    ) -> Part:
        """Add a TerrainField to the scene, register it for `seat_on`, and optionally add matching water."""
        self.terrain = terrain
        self.terrain_part_name = name
        t_mat = material if material is not None else mat_terrain_biome()
        t_mesh = terrain.to_mesh(skirt_depth=skirt_depth, snow_ratio=snow_ratio)
        part = self.add(name, t_mesh, material=t_mat, tags={"ground", "terrain"})
        if add_water and terrain.water_level is not None:
            w_mat = water_material if water_material is not None else mat_water()
            self.add(
                f"{name}_water",
                terrain.water_mesh(),
                material=w_mat,
                tags={"water", "decorative"},
                allow_overlap_with={name},
            )
            part.allow_overlap_with.add(f"{name}_water")
        return part

    def add_instances(
        self,
        group_name: str,
        pieces: Sequence[tuple[str, MeshData, Material]] | Sequence[TemplatePiece],
        transforms: Sequence[np.ndarray],
        colors: Sequence[Sequence[float]] | None = None,
        tags: Iterable[str] = ("instanced",),
        replace: bool = False,
    ) -> InstanceGroup:
        self._claim(group_name, replace)
        tpls = [
            p if isinstance(p, TemplatePiece) else TemplatePiece(suffix=str(p[0]), mesh=p[1].copy(), material=p[2])
            for p in pieces
        ]
        placed = [np.asarray(t, dtype=np.float64).copy() for t in transforms]
        if wrong := [t.shape for t in placed if t.shape != (4, 4)]:
            raise ValueError(f"add_instances('{group_name}'): every transform is a 4x4 matrix, got shape {wrong[0]}. Build them with mat4_trs(pos, rot, scale).")
        if colors is not None and len(colors) != len(placed):
            raise ValueError(f"add_instances('{group_name}'): {len(colors)} colors for {len(placed)} transforms. Give one color per instance.")
        norm_cols: list[tuple[float, float, float, float]] | None = None
        if colors is not None:
            norm_cols = []
            for c in colors:
                if len(c) == 3:
                    norm_cols.append((float(c[0]), float(c[1]), float(c[2]), 1.0))
                else:
                    norm_cols.append((float(c[0]), float(c[1]), float(c[2]), float(c[3])))
        grp = InstanceGroup(
            name=str(group_name),
            pieces=tpls,
            transforms=placed,
            colors=norm_cols,
            tags=set(tags) | {"instanced"},
        )
        self.instances[grp.name] = grp
        return grp

    def scatter_on_terrain(
        self,
        group_name: str,
        pieces: Sequence[tuple[str, MeshData, Material]] | Sequence[TemplatePiece],
        count: int = 40,
        seed: int = 101,
        min_spacing: float = 2.4,
        min_y: float | None = None,
        max_y: float | None = None,
        max_slope_deg: float = 34.0,
        scale_range: tuple[float, float] = (0.8, 1.3),
        sink: float = 0.08,
        align_normal: float = 0.12,
        avoid_water: bool = True,
        avoid_roads: bool = True,
        avoid_pads: bool = True,
        avoid_zones: Sequence[tuple[float, float, float]] = (),
        margin: float = 2.5,
    ) -> InstanceGroup:
        """Scatter instanced multi-part assets cleanly seated onto `self.terrain`."""
        if self.terrain is None:
            raise RuntimeError("No terrain registered in scene; call scene.add_terrain(...) first.")
        pts: list[ScatterPoint] = self.terrain.scatter_points(
            count=count,
            seed=seed,
            min_spacing=min_spacing,
            min_y=min_y,
            max_y=max_y,
            max_slope_deg=max_slope_deg,
            scale_range=scale_range,
            avoid_water=avoid_water,
            avoid_roads=avoid_roads,
            avoid_pads=avoid_pads,
            avoid_zones=avoid_zones,
            margin=margin,
        )
        transforms: list[np.ndarray] = []
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        for sp in pts:
            blended_n = normalize(up * (1.0 - align_normal) + sp.normal * align_normal)
            tilt = mat4_rotation_between(up, blended_n)
            yaw = mat4_rotate_euler(0.0, sp.yaw_deg, 0.0)
            sc = mat4_scale(sp.scale)
            tr = mat4_translate(sp.x, sp.y - sink, sp.z)
            transforms.append(tr @ tilt @ yaw @ sc)
        return self.add_instances(group_name, pieces, transforms, tags=("instanced", "scattered"))

    # --- Zero-Guesswork Semantic Mating & Placement ---
    def attach(
        self,
        child: Part | str,
        child_socket: str,
        target: Part | str,
        target_socket: str,
        offset: Vec3Like = (0.0, 0.0, 0.0),
        twist_deg: float = 0.0,
        embed: float = 0.0,
        allow_overlap: bool = True,
    ) -> Part:
        """Mate `child`'s named socket flush against `target`'s named socket!

        - `child_socket.normal` aligns opposite to `target_socket.normal` (face-to-face contact).
        - `embed > 0` sinks the child inward along `-target_socket.normal` for snug mechanical sockets.
        - `offset` is applied in target socket frame `(tangent, bitangent, normal)`.
        """
        c_part = self._resolve_part(child)
        t_part = self._resolve_part(target)

        cs = c_part.local_socket(child_socket)
        ts = t_part.world_socket(target_socket)

        # Build target frame where Z = -ts.normal (so child's socket normal points INTO target)
        t_z = -ts.normal
        t_x, t_y, _ = orthonormal_basis(t_z, ts.tangent)
        if abs(twist_deg) > 1e-6:
            r_tw = mat4_rotate_axis_angle(ts.normal, twist_deg)[:3, :3]
            t_x = normalize(r_tw @ t_x)
            t_y = normalize(np.cross(t_z, t_x))

        off = as_vec3(offset)
        world_origin = (
            ts.origin
            + ts.tangent * off[0]
            + ts.bitangent * off[1]
            + ts.normal * (off[2] - float(embed))
        )
        m_target_world = mat4_from_frame(world_origin, t_x, t_y, t_z)

        # The child keeps its scale. Its rotation comes from the mate.
        size = np.linalg.norm(c_part.transform[:3, :3], axis=0)
        if np.linalg.det(c_part.transform[:3, :3]) < 0.0:
            size[0] = -size[0]
        scale = mat4_scale(*size)
        cs = cs.transformed(scale)
        c_x, c_y, c_z = orthonormal_basis(cs.normal, cs.tangent)
        m_child_local = mat4_from_frame(cs.origin, c_x, c_y, c_z)
        c_part.transform = m_target_world @ np.linalg.inv(m_child_local) @ scale
        c_part.parent = t_part.name
        if allow_overlap or embed > 1e-6:
            c_part.allow_overlap_with.add(t_part.name)
            t_part.allow_overlap_with.add(c_part.name)
        return c_part

    def seat_on(
        self,
        part: Part | str,
        target: Part | str | TerrainField | None = None,
        x: float | None = None,
        z: float | None = None,
        sink: float = 0.0,
        align_normal: float = 0.0,
    ) -> Part:
        """Seat `part`'s bottom flush onto terrain, another Part's top, or Y=0 ground."""
        p = self._resolve_part(part)
        bmin, bmax = p.world_bounds()
        c = (bmin + bmax) * 0.5
        tx = float(c[0]) if x is None else float(x)
        tz = float(c[2]) if z is None else float(z)

        terrain_ref = target if isinstance(target, TerrainField) else (self.terrain if target is None else None)
        if terrain_ref is not None:
            ty = terrain_ref.elevation_at(tx, tz) - float(sink)
            p.translate(tx - float(c[0]), ty - float(bmin[1]), tz - float(c[2]))
            if align_normal > 1e-4:
                n = terrain_ref.normal_at(tx, tz)
                up = np.array([0.0, 1.0, 0.0])
                blended = normalize(up * (1.0 - align_normal) + n * align_normal)
                rot_m = mat4_rotation_between(up, blended)
                pivot = np.array([tx, ty, tz])
                p.transform = mat4_translate(*pivot) @ rot_m @ mat4_translate(*(-pivot)) @ p.transform
            if self.terrain_part_name:
                p.allow_overlap_with.add(self.terrain_part_name)
                self.parts[self.terrain_part_name].allow_overlap_with.add(p.name)
            return p

        if target is None:
            p.translate(tx - float(c[0]), -float(bmin[1]) - float(sink), tz - float(c[2]))
            return p

        t_part = self._resolve_part(target)
        tbmin, tbmax = t_part.world_bounds()
        tc = (tbmin + tbmax) * 0.5
        tx = float(tc[0]) if x is None else float(x)
        tz = float(tc[2]) if z is None else float(z)
        ty = float(tbmax[1]) - float(sink)
        p.translate(tx - float(c[0]), ty - float(bmin[1]), tz - float(c[2]))
        p.parent = t_part.name
        if sink > 1e-6:
            p.allow_overlap_with.add(t_part.name)
            t_part.allow_overlap_with.add(p.name)
        return p

    def align(
        self,
        part: Part | str,
        target: Part | str,
        axis: str = "y",
        mode: str = "center",
        gap: float = 0.0,
    ) -> Part:
        """Align `part` relative to `target` along axis (`x`, `y`, `z`).

        `mode`: `"center"` | `"flush_min"` | `"flush_max"` | `"above"` (part.min = target.max + gap) | `"below"` (part.max = target.min - gap)
        """
        ax = {"x": 0, "y": 1, "z": 2}[axis.lower()]
        p = self._resolve_part(part)
        t = self._resolve_part(target)
        pmin, pmax = p.world_bounds()
        tmin, tmax = t.world_bounds()

        if mode == "center":
            delta = 0.5 * (tmin[ax] + tmax[ax]) - 0.5 * (pmin[ax] + pmax[ax])
        elif mode == "flush_min":
            delta = tmin[ax] - pmin[ax] + gap
        elif mode == "flush_max":
            delta = tmax[ax] - pmax[ax] - gap
        elif mode == "above":
            delta = tmax[ax] - pmin[ax] + gap
        elif mode == "below":
            delta = tmin[ax] - pmax[ax] - gap
        else:
            raise ValueError(f"Unknown align mode '{mode}'")

        shift = [0.0, 0.0, 0.0]
        shift[ax] = float(delta)
        p.translate(*shift)
        return p

    def mirror_part(self, source: Part | str, new_name: str, axis: str = "x") -> Part:
        """Create a mirrored twin of `source` across the origin plane (`x`, `y`, or `z`)."""
        src = self._resolve_part(source)
        wm = src.world_mesh().mirror(axis=axis)
        return self.add(
            new_name,
            wm,
            material=src.material,
            parent=src.parent,
            tags=src.tags,
            allow_overlap_with=src.allow_overlap_with,
        )

    def radial_array(
        self,
        source: Part | str,
        prefix: str,
        count: int,
        axis: str = "y",
        center: Vec3Like = (0.0, 0.0, 0.0),
        include_source: bool = False,
    ) -> list[Part]:
        """Clone `source` around an axis N times."""
        src = self._resolve_part(source)
        c = as_vec3(center)
        ax_vec = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis.lower()]
        created: list[Part] = []
        start_i = 0 if include_source else 1
        for i in range(start_i, int(count)):
            ang = 360.0 * (i / int(count))
            rot = mat4_translate(*c) @ mat4_rotate_axis_angle(ax_vec, ang) @ mat4_translate(*(-c))
            p = Part(
                name=self._claim(f"{prefix}_{i}"),
                mesh=src.mesh.copy(),
                material=src.material,
                transform=rot @ src.transform,
                parent=src.parent,
                tags=set(src.tags),
                allow_overlap_with=set(src.allow_overlap_with),
            )
            self.parts[p.name] = p
            created.append(p)
        return created

    def curve_array(
        self,
        template_mesh: MeshData,
        material: Material,
        prefix: str,
        curve: Curve3D,
        count: int,
        align: bool = True,
        allow_overlap_with: Iterable[str] = (),
    ) -> list[Part]:
        """Place `count` copies of `template_mesh` evenly along a 3D curve (rivets, fence posts, grommets, lanterns)."""
        frames = curve.sample_frames(max(int(count), 2))
        created: list[Part] = []
        for i, fr in enumerate(frames):
            p = Part(
                name=self._claim(f"{prefix}_{i}"),
                mesh=template_mesh.copy(),
                material=material,
                allow_overlap_with=set(allow_overlap_with),
            )
            if align:
                p.transform = mat4_from_frame(fr.origin, fr.normal, fr.tangent, fr.binormal)
            else:
                p.transform = mat4_translate(*fr.origin)
            self.parts[p.name] = p
            created.append(p)
        return created

    def ground_all(self, y: float = 0.0) -> Scene:
        """Shift the entire scene (parts, instances, and terrain heights) so its lowest vertex rests cleanly at `y`."""
        bmin, _ = self.bounds()
        dy = float(y) - float(bmin[1])
        if abs(dy) < 1e-9:
            return self
        shift = mat4_translate(0.0, dy, 0.0)
        for p in self.parts.values():
            p.transform = shift @ p.transform
        for grp in self.instances.values():
            grp.transforms = [shift @ t for t in grp.transforms]
        if self.terrain is not None and self.terrain_part_name in self.parts:
            self.terrain.heights = self.terrain.heights + dy  # seat_on and elevation_at read these
            if self.terrain.water_level is not None:
                self.terrain.water_level += dy
        self.moving = {k: (pats, at if isinstance(at, str) else (at[0], at[1] + dy, at[2])) for k, (pats, at) in self.moving.items()}
        return self

    def allow_overlap(self, part_a: Part | str, part_b: Part | str) -> None:
        a = self._resolve_part(part_a)
        b = self._resolve_part(part_b)
        a.allow_overlap_with.add(b.name)
        b.allow_overlap_with.add(a.name)

    def movable(self, name: str, patterns: Sequence[str] | str, pivot: str | Vec3Like) -> None:
        """Keep parts together as their own node in the shipped GLB, so a game can turn or slide them.

        `pivot` is the part they turn about (its centre is used) or a world position.
        """
        pats = (patterns,) if isinstance(patterns, str) else tuple(patterns)
        if missing := [p for p in pats if not any(self.match_names(p))]:
            raise KeyError(f"movable('{name}'): nothing is named {missing}. Add the parts first.")
        self.moving[str(name)] = (pats, self._resolve_part(pivot).name if isinstance(pivot, str) else tuple(map(float, as_vec3(pivot))))

    def pivot_point(self, pivot: str | Vec3Like) -> np.ndarray:
        return self._resolve_part(pivot).center if isinstance(pivot, str) else as_vec3(pivot)

    # --- Scene Bounds & Token-Minimal Spatial Queries ---
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        mins: list[np.ndarray] = []
        maxs: list[np.ndarray] = []
        for p in self.parts.values():
            if p.mesh.triangle_count > 0:
                b0, b1 = p.world_bounds()
                mins.append(b0)
                maxs.append(b1)
        for grp in self.instances.values():
            if not grp.transforms or not grp.pieces:
                continue
            transforms = np.asarray(grp.transforms)
            # Sample corners of each template piece transformed by instance matrices
            for pc in grp.pieces:
                if pc.mesh.triangle_count == 0:
                    continue
                pb0, pb1 = pc.mesh.bounds
                corners = np.array(
                    [
                        [x, y, z]
                        for x in (pb0[0], pb1[0])
                        for y in (pb0[1], pb1[1])
                        for z in (pb0[2], pb1[2])
                    ],
                    dtype=np.float64,
                )
                wc = corners @ transforms[:, :3, :3].transpose(0, 2, 1) + transforms[:, None, :3, 3]
                mins.append(wc.min(axis=(0, 1)))
                maxs.append(wc.max(axis=(0, 1)))
        if not mins:
            z = np.zeros(3, dtype=np.float64)
            return z, z.copy()
        return np.vstack(mins).min(axis=0), np.vstack(maxs).max(axis=0)

    def total_triangles(self) -> int:
        return sum(p.mesh.triangle_count for p in self.parts.values()) + sum(
            g.total_triangles for g in self.instances.values()
        )

    def materials(self) -> list[Material]:
        """Every material in the scene, one entry per part or instance piece."""
        return [p.material for p in self.parts.values()] + [pc.material for g in self.instances.values() for pc in g.pieces]

    def resolve_ref_point(self, ref: str) -> np.ndarray:
        """Resolve `'part_name'` (center) or `'part_name.socket_name'` to a 3D world point."""
        if "." in ref:
            pname, sname = ref.split(".", 1)
            return self._resolve_part(pname).world_socket(sname).origin
        return self._resolve_part(ref).center

    def measure(self, ref_a: str, ref_b: str) -> dict[str, Any]:
        """Exact Euclidean distance and delta between two parts or sockets (e.g. `'handle.bottom'`, `'head.top'`)."""
        pa = self.resolve_ref_point(ref_a)
        pb = self.resolve_ref_point(ref_b)
        d = pb - pa
        dist = float(np.linalg.norm(d))
        return {
            "a": ref_a,
            "b": ref_b,
            "distance_m": round(dist, 5),
            "delta_xyz": [round(float(x), 5) for x in d],
            "point_a": [round(float(x), 5) for x in pa],
            "point_b": [round(float(x), 5) for x in pb],
        }

    def query(self, part_name: str) -> dict[str, Any]:
        """Compact token-minimal diagnostic dict for one named part."""
        p = self._resolve_part(part_name)
        wm = p.world_mesh()
        bmin, bmax = wm.bounds
        sz = bmax - bmin
        return {
            "part": p.name,
            "material": p.material.name,
            "tris": wm.triangle_count,
            "watertight": wm.is_watertight,
            "size_whd_m": [round(float(sz[0]), 4), round(float(sz[1]), 4), round(float(sz[2]), 4)],
            "center_xyz": [round(float(x), 4) for x in wm.center_point],
            "bounds_min": [round(float(x), 4) for x in bmin],
            "bounds_max": [round(float(x), 4) for x in bmax],
            "parent": p.parent,
            "sockets": wm.list_sockets(),
            "tags": sorted(p.tags),
        }

    def summary(self, limit: int = 20) -> str:
        """Scene size on one line, then the `limit` heaviest parts in detail and the rest by name. `limit=0` gives the first line only."""
        bmin, bmax = self.bounds()
        sz = bmax - bmin
        lines = [
            f"SCENE '{self.name}' | parts={len(self.parts)} inst_groups={len(self.instances)} "
            f"tris={self.total_triangles():,} | dims={sz[0]:.3f}x{sz[1]:.3f}x{sz[2]:.3f}m (W×H×D) | min_y={bmin[1]:.4f}m"
        ]
        if limit <= 0:
            return lines[0]
        shown = {p.name for p in sorted(self.parts.values(), key=lambda p: -p.mesh.triangle_count)[:limit]}
        for p in self.parts.values():
            if p.name not in shown:
                continue
            pb0, pb1 = p.world_bounds()
            ps = pb1 - pb0
            lines.append(
                f"  - {p.name:<22} mat={p.material.name:<16} tris={p.mesh.triangle_count:>6} "
                f"size=({ps[0]:.3f},{ps[1]:.3f},{ps[2]:.3f}) ctr=({(pb0[0]+pb1[0])*0.5:.3f},{(pb0[1]+pb1[1])*0.5:.3f},{(pb0[2]+pb1[2])*0.5:.3f})"
            )
        if rest := [n for n in self.parts if n not in shown]:
            lines.append(f"  + {len(rest)} smaller parts: {', '.join(rest)}")
        for g in self.instances.values():
            lines.append(
                f"  * [INST] {g.name:<17} count={g.instance_count:<4} tris/inst={g.triangles_per_instance:<5} total_tris={g.total_triangles:,}"
            )
        return "\n".join(lines)

    # --- Deep Programmatic Inspection (Wildcards, Isolation, Regions, Instances, Raycast Sightlines) ---
    def match_names(self, patterns: Sequence[str] | str) -> tuple[list[str], list[str]]:
        """Match part names and instance group names using glob wildcards (e.g. 'roof_*', 'cottage_west_*')."""
        import fnmatch

        pats = [patterns] if isinstance(patterns, str) else list(patterns)
        p_hits = [n for n in self.parts if any(fnmatch.fnmatch(n, pat) for pat in pats)]
        i_hits = [n for n in self.instances if any(fnmatch.fnmatch(n, pat) for pat in pats)]
        return p_hits, i_hits

    def isolated_scene(self, target: str | Sequence[str], center_origin: bool = True) -> Scene:
        """Extract a single Part, wildcard group of Parts, or ONE canonical InstanceGroup template into a clean solo Scene!"""
        sub = Scene(f"isolate:{target if isinstance(target, str) else '+'.join(target)}")
        if isinstance(target, str) and target in self.instances:
            grp = self.instances[target]
            for k, pc in enumerate(grp.pieces):
                name = f"{grp.name}_{pc.suffix}"
                sub.add(name if name not in sub.parts else f"{name}_{k}", pc.mesh, material=pc.material)
            if center_origin:
                b0, b1 = sub.bounds()
                c = (b0 + b1) * 0.5
                shift = mat4_translate(-c[0], -b0[1], -c[2])
                for p in sub.parts.values():
                    p.transform = shift @ p.transform
            return sub

        p_hits, i_hits = self.match_names(target)
        for pn in p_hits:
            p = self.parts[pn]
            sub.parts[pn] = Part(
                name=p.name,
                mesh=p.mesh.copy(),
                material=p.material,
                transform=p.transform.copy(),
                parent=p.parent,
                tags=set(p.tags),
                allow_overlap_with=set(p.allow_overlap_with),
            )
        for iname in i_hits:
            grp = self.instances[iname]
            if not p_hits:
                for k, pc in enumerate(grp.pieces):
                    name = f"{grp.name}_{pc.suffix}"
                    sub.add(name if name not in sub.parts else f"{name}_{k}", pc.mesh, material=pc.material)
            else:
                sub.instances[iname] = grp
        if not sub.parts and not sub.instances:
            avail = sorted(list(self.parts.keys()) + list(self.instances.keys()))
            raise KeyError(f"No part or instance group matched '{target}'. Available: {avail[:20]}")
        if center_origin and len(sub.instances) == 0:
            b0, b1 = sub.bounds()
            c = (b0 + b1) * 0.5
            shift = mat4_translate(-c[0], -b0[1], -c[2])
            for p in sub.parts.values():
                p.transform = shift @ p.transform
        return sub

    def inspect_instances(self, group_name: str) -> dict[str, Any]:
        """Detailed programmatic inspection of an InstanceGroup (template size, elevations, terrain clearance, spacing)."""
        if group_name not in self.instances:
            raise KeyError(f"Unknown instance group '{group_name}'. Available: {sorted(self.instances.keys())}")
        grp = self.instances[group_name]
        tb0, tb1 = grp.template_bounds()
        tsz = tb1 - tb0
        origins = np.array([m[:3, 3] for m in grp.transforms], dtype=np.float64) if grp.transforms else np.zeros((0, 3))
        info: dict[str, Any] = {
            "group": grp.name,
            "count": grp.instance_count,
            "pieces": [f"{pc.suffix} ({pc.material.name}, {pc.mesh.triangle_count} tris)" for pc in grp.pieces],
            "tris_per_instance": grp.triangles_per_instance,
            "total_tris": grp.total_triangles,
            "has_per_instance_colors": grp.colors is not None,
            "template_size_whd_m": [round(float(x), 4) for x in tsz],
        }
        if len(origins) > 0:
            info["world_min_xyz"] = [round(float(x), 3) for x in origins.min(axis=0)]
            info["world_max_xyz"] = [round(float(x), 3) for x in origins.max(axis=0)]
            if len(origins) >= 2:
                nn = nearest(origins, origins, skip_self=True)
                info["nearest_neighbor_m"] = {
                    "min": round(float(nn.min()), 3),
                    "median": round(float(np.median(nn)), 3),
                    "max": round(float(nn.max()), 3),
                }
            if self.terrain is not None:
                clearances = [float(o[1] - self.terrain.elevation_at(o[0], o[2])) for o in origins]
                info["terrain_clearance_m"] = {
                    "min": round(min(clearances), 3),
                    "max": round(max(clearances), 3),
                }
        return info

    def inspect_region(self, center: Vec3Like, radius: float) -> dict[str, Any]:
        """List all Parts and InstanceGroup counts intersecting a 3D sphere around `center`."""
        c = as_vec3(center)
        r = float(radius)
        hit_parts = []
        for name, p in self.parts.items():
            b0, b1 = p.world_bounds()
            closest = np.clip(c, b0, b1)
            dist = float(np.linalg.norm(c - closest))
            if dist <= r:
                hit_parts.append({"part": name, "dist_m": round(dist, 3), "mat": p.material.name, "tris": p.mesh.triangle_count})
        hit_inst = {}
        for gname, grp in self.instances.items():
            if not grp.transforms:
                continue
            origins = np.array([m[:3, 3] for m in grp.transforms], dtype=np.float64)
            cnt = int(np.sum(np.linalg.norm(origins - c[None, :], axis=1) <= r))
            if cnt > 0:
                hit_inst[gname] = cnt
        return {
            "center": [round(float(x), 3) for x in c],
            "radius_m": round(r, 3),
            "parts": hit_parts,
            "instances_in_region": hit_inst,
        }

    def raycast(
        self,
        origin: Vec3Like,
        direction: Vec3Like,
        max_dist: float = 1000.0,
        ignore: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Exact ray-mesh intersection against all parts and instances (sightlines, occlusion). An instance hit also gives its number."""
        o = as_vec3(origin)
        d = normalize(as_vec3(direction))
        ign_parts, ign_groups = self.match_names(ignore) if ignore else ([], [])
        ign_set = {*ign_parts, *ign_groups}

        best_t = float(max_dist)
        best_hit: dict[str, Any] | None = None

        def first_hit(mesh: MeshData, start: np.ndarray, way: np.ndarray) -> float:
            """Distance along the ray to the nearest triangle closer than `best_t`, else inf (Möller-Trumbore)."""
            tri = mesh.vertices[mesh.faces]
            v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
            h = np.cross(way[None, :], e2)
            a = np.einsum("ij,ij->i", e1, h)
            size = np.linalg.norm(e1, axis=1) * np.linalg.norm(h, axis=1)
            keep = np.abs(a) > 1e-9 * size  # relative, so millimetre parts are hit too
            f = 1.0 / np.where(keep, a, np.inf)
            s = start[None, :] - v0
            u = f * np.einsum("ij,ij->i", s, h)
            q = np.cross(s, e1)
            v = f * (q @ way)
            t = f * np.einsum("ij,ij->i", e2, q)
            hit = t[keep & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 1e-5) & (t < best_t)]
            return float(hit.min()) if len(hit) else float("inf")

        def enter(b0: np.ndarray, b1: np.ndarray, starts: np.ndarray, ways: np.ndarray) -> np.ndarray:
            """Where each ray enters the box, inf when it misses."""
            safe = np.where(np.abs(ways) > 1e-12, ways, 1e-12)
            t1, t2 = (b0 - starts) / safe, (b1 - starts) / safe
            near, far = np.minimum(t1, t2).max(axis=-1), np.maximum(t1, t2).min(axis=-1)
            pad = 1e-9 + 1e-9 * np.abs(far)
            return np.where((far >= 0.0) & (near <= far + pad), near, np.inf)

        def record(name: str, t: float, **extra: Any) -> None:
            nonlocal best_t, best_hit
            if t < best_t:
                best_t = t
                best_hit = {"hit": True, "part": name, "distance_m": round(t, 4), "point": [round(float(x), 4) for x in o + d * t], **extra}

        for name, p in self.parts.items():
            if name in ign_set or p.mesh.triangle_count == 0:
                continue
            wm = p.world_mesh()
            if enter(*wm.bounds, o, d) < best_t:
                record(name, first_hit(wm, o, d))

        for name, grp in self.instances.items():
            if name in ign_set or not grp.transforms:
                continue
            m = np.asarray(grp.transforms, dtype=np.float64)
            sound = np.nonzero(np.abs(np.linalg.det(m[:, :3, :3])) > 0.0)[0]
            back = np.linalg.inv(m[sound])  # the ray in each copy's own space; distances stay the same
            starts, ways = back[:, :3, :3] @ o + back[:, :3, 3], back[:, :3, :3] @ d
            for pc in grp.pieces:
                if pc.mesh.triangle_count == 0:
                    continue
                near = enter(*pc.mesh.bounds, starts, ways)
                for k in np.argsort(near).tolist():
                    if near[k] >= best_t:
                        break
                    record(name, first_hit(pc.mesh, starts[k], ways[k]), instance=int(sound[k]))

        if best_hit is None:
            return {"hit": False, "part": None, "distance_m": None, "point": None}
        return best_hit

    # --- High-Level Convenience Hooks ---
    def audit(self, **kwargs: Any):
        from .audit import audit_scene

        return audit_scene(self, **kwargs)

    def critique(self, waive: dict[str, str] | None = None):
        """Score craftsmanship out of 100 (edges, facets, detail tiers, materials, texture scale)."""
        from .critique import critique_scene

        return critique_scene(self, waive)

    def export(self, path: str | Path, texture_limit: int | None = None, merge: bool = False) -> Path:
        from ..io.exporter import export_scene

        return export_scene(self, path, texture_limit, merge)

    def render(self, path: str | Path, **kwargs: Any) -> Path:
        from ..render.sheets import render_sheet

        return render_sheet(self, path, **kwargs)

    def photo(self, path: str | Path, **kwargs: Any) -> Path:
        """Path-trace a finished image: `scene.photo("hero.png", lighting="studio_dark", view="low")`."""
        from ..render.pathtracer import render_photo

        return render_photo(self, path, **kwargs)

    def render_camera(self, path: str | Path, eye: Vec3Like, target: Vec3Like, **kwargs: Any) -> Path:
        from ..render.sheets import render_camera_shot

        return render_camera_shot(self, path, eye=eye, target=target, **kwargs)

    def render_tour(self, path: str | Path, shots: Sequence[dict[str, Any]], **kwargs: Any) -> Path:
        from ..render.sheets import render_tour_sheet

        return render_tour_sheet(self, path, shots=shots, **kwargs)
