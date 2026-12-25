"""Simple convex collision shapes for game engines, made from the parts of a scene."""

from __future__ import annotations

import manifold3d as m3d
import numpy as np

from ..core.math3d import mat4_translate
from ..core.mesh import MeshData
from ..materials.pbr import mat_solid
from ..scene.scene import Scene

MAX_TRIANGLES = 128  # per shape. Unity accepts at most 255 in a convex collider
MAX_PIECES = 96  # shapes looked at before joining
SUFFIX = "-convcolonly"  # Godot turns nodes with this name into convex collision shapes


def _hull(points: np.ndarray) -> m3d.Manifold:
    return m3d.Manifold.hull_points(np.ascontiguousarray(points, dtype=np.float32))


def _corners(solid: m3d.Manifold) -> np.ndarray:
    return np.asarray(solid.to_mesh().vert_properties[:, :3], dtype=np.float64)


def _pieces(mesh: MeshData) -> list[np.ndarray]:
    """The separate bodies of one part, so that four legs in one mesh do not turn into a block."""
    from ..geometry.csg import _to_manifold

    try:
        return [_corners(body) for body in _to_manifold(mesh).decompose()]
    except (ValueError, RuntimeError):
        return [mesh.vertices]


def _light(hull: m3d.Manifold, span: float) -> m3d.Manifold:
    tol = 0.001 * span
    while hull.num_tri() > MAX_TRIANGLES:
        hull = _hull(_corners(hull.simplify(tol)))
        tol *= 1.5
    return hull


def collision_scene(scene: Scene, max_hulls: int = 32) -> Scene:
    """Up to `max_hulls` convex shapes that together cover the scene, as a scene you can export.

    Shapes that fit together well are joined, so most props need far fewer. Parts smaller than 4% of the model are left out.
    Moving groups from `scene.movable()` get shapes of their own with the same origin as their node.
    A single hollow or curved part, such as a bowl, is filled in: build it from several parts to keep the opening.
    """
    if max_hulls < 1:
        raise ValueError(f"max_hulls must be at least 1, got {max_hulls}")
    lo, hi = scene.bounds()
    span = float(np.linalg.norm(hi - lo))
    owner = scene.mover_of()

    found: list[tuple[float, str, m3d.Manifold]] = []

    def collect(name: str, meshes: list[MeshData], transforms: list[np.ndarray]) -> None:
        for body in (b for mesh in meshes if mesh.triangle_count for b in _pieces(mesh)):
            for m in transforms:
                points = body @ np.asarray(m)[:3, :3].T + np.asarray(m)[:3, 3]
                if np.linalg.norm(np.ptp(points, axis=0)) < 0.04 * span:
                    continue
                hull = _hull(points)
                if hull.num_tri() and hull.volume() > 1e-9 * span**3:
                    found.append((hull.volume(), owner.get(name, ""), hull))

    for name, part in scene.parts.items():
        collect(name, [part.mesh], [part.transform])
    for name, grp in scene.instances.items():
        collect(name, [pc.mesh for pc in grp.pieces], grp.transforms)
    found.sort(key=lambda item: -item[0])
    # Every moving group keeps at least its largest shape.
    kept = {label: next(i for i, f in enumerate(found) if f[1] == label) for label in {f[1] for f in found}}
    items = [f for i, f in enumerate(found) if i < MAX_PIECES or i in kept.values()]
    labels, hulls = [f[1] for f in items], [_light(f[2], span) for f in items]

    points, boxes = [_corners(h) for h in hulls], [np.array(h.bounding_box()).reshape(2, 3) for h in hulls]

    def waste(a: int, b: int) -> tuple[float, m3d.Manifold]:
        """Empty space that joining two shapes would fill."""
        joined = _hull(np.vstack([points[a], points[b]]))
        apart = (boxes[a][0] > boxes[b][1]).any() or (boxes[b][0] > boxes[a][1]).any()
        both = hulls[a].volume() + hulls[b].volume() if apart else (hulls[a] + hulls[b]).volume()
        return joined.volume() - both, joined

    whole = sum(h.volume() for h in hulls)
    pairs = {(a, b): waste(a, b) for a in range(len(hulls)) for b in range(a + 1, len(hulls)) if labels[a] == labels[b]}
    alive = set(range(len(hulls)))
    while pairs:
        (a, b), (cost, joined) = min(pairs.items(), key=lambda kv: kv[1][0])
        if len(alive) <= max_hulls and cost > 0.002 * whole:
            break
        hulls[a] = _light(joined, span)
        points[a], boxes[a] = _corners(hulls[a]), np.array(hulls[a].bounding_box()).reshape(2, 3)
        alive.discard(b)
        pairs = {k: v for k, v in pairs.items() if a not in k and b not in k}
        pairs.update({(min(a, c), max(a, c)): waste(a, c) for c in alive if c != a and labels[c] == labels[a]})

    out = Scene(f"{scene.name}_collision")
    grey = mat_solid("collision", (0.5, 0.5, 0.5))
    count: dict[str, int] = {}
    for i in sorted(alive):
        label = labels[i] or scene.name
        count[label] = count.get(label, 0) + 1
        origin = scene.pivot_point(scene.moving[labels[i]].pivot) if labels[i] else np.zeros(3)
        raw = hulls[i].to_mesh()
        mesh = MeshData(np.asarray(raw.vert_properties[:, :3], dtype=np.float64) - origin, np.asarray(raw.tri_verts, dtype=np.int32))
        name = f"{label}_{count[label]:02d}{SUFFIX}"
        out.add(name, mesh, grey)
        out.parts[name].transform = mat4_translate(*origin)
    return out
