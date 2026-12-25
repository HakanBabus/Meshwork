"""Collision shapes for game engines, and the warning about sweeps that fold over themselves."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from meshwork import Curve3D, MeshData, Profile2D, Scene, box, collision_scene, cylinder, mat4_translate, mat_paint, sphere, sweep
from meshwork.io.collision import MAX_TRIANGLES
from meshwork.mcp_server import _run

GREY = mat_paint("grey", (0.5, 0.5, 0.5))


def _covers(shapes: Scene, point) -> bool:
    for part in shapes.parts.values():
        v = part.mesh.vertices + np.asarray(part.transform)[:3, 3]
        tri = v[part.mesh.faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        if (np.einsum("ij,ij->i", normal, np.asarray(point) - tri[:, 0]) <= 1e-9).all():
            return True
    return False


def _table() -> Scene:
    s = Scene("table")
    legs = MeshData.combine([box(0.06, 0.7, 0.06, bevel=0.004).translate(x, 0.35, z) for x in (-0.5, 0.5) for z in (-0.3, 0.3)])
    s.add("legs", legs, GREY)
    s.add("top", box(1.2, 0.05, 0.8, bevel=0.005), GREY, pos=(0, 0.72, 0))
    s.add("screw", cylinder(0.004, 0.01), GREY, pos=(0, 0.75, 0))
    return s


def test_a_table_keeps_the_room_under_it_free():
    shapes = collision_scene(_table())
    assert len(shapes.parts) == 5  # four legs from one mesh and the top; the screw is too small to matter
    assert _covers(shapes, (0.5, 0.3, 0.3)) and _covers(shapes, (0, 0.72, 0))
    assert not _covers(shapes, (0, 0.3, 0))
    assert all(name.endswith("-convcolonly") for name in shapes.parts)


def test_shapes_are_convex_light_and_capped():
    s = _table()
    s.add("ball", sphere(0.3, 5), GREY, pos=(0, 1.04, 0))
    s.add_instances("posts", [("post", cylinder(0.05, 0.5), GREY)], [mat4_translate(2 + 0.4 * i, 0.25, 0) for i in range(30)])
    shapes = collision_scene(s, max_hulls=6)
    assert len(shapes.parts) <= 6
    for part in shapes.parts.values():
        mesh = part.mesh
        assert mesh.triangle_count <= MAX_TRIANGLES and mesh.topology_stats()["open_edges"] == 0 and mesh.signed_volume > 0
        tri = mesh.vertices[mesh.faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        assert (np.einsum("ij,kj->ik", normal, mesh.vertices) - np.einsum("ij,ij->i", normal, tri[:, 0])[:, None]).max() < 1e-4
    with pytest.raises(ValueError, match="max_hulls"):
        collision_scene(s, max_hulls=0)


def test_moving_groups_get_their_own_shapes_about_their_pivot():
    s = _table()
    s.add("door", box(0.4, 0.4, 0.02, bevel=0.002), GREY, pos=(0.2, 0.3, 0.31))
    s.movable("door", "door", pivot=(0.0, 0.3, 0.31))
    shapes = collision_scene(s, max_hulls=1)  # a moving group is never joined with the body
    door = shapes.parts["door_01-convcolonly"]
    assert np.allclose(np.asarray(door.transform)[:3, 3], (0.0, 0.3, 0.31))
    assert door.mesh.vertices[:, 0].min() == pytest.approx(0.0, abs=1e-3)


def test_collision_of_a_flat_or_empty_scene_is_empty():
    assert not collision_scene(Scene("empty")).parts


def test_sweep_warns_when_a_bend_is_tighter_than_the_profile():
    with pytest.warns(UserWarning, match="folds over itself"):
        sweep(Profile2D.circle(0.08), Curve3D.arc(0.05, 0, 180))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sweep(Profile2D.circle(0.03), Curve3D.arc(0.05, 0, 180))
        sweep(Profile2D.circle(0.05), Curve3D.polyline([(0, 0, 0), (1, 0, 0), (1, 1, 0)]))
        sweep(Profile2D.circle(0.02), Curve3D.circle(0.2), twist_deg=0.0)


def test_mcp_passes_modelling_warnings_on():
    import asyncio

    from meshwork.mcp_server import _MANAGER

    code = "scene.add('bend', sweep(Profile2D.circle(0.08), Curve3D.arc(0.05, 0, 180)))"
    assert "NOTE: line 1: This sweep folds" in asyncio.run(_run(_MANAGER.run_code, code, session="fold"))
