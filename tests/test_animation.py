"""Keyframes, paths, bones that bend a part, and the one-line exploded view."""

from __future__ import annotations

import numpy as np
import pytest
from test_motion import _play, _read, _values

from meshwork import Curve3D, Scene, box, mat4_trs, mat_metal, mat_paint, sphere, tube_along_curve
from meshwork.core.math3d import mat4_rotate_axis_angle, mat4_rotate_x, mat4_rotate_y
from meshwork.io.exporter import simplify_scene
from meshwork.render.context import supports_path_tracing
from meshwork.scene.motion import skin_weights


def _cube() -> Scene:
    s = Scene("one")
    s.add("cube", box(0.2, 0.2, 0.2, bevel=0.01), mat_paint("a", (0.5, 0.5, 0.5)), pos=(0, 0.1, 0))
    s.movable("cube", "cube", pivot="cube")
    return s


def _stalk(sides: int = 24) -> Scene:
    s = Scene("stalk")
    s.add("base", box(0.5, 0.06, 0.5, bevel=0.015), mat_metal("steel"), pos=(0, 0.03, 0))
    s.add("stem", tube_along_curve(Curve3D.line((0, 0, 0), (0, 0.8, 0), samples=50), radius=0.045, radius_end=0.02, segments=sides), mat_paint("green", (0.2, 0.6, 0.25)), pos=(0, 0.05, 0))
    s.add("bud", sphere(0.06), mat_paint("red", (0.8, 0.1, 0.1)), pos=(0, 0.88, 0))
    joints = s.bones("bone", [(0, 0.06 + 0.2 * i, 0) for i in range(5)])
    s.skin("stem", "bone_*")
    s.movable("bud", "bud", pivot=(0, 0.86, 0), parent=joints[-1])
    for i, joint in enumerate(joints[1:]):
        s.animate(joint, "bow", turn=("z", -30), start=0.1 * i)
    return s


def test_keyframes_pass_through_every_pose():
    s = _cube()
    s.keyframes("cube", "dance", [(0, {}), (0.5, {"turn": ("y", 270), "slide": (0, 0.2, 0)}), (1.0, {"turn": ("x", 40), "scale": 1.5}), (1.4, {})])
    assert s.clips() == {"dance": 1.4}

    def pose(t):
        return s.pose_matrices({"dance": t})["cube"]

    at = s.pivot_point("cube")
    assert np.allclose(pose(0.0), np.eye(4)) and np.allclose(pose(1.4), np.eye(4)) and np.allclose(pose(9.0), np.eye(4))
    assert np.allclose(pose(0.5)[:3, :3], mat4_rotate_y(270)[:3, :3])
    assert np.allclose((pose(0.5) @ [*at, 1])[:3], at + [0, 0.2, 0])
    assert np.allclose(pose(1.0)[:3, :3], 1.5 * mat4_rotate_x(40)[:3, :3])
    assert np.allclose(pose(0.25)[:3, :3], mat4_rotate_y(135)[:3, :3])  # all the way round, not the short way


def test_keyframes_in_the_file(tmp_path):
    s = _cube()
    s.keyframes("cube", "dance", [(0.2, {"scale": 0.5}), (0.7, {"turn": ("y", 270)}), (1.0, {"turn": ((1, 1, 0), 60), "slide": (1, 0, 0)})])
    tree, blob = _read(s.export(tmp_path / "a.glb"))
    back = np.eye(4)
    back[:3, 3] = -s.pivot_point("cube")
    for t in (0.0, 0.2, 0.45, 0.7, 0.9, 1.0):
        assert np.allclose(_play(tree, blob, "dance", t)["cube"] @ back, s.pose_matrices({"dance": t})["cube"], atol=6e-3), t  # 30 keys a second


def test_a_path_is_followed_facing_ahead():
    s = _cube()
    ring = Curve3D.circle(2.0, plane="xz")
    s.follow_path("cube", "drive", ring, seconds=4.0, front=(0, 0, 1), ease="even")
    centre, pts = s.pivot_point("cube"), np.asarray(ring.points)
    places = []
    for t in np.linspace(0.3, 3.7, 9):
        m = s.pose_matrices({"drive": t})["cube"]
        here = (m @ [*centre, 1])[:3]
        assert np.linalg.norm(here) == pytest.approx(2.0, abs=0.01)
        soon = (s.pose_matrices({"drive": t + 0.02})["cube"] @ [*centre, 1])[:3]
        way = (soon - here) / np.linalg.norm(soon - here)
        assert way @ (m[:3, :3] @ [0, 0, 1]) > 0.99
        places.append(here)
    assert np.linalg.norm(places[0] - pts[0]) > 0.3
    s.follow_path("cube", "glide", ring, front=None)
    assert np.allclose(s.pose_matrices({"glide": 1.0})["cube"][:3, :3], np.eye(3))


def test_skin_weights():
    line = np.column_stack([np.zeros(101), np.linspace(0, 1, 101), np.zeros(101)])
    pivots = {f"b{i}": np.array([0.0, 0.2 * i, 0.0]) for i in range(5)}
    parents = {"b0": None, **{f"b{i}": f"b{i - 1}" for i in range(1, 5)}}
    w = skin_weights(line, pivots, parents, 1.0)
    assert np.allclose(w.sum(axis=1), 1.0) and (np.count_nonzero(w, axis=1) <= 4).all()
    assert np.array_equal(w[[10, 30, 50, 70, 90]].argmax(axis=1), np.arange(5))
    assert w[20, 0] == pytest.approx(w[20, 1], abs=1e-6)  # halfway at a joint
    assert np.abs(np.diff(w, axis=0)).max() < 0.2  # no jumps
    many = {f"b{i}": np.array([np.cos(i), 0.0, np.sin(i)]) for i in range(9)}  # all equally near
    w = skin_weights(np.zeros((3, 3)), many, dict.fromkeys(many), 1.0)
    assert (np.count_nonzero(w, axis=1) == 4).all() and np.allclose(w.sum(axis=1), 1.0)


def test_bending_keeps_the_part_whole_and_attached():
    s = _stalk()
    assert s.audit().passed
    posed = s.posed("bow", 1.3)
    stem = posed.parts["stem"].world_mesh()
    assert stem.topology_stats()["watertight"] and stem.signed_volume == pytest.approx(s.parts["stem"].world_mesh().signed_volume, rel=0.06)
    assert np.linalg.norm(stem.vertices - posed.parts["bud"].center, axis=1).min() < 0.07
    assert posed.parts["bud"].center[0] > 0.4
    assert stem.bounds[0][1] == pytest.approx(0.05, abs=1e-3)  # the foot stays


def test_a_whole_turn_of_all_joints_is_a_rigid_turn():
    s = _stalk()
    s.animate("bone_0", "lean", turn=("z", 40))
    pose = s.pose_matrices({"lean": 1.0})
    want = s.parts["stem"].world_mesh().transform(pose["bone_0"]).vertices
    assert np.allclose(s.bent_mesh("stem", pose).vertices, want)


@pytest.mark.parametrize("merge", [False, True])
def test_the_file_bends_like_the_scene(tmp_path, merge):
    s = _stalk()
    s.parts["stem"].transform = s.parts["stem"].transform @ mat4_trs((0, 0, 0), (0, 25, 0), (1.0, 1.0, 1.3))
    tree, blob = _read(s.export(tmp_path / "a.glb", merge=merge))
    skin = tree["skins"][0]
    acc = tree["accessors"][skin["inverseBindMatrices"]]
    back = np.frombuffer(blob, "<f4", acc["count"] * 16, tree["bufferViews"][acc["bufferView"]]["byteOffset"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    names = [tree["nodes"][j]["name"] for j in skin["joints"]]
    attributes = tree["meshes"][next(n for n in tree["nodes"] if "skin" in n)["mesh"]]["primitives"][0]["attributes"]
    points, pull = _values(tree, blob, attributes["POSITION"]), _values(tree, blob, attributes["WEIGHTS_0"])
    acc = tree["accessors"][attributes["JOINTS_0"]]
    joints = np.frombuffer(blob, "<u2", acc["count"] * 4, tree["bufferViews"][acc["bufferView"]]["byteOffset"]).reshape(-1, 4)
    assert np.allclose(pull.sum(axis=1), 1.0, atol=1e-6)
    for t in (0.0, 0.7, 1.3):
        world = _play(tree, blob, "bow", t)
        mats = np.stack([world[n] @ b for n, b in zip(names, back)])[joints]
        got = np.einsum("vk,vkab,vb->va", pull, mats[:, :, :3], np.column_stack([points, np.ones(len(points))]))
        want = s.bent_mesh("stem", s.pose_matrices({"bow": t})).vertices
        assert np.abs(got.min(axis=0) - want.min(axis=0)).max() < 1e-3 and np.abs(got.max(axis=0) - want.max(axis=0)).max() < 1e-3


def test_lods_still_bend(tmp_path):
    slim = simplify_scene(_stalk(48), 0.4)
    tree, _ = _read(slim.export(tmp_path / "lod.glb", merge=True))
    assert len(tree["skins"]) == 1 and tree["animations"][0]["name"] == "bow"


def test_film_bends_like_a_rebuilt_scene():
    if not supports_path_tracing():
        pytest.skip("needs OpenGL 4.3")
    from meshwork.render.pathtracer import get_tracer

    s = _stalk()
    cam = {"eye": (0, 0.6, 2.6), "target": (0.2, 0.45, 0), "fov": 28}
    first, last = (s.moved_by(s.pose_matrices({"bow": t})) for t in (0.4, 1.3))
    tracer = get_tracer()
    rebuilt = np.asarray(tracer.render(s.placed(last), [cam], (200, 180), 16, "studio", ground=False)[0]).astype(int)
    before, film = (np.asarray(p).astype(int) for p in tracer.stream(s, [{"at": lambda u: (cam, first)}, {"at": lambda u: (cam, last)}], (200, 180), 16, "studio", ground=False))
    assert abs(rebuilt - film).mean() < 0.6 < 1.5 < abs(rebuilt - before).mean()


def test_a_hand_on_a_bending_arm_is_not_called_loose():
    s = _stalk()
    s.animate("bud", "nod", turn=("z", 20), back=True)
    assert s.audit().passed
    s.animate("bud", "drop", slide=(0.4, 0, 0))
    assert [i.code for i in s.audit().issues] == ["MOTION_LOOSE"]


def test_assemble_brings_everything_home():
    s = Scene("kit")
    steel = mat_metal("steel")
    s.add("ground", box(2, 0.02, 2, bevel=0.005), steel, pos=(0, -0.01, 0), tags={"ground"})
    for i in range(5):
        s.add(f"block_{i}", box(0.2, 0.1, 0.2, bevel=0.01), steel, pos=(0, 0.05 + 0.1 * i, 0))
    s.add_instances("bolts", [("head", sphere(0.012), steel)], [mat4_trs((x, 0.5, 0), (0, 0, 0), 1.0) for x in (-0.05, 0.05)])
    s.movable("lid", ["block_4", "bolts"], pivot="block_4")
    s.assemble(seconds=2.0)
    assert set(s.clips()) == {"assemble"} and s.clips()["assemble"] == pytest.approx(2.0)
    assert "ground" not in s.moving and "bolts" not in s.moving
    away, home = s.posed("assemble", 0.0), s.posed("assemble", 2.0)
    for name in ("block_0", "block_2", "block_4"):
        assert np.linalg.norm(away.parts[name].center - s.parts[name].center) > 0.1
        assert away.parts[name].world_bounds()[0][1] >= s.parts[name].world_bounds()[0][1]
        assert np.allclose(home.parts[name].center, s.parts[name].center)
    assert s.audit().passed


@pytest.mark.parametrize(
    ("call", "says"),
    [
        (lambda s: s.keyframes("cube", "a", [(0, {})]), "at least two keys"),
        (lambda s: s.keyframes("cube", "a", [(0, {}), (0, {})]), "rising"),
        (lambda s: s.keyframes("cube", "a", [(0, {}), (1, {"spin": 3})]), "turn, slide, or scale"),
        (lambda s: s.keyframes("cube", "a", [(0, {}), (1, {"turn": 90})]), "axis, degrees"),
        (lambda s: s.keyframes("lid", "a", [(0, {}), (1, {})]), "no such moving group"),
        (lambda s: s.follow_path("cube", "a", Curve3D.line((0, 0, 0), (0, 0, 0))), "no length"),
        (lambda s: s.bones("tail", [(0, 0, 0)]), "two points"),
        (lambda s: s.bones("tail", [(0, 0, 0), (0, 1, 0)], parent="cat"), "not a moving group"),
        (lambda s: s.skin("cube", "tail_*"), "no joints match"),
        (lambda s: s.skin("ball", "cube"), "Unknown part"),
    ],
)
def test_wrong_calls_are_refused_with_a_reason(call, says):
    with pytest.raises((KeyError, ValueError), match=says):
        call(_cube())


def test_unlike_axes_blend_the_short_way():
    s = _cube()
    s.keyframes("cube", "a", [(0, {"turn": ("x", 90)}), (1, {"turn": ("y", 90)})], ease="even")
    m = s.pose_matrices({"a": 0.5})["cube"][:3, :3]
    a, b = mat4_rotate_axis_angle((1, 0, 0), 90)[:3, :3], mat4_rotate_axis_angle((0, 1, 0), 90)[:3, :3]
    angle = lambda p, q: np.degrees(np.arccos((np.trace(p.T @ q) - 1) / 2))  # noqa: E731
    assert angle(a, m) == pytest.approx(angle(m, b)) == pytest.approx(angle(a, b) / 2)
