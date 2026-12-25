"""Moving groups, animation clips in the GLB, and the check that plays them."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from meshwork import Scene, box, cylinder, mat4_trs, mat_metal, mat_paint, sphere
from meshwork.core.math3d import mat4_from_quat, mat4_rotate_x, mat4_rotate_y, mat4_scale, mat4_translate, quat_about, quat_multiply
from meshwork.io.exporter import simplify_scene
from meshwork.scene.motion import EASES, Move


def _cabinet() -> Scene:
    s, m = Scene("cabinet"), mat_paint("grey", (0.4, 0.4, 0.4))
    s.add("back", box(0.4, 0.6, 0.02, bevel=0.002), m, pos=(0, 0.3, -0.19))
    for i, x in enumerate((-0.19, 0.19)):
        s.add(f"side_{i}", box(0.02, 0.6, 0.4, bevel=0.002), m, pos=(x, 0.3, 0))
    for i, y in enumerate((0.01, 0.3, 0.59)):
        s.add(f"shelf_{i}", box(0.4, 0.02, 0.4, bevel=0.002), m, pos=(0, y, 0))
    s.add("hinge", cylinder(0.006, 0.5), mat_metal("steel"), pos=(-0.2, 0.3, 0.206))
    s.add("door", box(0.39, 0.27, 0.018, bevel=0.002), m, pos=(0, 0.45, 0.21))
    s.add("knob", sphere(0.012), mat_metal("steel"), pos=(0.15, 0.45, 0.225))
    s.add("drawer", box(0.355, 0.2, 0.35, bevel=0.002), m, pos=(0, 0.119, 0.02))
    s.movable("door", ["door", "knob"], pivot="hinge")
    s.movable("drawer", "drawer", pivot="drawer")
    return s


def _arm() -> Scene:
    s, m = Scene("arm"), mat_metal("steel")
    s.add("base", box(0.2, 0.1, 0.2, bevel=0.01), m, pos=(0, 0.05, 0))
    s.add("arm_upper", box(0.04, 0.4, 0.04, bevel=0.005), m, pos=(0, 0.28, 0))
    s.add("arm_fore", box(0.3, 0.04, 0.04, bevel=0.005), m, pos=(0.15, 0.47, 0))
    s.add_instances("arm_bolts", [("head", cylinder(0.006, 0.01), m)], [mat4_translate(x, 0.493, 0) for x in (0.1, 0.2)])
    s.movable("upper", "arm_*", pivot=(0, 0.1, 0))
    s.movable("fore", ["arm_fore", "arm_bolts"], pivot=(0, 0.47, 0), parent="upper")
    return s


def _read(path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20 : 20 + size]), data[28 + size :]


def _values(tree: dict, blob: bytes, index: int) -> np.ndarray:
    acc = tree["accessors"][index]
    width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[acc["type"]]
    start = tree["bufferViews"][acc["bufferView"]]["byteOffset"]
    return np.frombuffer(blob, "<f4", acc["count"] * width, start).reshape(-1, width)


def _play(tree: dict, blob: bytes, clip: str, t: float) -> dict[str, np.ndarray]:
    """World matrix of every named node, worked out from the file alone, as an engine does."""
    nodes = [{"translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1], **n} for n in tree["nodes"]]
    anim = next(a for a in tree["animations"] if a["name"] == clip)
    for ch in anim["channels"]:
        sampler = anim["samplers"][ch["sampler"]]
        times, values = _values(tree, blob, sampler["input"])[:, 0], _values(tree, blob, sampler["output"])
        value = np.array([np.interp(t, times, values[:, k]) for k in range(values.shape[1])])
        if ch["target"]["path"] == "rotation":  # glTF asks for spherical interpolation
            i = int(np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2))
            a, b, u = values[i], values[i + 1], np.clip((t - times[i]) / (times[i + 1] - times[i]), 0, 1)
            assert a @ b > 0.0, "an engine would take the long way round"
            angle = np.arccos(np.clip(a @ b, -1, 1))
            value = (np.sin((1 - u) * angle) * a + np.sin(u * angle) * b) / np.sin(angle) if angle > 1e-4 else a
        nodes[ch["target"]["node"]][ch["target"]["path"]] = value
    out: dict[str, np.ndarray] = {}

    def walk(i: int, above: np.ndarray) -> None:
        n = nodes[i]
        q = np.array(n["rotation"], dtype=float)
        local = np.array(n["matrix"], dtype=float).reshape(4, 4).T if "matrix" in n else mat4_translate(*n["translation"]) @ mat4_from_quat(q / np.linalg.norm(q)) @ mat4_scale(*n["scale"])
        out[n["name"]] = above @ local
        for child in n.get("children", []):
            walk(child, out[n["name"]])

    for root in tree["scenes"][0]["nodes"]:
        walk(root, np.eye(4))
    return out


def test_quaternions_match_matrices():
    q = quat_multiply(quat_about((0, 1, 0), 200), quat_about((1, 0, 0), 35))
    assert np.allclose(mat4_from_quat(q), mat4_rotate_y(200) @ mat4_rotate_x(35))
    assert np.allclose(mat4_from_quat(quat_about((0, 1, 0), 0)), np.eye(4))


@pytest.mark.parametrize("ease", EASES)
def test_every_ease_starts_at_rest_and_ends_at_full_travel(ease):
    move = Move("a", degrees=90, start=0.5, seconds=2.0, ease=ease)
    assert move.amount(0.0) == 0.0 and move.amount(0.5) == pytest.approx(0.0, abs=1e-9)
    assert move.amount(2.5) == pytest.approx(1.0) and move.amount(99.0) == pytest.approx(1.0)
    home = Move("a", slide=(1, 0, 0), start=0.5, seconds=2.0, arrive=True, ease=ease)
    assert home.amount(0.0) == pytest.approx(1.0) and home.amount(9.0) == pytest.approx(0.0, abs=1e-9)
    there = Move("a", slide=(1, 0, 0), seconds=2.0, back=True, ease=ease)
    assert there.amount(1.0) == pytest.approx(1.0) and there.amount(2.0) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("merge", [False, True])
def test_the_file_moves_exactly_like_the_scene(tmp_path, merge):
    """Joints inside joints, a turn past 180 degrees, a slide, a change of size, and copies, read back from the GLB."""
    s = _arm()
    s.animate("upper", "wave", turn=("z", -300), seconds=1.0, ease="even")
    s.animate("fore", "wave", turn=((0, 1, 1), 70), slide=(0, 0.02, 0), seconds=0.6, start=0.2)
    s.animate("fore", "wave", scale=(1.2, 1.0, 0.8), seconds=1.4)
    s.ground_all(0.5)
    tree, blob = _read(s.export(tmp_path / "arm.glb", merge=merge))
    assert [a["name"] for a in tree["animations"]] == ["wave"]
    rest = _play(tree, blob, "wave", 0.0)
    for t in (0.0, 0.31, 0.8, 1.4):
        got, want = _play(tree, blob, "wave", t), s.pose_matrices({"wave": t})
        for joint in ("upper", "fore"):
            assert np.allclose(got[joint] @ np.linalg.inv(rest[joint]), want[joint], atol=2e-3), (joint, t)
    if merge:
        assert set(rest) == {"arm", "upper", "fore"}


def test_parts_stay_where_they_are_at_rest(tmp_path):
    import trimesh

    s = _arm()
    s.animate("fore", "lift", turn=("z", 30))
    for merge in (False, True):
        loaded = trimesh.load(str(s.export(tmp_path / f"{merge}.glb", merge=merge)), force="scene")
        assert np.allclose(loaded.bounds, s.bounds(), atol=1e-5)
    slim = simplify_scene(s, 0.5)
    assert slim.clips() == {"lift": 1.0}


def test_a_posed_copy_leaves_the_scene_alone():
    s = _arm()
    s.animate("upper", "fall", turn=("z", -90), seconds=1.0)
    before = s.parts["arm_fore"].transform.copy()
    posed = s.posed("fall")
    assert posed.parts["arm_upper"].center == pytest.approx([0.18, 0.1, 0], abs=1e-6)
    assert posed.instances["arm_bolts"].transforms[0][:3, 3] == pytest.approx([0.393, 0.0, 0], abs=1e-6)
    assert np.array_equal(s.parts["arm_fore"].transform, before)
    assert posed.parts["base"] is s.parts["base"]
    with pytest.raises(KeyError, match="Clips"):
        s.posed("rise")


def test_widest_looks_past_full_turns():
    s = _arm()
    s.animate("upper", "spin-loop", turn=("y", 360), seconds=2.0)
    assert s.widest("spin-loop") == pytest.approx(1.0)


def test_audit_plays_the_clips():
    def codes(door: float, drawer: float) -> dict[str, str]:
        s = _cabinet()
        s.animate("door", "open", turn=("y", door))
        s.animate("drawer", "open", slide=(0, 0, drawer))
        return {i.code: i.part for i in s.audit().issues}

    assert codes(-100, 0.2) == {}
    assert codes(100, 0.2)["MOTION_HIT"] in ("door", "knob")  # swings into the cabinet
    assert codes(-100, 0.45) == {"MOTION_LOOSE": "drawer"}  # pulled right out


def test_audit_accepts_what_is_meant():
    s = _cabinet()
    s.animate("drawer", "build", slide=(0, 0, 0.6), arrive=True)  # flies in from the air
    s.animate("door", "build", turn=("y", 100), arrive=True)
    assert s.audit().passed
    s = _cabinet()
    s.parts["drawer"].tags.add("floating_ok")
    s.animate("drawer", "leave", slide=(0, 0, 0.6))
    assert s.audit().passed


def test_a_passing_obstacle_is_found_between_start_and_end():
    s, m = Scene("gate"), mat_paint("grey", (0.4, 0.4, 0.4))
    s.add("floor", box(1.2, 0.02, 1.2, bevel=0.002), m, pos=(0, 0.01, 0))
    s.add("post", cylinder(0.02, 0.4), m, pos=(0, 0.21, 0))
    s.add("bar", box(0.5, 0.03, 0.03, bevel=0.003), m, pos=(0.26, 0.2, 0))
    s.add("stone", box(0.03, 0.3, 0.03, bevel=0.003), m, pos=(0, 0.169, 0.4))
    s.movable("bar", "bar", pivot="post")
    s.animate("bar", "turn", turn=("y", 180))
    found = [i for i in s.audit().issues if i.code == "MOTION_HIT"]
    assert not found or found[0].part == "bar"
    s.animate("bar", "round-loop", turn=("y", -360))
    found = [i for i in s.audit().issues if i.code == "MOTION_HIT"]
    assert found and "'stone'" in found[0].message


@pytest.mark.parametrize(
    ("call", "says"),
    [
        (lambda s: s.animate("lid", "open", turn=("y", 9)), "no such moving group"),
        (lambda s: s.animate("upper", "open"), "how it moves"),
        (lambda s: s.animate("upper", "open", turn=90), "axis, degrees"),
        (lambda s: s.animate("upper", "open", turn=("w", 90)), "axis, degrees"),
        (lambda s: s.animate("upper", "open", turn=("y", 0)), "moves nothing"),
        (lambda s: s.animate("upper", "open", turn=("y", float("nan"))), "finite"),
        (lambda s: s.animate("upper", "open", turn=("y", 9), seconds=0), "finite"),
        (lambda s: s.animate("upper", "open", turn=("y", 9), ease="fast"), "ease is one of"),
        (lambda s: s.animate("upper", "open", scale=-1), "0 or more"),
        (lambda s: s.animate("upper", "open", turn=("y", 9), back=True, arrive=True), "not both"),
        (lambda s: s.animate("upper", " ", turn=("y", 9)), "a name"),
        (lambda s: s.movable("hand", "arm_fore", pivot=(0, 0, 0), parent="shoulder"), "defined earlier"),
        (lambda s: s.movable("upper", "arm_*", pivot=(0, 0, 0), parent="fore"), "defined earlier"),
    ],
)
def test_wrong_motion_is_refused_with_a_reason(call, says):
    with pytest.raises((KeyError, ValueError), match=says):
        call(_arm())


def test_size_zero_stays_usable():
    s = _arm()
    s.animate("fore", "grow", scale=0.0, arrive=True)
    posed = s.posed("grow", 0.0).parts["arm_fore"]
    assert np.linalg.det(posed.transform) > 0.0
    assert np.linalg.norm(posed.size) < 1e-3


def test_moving_group_of_a_turned_part():
    s = Scene("turned")
    s.add("rod", box(0.1, 0.1, 0.1, bevel=0.01), mat_paint("a", (0.5, 0.5, 0.5)))
    s.parts["rod"].transform = mat4_trs((1, 2, 3), (20, 30, 40), 2.0)
    s.movable("rod", "rod", pivot="rod")
    s.animate("rod", "spin", turn=("y", 360))
    assert np.allclose(s.posed("spin", 0.5).parts["rod"].center, (1, 2, 3))
