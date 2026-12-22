"""The audit must not pass a scene in which something hangs in the air, and must not nag about sound ones."""

from __future__ import annotations

import numpy as np
import pytest

from meshwork import MeshData, Profile2D, Scene, TerrainField, box, csg_subtract, cylinder, extrude, mat4_translate, mat_metal, plane, revolve, sphere, torus, tube
from meshwork.cli import main
from meshwork.core.topology import inside

STEEL = mat_metal("steel")


def _codes(scene: Scene) -> list[tuple[str, str]]:
    return [(i.code, i.part) for i in scene.audit().issues]


def _table() -> Scene:
    s = Scene("table")
    s.add("table", box(2, 0.1, 2, bevel=0.01), STEEL, pos=(0, 0.05, 0))
    return s


def test_parts_that_only_share_a_bounding_box_are_floating():
    s = Scene("ring")
    s.add("ring", torus(2, 0.05), STEEL, pos=(0, 0.05, 0))
    s.add("ball", sphere(0.04), STEEL, pos=(0, 0.06, 0))
    assert ("FLOATING", "ball") in _codes(s)

    s = Scene("arch")
    s.add("arch", csg_subtract(box(4, 4, 1), box(3, 3, 2).translate(0, -0.5, 0)), STEEL, pos=(0, 2, 0))
    s.add("lamp", box(0.3, 0.3, 0.3, bevel=0.01), STEEL, pos=(0, 1.7, 0))
    assert ("FLOATING", "lamp") in _codes(s)


@pytest.mark.parametrize(("floor", "height"), [(5.0, 0.09), (5.0, 0.02), (100.0, 1.5), (100.0, 0.02)])
def test_a_big_scene_does_not_hide_a_gap(floor: float, height: float):
    s = Scene("room")
    s.add("floor", box(floor, 0.1, floor, bevel=0.01), STEEL, pos=(0, 0.05, 0))
    s.add("cup", cylinder(0.04, 0.1, bevel=0.004), STEEL, pos=(0, 0.15 + height, 0))
    assert ("FLOATING", "cup") in _codes(s)
    s.seat_on("cup", "floor")
    assert _codes(s) == []


def test_instances_need_support():
    s = _table()
    s.add_instances("bolts", [("head", sphere(0.1), STEEL)], [mat4_translate(x, y, 0) for x, y in ((0, 0.15), (0.5, 0.2), (-0.5, 3.0))])
    issue = next(i for i in s.audit().issues if i.code == "FLOATING")
    assert issue.part == "bolts" and "1 of 3" in issue.message and "#2" in issue.message
    s.instances["bolts"].tags.add("floating_ok")
    assert s.audit().passed


def test_stacked_instances_hold_each_other_and_carry_parts():
    s = Scene("stack")
    s.add_instances("crates", [("crate", box(1, 1, 1, bevel=0.02), STEEL)], [mat4_translate(0, 0.5 + i, 0) for i in range(5)])
    s.add("lid", box(1.1, 0.1, 1.1, bevel=0.01), STEEL, pos=(0, 5.05, 0))
    assert s.audit().passed
    del s.instances["crates"].transforms[2]
    assert ("FLOATING", "lid") in _codes(s)


def test_repeated_and_hidden_instances_are_reported():
    s = _table()
    s.add_instances("bolts", [("head", sphere(0.02), STEEL)], [mat4_translate(0, 0.05, 0)] * 3)
    assert {c for c, _ in _codes(s)} == {"DUPLICATE_INSTANCE", "BURIED"}


def test_identical_parts_on_top_of_each_other_overlap():
    s = _table()
    for name in "ab":
        s.add(name, box(0.3, 0.3, 0.3, bevel=0.01), STEEL, pos=(0, 0.25, 0))
    assert ("UNINTENDED_OVERLAP", "a+b") in _codes(s)


def test_open_sheets_are_measured_too():
    s = Scene("flag")
    s.add("pole", cylinder(0.02, 2.0, bevel=0.002), STEEL, pos=(0, 1, 0))
    s.add("cloth", plane(0.6, 0.4), STEEL, pos=(0.31, 1.5, 0), tags={"open"})
    assert s.audit().passed  # the edge of the sheet runs through the pole
    s.parts["cloth"].translate(0.2, 0, 0)
    assert ("FLOATING", "cloth") in _codes(s)


def test_separate_things_standing_on_the_ground_are_fine():
    s = Scene("pair")
    for i in range(2):
        s.add(f"leg_{i}", box(0.1, 0.5, 0.1, bevel=0.01), STEEL, pos=(i * 0.13, 0.25, 0))
        s.add(f"seat_{i}", box(0.12, 0.05, 0.12, bevel=0.01), STEEL, pos=(i * 0.13, 0.525, 0))
    assert s.audit().passed


def test_inside_counts_surfaces():
    mesh = csg_subtract(box(1, 1, 1, bevel=0.1), cylinder(0.3, 2))
    pts = np.array([[0, 0, 0], [0.4, 0, 0.4], [0.4, 0, 0], [0.6, 0, 0], [0, 0.6, 0]])
    assert inside(pts, mesh.vertices, mesh.faces).tolist() == [False, True, True, False, False]
    assert inside(pts, mesh.vertices, mesh.faces[:, ::-1]).tolist() == [False, True, True, False, False]


def test_a_name_is_used_once():
    s = _table()
    with pytest.raises(ValueError, match="already in the scene"):
        s.add("table", box(), STEEL)
    with pytest.raises(ValueError, match="already in the scene"):
        s.add_instances("table", [("a", box(), STEEL)], [np.eye(4)])
    s.add("table", box(3, 1, 1), STEEL, replace=True)
    assert s.parts["table"].size[0] == pytest.approx(3)


@pytest.mark.parametrize("bevel", [0.0, 0.05])
@pytest.mark.parametrize(("bottom", "top"), [(0.5, 0.0), (0.0, 0.5), (0.5, 0.01)])
def test_pointed_cylinders_are_closed(bottom: float, top: float, bevel: float):
    mesh = cylinder(bottom, 1.0, radius_top=top, bevel=bevel)
    assert mesh.topology_stats()["watertight"] and mesh.signed_volume > 0
    assert np.allclose(mesh.bounds[1] - mesh.bounds[0], (1, 1, 1), atol=1e-6)


@pytest.mark.parametrize(
    "make",
    [lambda: box(-1, 1, 1), lambda: box(1, 0, 1), lambda: box(float("nan"), 1, 1), lambda: cylinder(-1, 1), lambda: cylinder(0, 1), lambda: sphere(0), lambda: tube(0.1, 0.2, 1),
     lambda: revolve([(0, 0), (-1, 0), (-1, 1)]), lambda: extrude(Profile2D.rect(1, 1), 0.0), lambda: Profile2D.polygon([(0, 0), (1, 1), (1, 0), (0, 1)])],
)
def test_impossible_shapes_are_refused(make):
    with pytest.raises(ValueError):
        make()


def test_extrude_downwards():
    mesh: MeshData = extrude(Profile2D.rect(1, 1), -0.2, bevel=0.02)
    assert mesh.signed_volume > 0 and np.allclose(mesh.bounds[:, 1] if isinstance(mesh.bounds, np.ndarray) else [b[1] for b in mesh.bounds], (-0.2, 0.0))


def test_terrain_heights_follow_ground_all():
    s = Scene("hill")
    s.add_terrain(TerrainField(resolution=48), add_water=False)
    s.ground_all(0.0)
    s.add("rock", box(1, 1, 1, bevel=0.05), STEEL)
    s.seat_on("rock", x=3, z=3)
    floor = s.raycast((3, 100, 3), (0, -1, 0), ignore=("rock",))["point"][1]
    assert s.parts["rock"].world_bounds()[0][1] == pytest.approx(floor, abs=0.03)


def test_cli_errors_are_short(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("MESHWORK_DEBUG", raising=False)
    script = tmp_path / "m.py"
    script.write_text("from meshwork import *\ndef build():\n    return boxx(1, 1, 1)\n")
    for path, words in ((script, ("m.py:3", "NameError", "box")), (tmp_path / "none.py", ("not found",))):
        with pytest.raises(SystemExit) as stop:
            main(["build", str(path)])
        err = capsys.readouterr().err
        assert stop.value.code == 1 and "Traceback" not in err and all(w in err for w in words)
