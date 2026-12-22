"""The parts of the forge that steer an agent: fair findings, useful pictures, and soft goods that are sound."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

from meshwork import Curve3D, Profile2D, Scene, box, curtain, cushion, drape, load_scene_script, mat_fabric, mat_paint, mat_planks, pillow, sweep
from meshwork.forge import BRIEF_TEMPLATE, _groups, _plan_shots
from meshwork.materials.procedural import synthesize_pbr_maps
from meshwork.render.pathtracer import clear_view

GREY = mat_paint("grey", (0.5, 0.5, 0.5))


@pytest.mark.parametrize(
    "mesh",
    [pillow(), pillow(0.5, 0.3, seed=4), cushion(), cushion(0.5, 0.1, 0.4, piping=0), curtain(), curtain(folds=2),
     drape([(0, 0, 0.4), (0, 0.3, 0.35), (0, 0.32, 0), (0, 0.1, -0.35)], 0.5)],
)
def test_soft_goods_are_closed(mesh):
    stats = mesh.topology_stats()
    assert [stats[k] for k in ("open_edges", "non_manifold_edges", "inverted_edges", "zero_area_tris")] == [0, 0, 0, 0]
    assert mesh.signed_volume > 0


def test_drape_stays_above_the_surface():
    cloth = drape([(0, 0.5, 0.3), (0, 0.5, 0), (0, 0.5, -0.3)], 0.6, fringe=0)
    assert cloth.bounds[0][1] >= 0.5


@pytest.mark.parametrize("kind", ["linen", "canvas", "boucle", "knit", "velvet"])
def test_fabric_and_planks_make_maps(kind):
    mat = mat_fabric(kind, (0.6, 0.5, 0.4))
    assert synthesize_pbr_maps(mat.procedural, mat.proc_params, 64)[0].std() > 0
    assert synthesize_pbr_maps("planks", mat_planks("oak").proc_params, 128)[0].shape == (128, 128, 3)
    with pytest.raises(ValueError):
        mat_fabric("tweedy")


def test_sweep_up_keeps_the_profile_level():
    path = Curve3D.line((0, 1, 0), (2, 1, 0), samples=4)
    lo, hi = sweep(Profile2D.rect(0.4, 0.1), path, up=(0, 1, 0)).bounds
    assert np.allclose(hi - lo, (2.0, 0.1, 0.4), atol=1e-5)
    with pytest.raises(ValueError):
        sweep(Profile2D.rect(0.4, 0.1), Curve3D.line((0, 0, 0), (0, 1, 0)), up=(0, 1, 0))


def test_small_part_on_a_large_flat_face_is_in_contact():
    s = Scene("shelf")
    s.add("board", box(6, 0.1, 6, center=False), GREY)
    s.add("speaker", box(0.05, 0.05, 0.05), GREY, pos=(1.13, 0.125, 0.77))
    assert s.audit(contact_tol=0.002, near_gap_tol=0.05).passed


def test_one_loose_part_gives_one_gap_warning():
    s = Scene("loose")
    s.add("board", box(1, 0.1, 1), GREY, pos=(0, 0.05, 0))
    for i in range(4):
        s.add(f"leg_{i}", box(0.1, 0.1, 0.1), GREY, pos=(0.15 * i - 0.2, 0.15, 0))
    s.add("cup", box(0.05, 0.05, 0.05), GREY, pos=(-0.05, 0.25, 0))
    codes = [i.code for i in s.audit(contact_tol=0.002, near_gap_tol=0.1).issues]
    assert codes.count("NEAR_GAP") == 1 and "FLOATING" in codes


def _room() -> Scene:
    s = Scene("room")
    s.add("floor", box(5, 0.1, 4), GREY, pos=(0, -0.05, 0))
    s.add("wall_back", box(5, 2.6, 0.1), GREY, pos=(0, 1.3, -2))
    s.add("rug", box(2.4, 0.02, 1.6), GREY, pos=(0, 0.01, 0))
    s.add("sofa_seat", box(2, 0.4, 0.9), GREY, pos=(0, 0.2, -1.4))
    s.add("sofa_back", box(2, 0.5, 0.2), GREY, pos=(0, 0.6, -1.8))
    s.add("table_top", box(0.9, 0.4, 0.5), GREY, pos=(0, 0.2, 0))
    s.add("clock", box(0.3, 0.3, 0.1), GREY, pos=(1.5, 1.6, -1.9))
    return s


def test_close_ups_show_furniture_and_move_on_each_round():
    room, brief = _room(), {**BRIEF_TEMPLATE, "kind": "interior"}
    assert _groups(room)[:2] == ["sofa", "table"] and "rug" not in _groups(room)
    first = _plan_shots(room, brief, [])
    assert [label for label, _ in first[:2]] == ["HERO", "EYE LEVEL"] and first[2][1] == "sofa*"
    assert _plan_shots(room, brief, ["sofa"])[2][1] == "table*"


def test_close_ups_in_a_room_stay_in_front_of_the_wall():
    eye, _ = clear_view(_room(), "clock", from_front=True)
    assert eye[2] > -1.9


def test_script_edit_of_equal_length_in_the_same_second_is_seen(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", False)  # the stale cache only exists when Python writes one
    script = tmp_path / "model.py"
    code = "from meshwork import *\ndef build():\n    s = Scene('x')\n    s.add('a', box({}, 1, 1))\n    return s\n"
    for width in (1, 2, 3):
        script.write_text(code.format(width))
        os.utime(script, (1_700_000_000, 1_700_000_000))
        lo, hi = load_scene_script(script).bounds()
        assert hi[0] - lo[0] == pytest.approx(width)


def test_reports_stay_short_in_big_scenes():
    s = Scene("many")
    for i in range(60):
        s.add(f"cube_{i}", box(0.1, 0.1, 0.1), GREY, pos=(i, 0.5 + i, 0))
    assert len(s.summary(limit=0).splitlines()) == 1
    assert len(s.summary().splitlines()) == 22 and "cube_59" in s.summary()
    text = s.audit().to_compact_text()
    assert len(text.splitlines()) == 14 and "more. Fix these first." in text
