"""The parts of the forge that steer an agent: fair findings, useful pictures, and soft goods that are sound."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

from meshwork import Curve3D, Profile2D, Scene, TextureCanvas, box, curtain, cushion, cylinder, drape, load_scene_script, mat_fabric, mat_metal, mat_paint, mat_planks, mat_worn, pillow, sweep, tube
from meshwork.forge import BRIEF_TEMPLATE, _groups, _plan_shots
from meshwork.materials.procedural import height_to_normal, synthesize_pbr_maps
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


def _table():
    s = Scene("table")
    s.add("top_board", box(1.8, 0.04, 0.6, bevel=0.004), mat_worn("varnished_wood", (0.45, 0.27, 0.13), grain="x"), pos=(0, 0.74, 0))
    for i, (x, z) in enumerate(((-0.8, -0.2), (0.8, -0.2), (-0.8, 0.2), (0.8, 0.2))):
        s.add(f"leg_{i}", box(0.05, 0.72, 0.05, bevel=0.004), mat_worn(seed=i), pos=(x, 0.36, z))
        s.add(f"screw_{i}", cylinder(0.008, 0.004), mat_metal("steel"), pos=(x, 0.5, z + 0.026))
    return s


def test_close_ups_come_close_when_parts_are_spread_out():
    from meshwork.forge import _camera, _plan_shots, _spot

    s = _table()
    brief = {**BRIEF_TEMPLATE, "parts": {"silhouette": ["top"], "structure": ["leg"], "detail": ["screw"]}}
    plan = _plan_shots(s, brief, [])
    assert {p[1] for p in plan[2:]} == {"top*", "leg*", "screw*"}
    far = _camera(s, brief, "HERO", None, 1.45)
    for _, focus in plan[2:]:
        near = _camera(s, brief, "CLOSE", focus, 1.45)
        assert np.linalg.norm(near["eye"] - near["target"]) < (0.9 if focus == "top*" else 0.62) * np.linalg.norm(far["eye"] - far["target"])
    assert _spot(s, "screw*")[0] in ("screw_2", "screw_3")


def test_brief_accepts_the_first_word_of_a_part_name():
    from meshwork.forge import _check_spec

    s = _table()
    lo, hi = s.bounds()
    size = {k: float(x) for k, x in zip("whd", hi - lo)} | {"tol": 0.03}
    brief = {**BRIEF_TEMPLATE, "size_m": size, "parts": {"silhouette": ["top"], "structure": ["leg"], "detail": ["screw"]}}
    assert _check_spec(s, brief) == []
    (bad,) = _check_spec(s, {**brief, "parts": {"detail": ["drawer"]}})
    assert "drawer" in bad and "leg, screw, top" in bad


def test_coarse_canvas_is_reported():
    from meshwork.scene.critique import critique_scene

    def notes(w, h):
        c = TextureCanvas(w, h, bg=(0.4, 0.3, 0.2))
        c.line(0, 0, 1, 1, (0.9, 0.9, 0.9))
        s = Scene("p")
        s.add("panel", box(1.6, 0.3, 0.02, bevel=0.002), c.to_material("m"))
        return [n for n in critique_scene(s).notes if n.rule == "TEXTURE_SCALE"]

    assert "blocks" in notes(1024, 256)[0].message
    assert not notes(1024, 1024)


@pytest.mark.parametrize("kind", ["painted_steel", "painted_wood", "varnished_wood"])
def test_more_wear_shows_more_of_what_is_below(kind):
    fresh, old = (mat_worn(kind, (0.2, 0.4, 0.3), wear=w).get_texture_arrays()[0].astype(float) for w in (0.05, 0.9))
    assert old.shape == (1024, 1024, 3) and old.std() > fresh.std()
    seam = np.abs(old[0] - old[-1]).mean()  # it has to tile
    assert seam < 3.0 * np.abs(np.diff(old, axis=0)).mean() + 1.0
    with pytest.raises(ValueError):
        mat_worn(kind, wear=1.4)


def test_planar_picture_folds_over_the_sides():
    pos, _, normals, uvs, *_ = box(2, 0.5, 1).with_uv("planar_y").prepare_for_render()
    front = normals[:, 2] > 0.9
    assert np.allclose(uvs[front, 1], 0.25 - pos[front, 1])
    assert np.ptp(uvs[normals[:, 0] > 0.9, 0]) == pytest.approx(0.25)


def test_bump_points_up_on_its_upper_side():
    """glTF normal maps: green is up in the picture, red is right."""
    y, x = np.mgrid[0:64, 0:64] / 64.0 - 0.5
    dome = height_to_normal(np.clip(1.0 - 8.0 * (x**2 + y**2), 0, None) * 5.0, strength=1.0)
    assert dome[20, 32, 1] > 140 and dome[44, 32, 1] < 115
    assert dome[32, 44, 0] > 140 and dome[32, 20, 0] < 115


def test_part_inside_a_box_is_shown_through_its_clip(tmp_path, monkeypatch):
    from meshwork import forge
    from meshwork.render import sheets

    s = Scene("chest")
    s.add("wall", tube(0.2, 0.19, 0.2), GREY, pos=(0, 0.1, 0))
    s.add("floor", cylinder(0.195, 0.01), GREY, pos=(0, 0.005, 0))
    s.add("lid", cylinder(0.2, 0.01), GREY, pos=(0, 0.206, 0))
    s.add("gem", box(0.06, 0.06, 0.06, bevel=0.004), GREY, pos=(0, 0.04, 0))
    s.movable("lid", "lid", pivot=(0, 0.2, -0.2))
    s.animate("lid", "open", turn=("x", -110))
    seen = []
    monkeypatch.setattr(sheets, "_draw_panel_label", lambda im, label, font: seen.append(label))
    brief = {**BRIEF_TEMPLATE, "_shots": [("HERO", None), ("CLOSE: gem", "gem")]}
    forge._evidence(s, brief, tmp_path, tmp_path / "e.png")
    assert "CLOSE: gem (open)" in seen
