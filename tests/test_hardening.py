"""Wrong input is refused with a useful message, and shapes that used to come out broken are sound."""

from __future__ import annotations

import json

import numpy as np
import pytest

from meshwork import (
    Curve3D,
    MeshData,
    Profile2D,
    Scene,
    TerrainField,
    box,
    csg_slice,
    cylinder,
    extrude,
    loft,
    mat4_translate,
    mat4_trs,
    mat_fabric,
    mat_metal,
    mat_planks,
    mat_solid,
    mat_stone,
    mat_wood,
    revolve,
    sphere,
    sweep,
)
from meshwork.forge import run_forge
from meshwork.materials.procedural import synthesize_pbr_maps, warm_textures

STEEL = mat_metal("steel")
CUP = [(0, 0), (0.2, 0), (0.2, 0.3), (0, 0.3)]
TUBE = [(0.2, 0), (0.3, 0), (0.3, 0.1), (0.2, 0.1), (0.2, 0)]


def _codes(scene: Scene) -> list[str]:
    return [i.code for i in scene.audit().issues]


# --- shapes ---


@pytest.mark.parametrize("angle", [30.0, 90.0, -90.0, 180.0, 270.0])
@pytest.mark.parametrize(("profile", "area_moment"), [(CUP, 0.5 * 0.2**2 * 0.3), (CUP[::-1], 0.5 * 0.2**2 * 0.3), (TUBE, 0.5 * (0.3**2 - 0.2**2) * 0.1)])
def test_part_of_a_revolve_is_a_closed_solid(profile, area_moment, angle):
    mesh = revolve(profile, segments=192, angle_deg=angle)
    assert mesh.topology_stats()["watertight"]
    assert mesh.signed_volume == pytest.approx(area_moment * np.radians(abs(angle)), rel=2e-3)


def test_open_profile_of_a_part_revolve_closes_on_the_axis():
    mesh = revolve([(0.2, 0), (0.3, 0.2), (0.1, 0.5)], angle_deg=120)
    assert mesh.topology_stats()["watertight"] and mesh.signed_volume > 0
    assert revolve(CUP, angle_deg=90, cap_ends=False).topology_stats()["open_edges"] > 0


@pytest.mark.parametrize("angle", [0.0, 400.0, float("nan")])
def test_revolve_refuses_impossible_angles(angle):
    with pytest.raises(ValueError, match="angle_deg"):
        revolve(CUP, angle_deg=angle)


@pytest.mark.parametrize("curve", [Curve3D.line((0, 0, 0), (0, 0, 2)), Curve3D.arc(1.0, 0, 120), Curve3D.circle(1.0)])
def test_sweep_keeps_the_holes_of_a_profile(curve):
    mesh = sweep(Profile2D.ring(0.05, 0.03, segments=64), curve)
    assert mesh.topology_stats()["watertight"]
    assert mesh.signed_volume == pytest.approx(np.pi * (0.05**2 - 0.03**2) * curve.length, rel=0.02)


def test_loft_and_slice_refuse_instead_of_returning_the_wrong_thing():
    ring = Profile2D.ring(0.5, 0.4)
    with pytest.raises(ValueError, match="holes"):
        loft([(ring, 0.0), (ring, 1.0)])
    with pytest.raises(ValueError, match="entire mesh"):
        csg_slice(box(1, 1, 1), (0, 1, 0), -5.0)
    assert csg_slice(box(1, 1, 1), (0, 2, 0), -0.2).bounds[1][1] == pytest.approx(-0.2)  # keeps the side below


def test_extrude_sockets_are_on_the_solid():
    away = extrude(Profile2D.rect(0.2, 0.2).translate(1.0, 2.0), 0.5)
    assert np.allclose(away.get_socket("top").origin, [1.0, 0.5, 2.0])
    assert np.allclose(extrude(Profile2D.rect(0.2, 0.2), 0.5).get_socket("top").origin, [0, 0.5, 0])


# --- scene ---


@pytest.mark.parametrize("scale", [0.5, (0.5, 2.0, 1.0), (-1.0, 1.0, 1.0)])
def test_attach_keeps_the_scale(scale):
    s = Scene("s")
    s.add("a", box(1, 1, 1), STEEL)
    s.add("b", box(1, 1, 1), STEEL, scale=scale)
    before = s.parts["b"].size
    s.attach("b", "bottom", "a", "top")
    assert np.allclose(s.parts["b"].size, before)
    assert s.parts["b"].world_bounds()[0][1] == pytest.approx(0.5)


def test_raycast_hits_instances_and_tiny_parts():
    s = Scene("s")
    s.add("wall", box(4, 4, 0.1), STEEL, pos=(0, 0, -3))
    s.add_instances("posts", [("post", box(1, 1, 1), STEEL)], [mat4_trs((9, 0, 0)), mat4_trs((0, 0, 0), (0, 0, 0), (0.5, 0.5, 2.0))])
    hit = s.raycast((0, 0, 5), (0, 0, -1))
    assert (hit["part"], hit["instance"], hit["distance_m"]) == ("posts", 1, 4.0)
    assert s.raycast((0, 0, 5), (0, 0, -1), ignore=["posts"])["part"] == "wall"
    tiny = Scene("tiny")
    tiny.add("bead", sphere(0.00002, 3), STEEL)
    assert tiny.raycast((0, 0, 1), (0, 0, -1))["hit"]


def test_instances_are_checked_when_added():
    s = Scene("s")
    pieces = [("post", box(1, 1, 1), STEEL)]
    with pytest.raises(ValueError, match="one color per instance"):
        s.add_instances("a", pieces, [np.eye(4), mat4_translate(3, 0, 0)], colors=[(1, 0, 0)])
    with pytest.raises(ValueError, match="4x4"):
        s.add_instances("a", pieces, [np.eye(3)])
    assert not s.instances


def test_removed_terrain_is_forgotten():
    s = Scene("s")
    s.add_terrain(TerrainField(resolution=16), add_water=False)
    s.remove("terrain")
    s.add("b", box(1, 1, 1), STEEL, pos=(0, 4, 0))
    s.seat_on("b")
    assert s.parts["b"].world_bounds()[0][1] == pytest.approx(0.0)


def test_loose_pieces_inside_one_part_are_found():
    s = Scene("s")
    s.add("top", box(1, 0.1, 1), STEEL, pos=(0, 0.95, 0))
    legs = [cylinder(0.05, 0.9).translate(x, 0.45, z) for x in (-0.4, 0.4) for z in (-0.4, 0.4)]
    s.add("legs", MeshData.combine(legs), STEEL)
    assert _codes(s) == []  # apart from each other, but each holds the top
    s.add("legs", MeshData.combine([*legs, box(0.1, 0.1, 0.1).translate(0, 0.4, 0)]), STEEL, replace=True)
    assert _codes(s) == ["LOOSE_PIECE"]
    s.parts["legs"].tags.add("floating_ok")
    assert _codes(s) == []


def test_loose_piece_may_rest_on_an_instance():
    s = Scene("s")
    s.add("plates", MeshData.combine([box(1, 0.1, 1).translate(0, 0.05, 0), box(0.4, 0.1, 0.4).translate(3, 1.05, 0)]), STEEL)
    assert _codes(s) == ["LOOSE_PIECE"]
    s.add_instances("posts", [("post", box(0.2, 1, 0.2), STEEL)], [mat4_translate(3, 0.5, 0)])
    assert _codes(s) == []


# --- materials and rendering ---


@pytest.mark.parametrize("make", [mat_metal, mat_wood, mat_stone, mat_planks, mat_fabric])
def test_unknown_presets_are_refused(make):
    with pytest.raises(ValueError, match="Use"):
        make("unobtainium")


def test_colours_outside_0_to_1_are_refused():
    with pytest.raises(ValueError, match="255"):
        mat_solid("red", (255, 0, 0))
    with pytest.raises(ValueError, match="255"):
        mat_fabric("linen", (200, 180, 160))


@pytest.mark.parametrize("wrong", [{"mode": "zzz"}, {"layout": "9x9"}, {"lighting": "disco"}])
def test_render_refuses_unknown_names(tmp_path, wrong):
    s = Scene("s")
    s.add("a", box(1, 1, 1), STEEL)
    with pytest.raises(ValueError, match="Unknown"):
        s.render(tmp_path / "a.png", **wrong)


def test_warming_gives_the_same_textures():
    mats = [mat_wood("oak", seed=901), mat_stone("brick", seed=902), mat_solid("plain")]
    warm_textures(mats)
    warm = mats[0].get_texture_arrays()
    fresh = synthesize_pbr_maps.__globals__["_generate_cached"].__wrapped__("wood", 768, json.dumps(mats[0].proc_params, sort_keys=True))
    assert all(np.array_equal(a, b) for a, b in zip(warm, fresh))


# --- forge ---

GOOD = {
    "subject": "Lamp",
    "sources": ["assumption: test"],
    "size_m": {"w": 0.2, "h": 0.32, "d": 0.2, "tol": 0.05},
    "parts": {"silhouette": ["base"], "structure": ["stem", "base"], "detail": ["stem", "base", "stem"]},
    "materials": ["brass", "steel"],
}
LAMP = """from meshwork import *

def build():
    s = Scene("lamp")
    s.add("base", cylinder(0.1, 0.02, bevel=0.004), mat_metal("brass"))
    s.add("stem", cylinder(0.01, 0.302, bevel=0.001), mat_metal("steel"))
    s.attach("stem", "bottom", "base", "top", embed=0.002)
    s.ground_all(0.0)
    return s
"""


def _forge(folder, text: str) -> str:
    (folder / "brief.json").write_text(text, encoding="utf-8")
    (folder / "model.py").write_text(LAMP, encoding="utf-8")
    code, message = run_forge(folder, ship=False)
    assert code == 1
    return message


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"size_m": [1, 2, 3]}, "size_m"),
        ({"size_m": {"w": True, "h": 1, "d": 1}}, "size_m"),
        ({"size_m": {"w": 5, "h": 5, "d": 5, "tol": 99}}, "size_m.tol"),
        ({"parts": ["base"]}, "parts"),
        ({"parts": {"silhouette": "base", "structure": "stem", "detail": "stem"}}, "parts"),
        ({"checks": [{"expect": 1}]}, "checks[0]"),
        ({"checks": ["base is 0.2"]}, "checks[0]"),
        ({"checks": [{"part": "base", "axis": "x", "expect": 0.2}]}, "checks[0]"),
        ({"triangle_budget": "12k"}, "triangle_budget"),
        ({"lighting": "disco"}, "lighting"),
        ({"waive": ["RAW_BOX"]}, "waive"),
        ({"waive": {"*": "because"}}, "waive"),
        ({"waive": {"RAW_BOX:brick": ""}}, "waive"),
    ],
)
def test_forge_explains_a_malformed_brief(tmp_path, change, field):
    message = _forge(tmp_path, json.dumps({**GOOD, **change}))
    assert message.startswith("BRIEF FAIL") and f"- {field}" in message


def test_forge_reads_any_json_without_crashing(tmp_path):
    assert "one JSON object" in _forge(tmp_path, "[]")
    assert "SPEC FAIL" in _forge(tmp_path, json.dumps({**GOOD, "checks": [{"part": "nope", "axis": "w", "expect": 0.2}]}))
    assert "CRAFT" in _forge(tmp_path, "\ufeff" + json.dumps(GOOD))


def test_forge_survives_broken_state_and_names_what_it_did_not_check(tmp_path, monkeypatch):
    monkeypatch.setattr("meshwork.forge._evidence", lambda scene, brief, root, path: path.write_bytes(b"x"))
    monkeypatch.setattr("meshwork.scene.critique.PASS_SCORE", 0)
    (tmp_path / ".forge.json").write_text("{oops", encoding="utf-8")
    (tmp_path / "review.json").write_text('{"findings": "the stem is far too thin"}', encoding="utf-8")
    message = _forge(tmp_path, json.dumps(GOOD))
    assert "LOOK FAIL" in message and "`checks` is empty" in message and "`triangle_budget` is 0" in message
    (tmp_path / "review.json").write_text("[]", encoding="utf-8")
    assert "one JSON object" in _forge(tmp_path, json.dumps(GOOD))
