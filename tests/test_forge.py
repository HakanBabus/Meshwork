"""Tests for the forge gates, craft critic, path tracer, LODs, and the geometry fixes behind them."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest

from meshwork import (
    MeshData,
    Profile2D,
    Scene,
    box,
    cylinder,
    decal_plate,
    extrude,
    mat_emissive,
    mat_glass,
    mat_metal,
    mat_paint,
    mat_solid,
    revolve,
)
from meshwork import forge as forge_mod
from meshwork.forge import run_forge, scene_digest
from meshwork.io.exporter import simplify_scene
from meshwork.render.bvh import build_bvh
from meshwork.render.context import supports_path_tracing

MODEL = """from meshwork import *

def build():
    s = Scene("crate")
    s.add("body", box(1, 1, 1, bevel=0.03), mat_paint("green", (0.1, 0.4, 0.2)), pos=(0, 0.5, 0))
    ribs = [box(0.06, 0.9, 0.04, bevel=0.01).translate(x, 0.5, 0.51) for x in (-0.36, -0.12, 0.12, 0.36)]
    s.add("ribs", MeshData.combine(ribs), mat_metal("steel", tiling=(8, 8)), allow_overlap_with={"body"})
    bolt = cylinder(0.015, 0.02, segments=24, bevel=0.003).rotate(rx=90)
    s.add_instances("bolts", [("head", bolt, mat_metal("brass", tiling=(30, 30)))],
                    [mat4_translate(x, y, 0.535) for x in (-0.36, -0.12, 0.12, 0.36) for y in (0.2, 0.4, 0.6, 0.8)])
    s.add("label", decal_plate(0.05, 0.05), mat_solid("label", (0.9, 0.9, 0.9)), pos=(0, 0.5, 0.501), allow_overlap_with={"body"})
    return s
"""


def _brief(**changes):
    brief = {
        "subject": "1 m field crate",
        "sources": ["assumption: 1 m cube"],
        "size_m": {"w": 1.0, "h": 1.0, "d": 1.05, "tol": 0.03},
        "parts": {"silhouette": ["body"], "structure": ["ribs", "body"], "detail": ["bolts", "label", "ribs"]},
        "materials": ["paint", "steel"],
    }
    return {**brief, **changes}


def _bad_edges(mesh: MeshData) -> int:
    v = np.round(mesh.vertices / max(mesh.size) * 1e6)
    _, ids = np.unique(v, axis=0, return_inverse=True)
    f = ids.reshape(-1)[mesh.faces]
    edges = Counter(tuple(sorted(e)) for t in f for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])))
    return sum(1 for n in edges.values() if n != 2)


def test_forge_walks_every_gate(tmp_path, monkeypatch):
    drawn = []

    def fake_evidence(scene, brief, root, path):
        drawn.append(scene_digest(scene))
        path.write_bytes(b"png")
        return "stub"

    monkeypatch.setattr(forge_mod, "_evidence", fake_evidence)
    root = tmp_path / "crate"
    model, brief, review = root / "model.py", root / "brief.json", root / "review.json"

    def step(expect):
        code, text = run_forge(root, ship=False)
        assert expect in text, text
        assert len(text.splitlines()) <= 9  # stays cheap for the agent to read
        return code

    assert step("CREATED") == 1
    assert step("BRIEF FAIL") == 1
    brief.write_text(json.dumps(_brief()))
    assert step("BUILD FAIL") == 1
    model.write_text(MODEL.replace("bevel=0.03", "bevl=0.03"))
    step("signature: box(")
    model.write_text(MODEL)
    brief.write_text(json.dumps(_brief(size_m={"w": 2.0, "h": 1.0, "d": 1.05})))
    step("brief says 2 m")
    brief.write_text(json.dumps(_brief(triangle_budget=50)))
    step("budget is 50")

    brief.write_text(json.dumps(_brief()))
    step("LOOK FAIL")
    step("LOOK FAIL")
    assert len(drawn) == 1  # the same model is never rendered twice
    review.write_text(json.dumps({"digest": drawn[0], "findings": ["ok"], "verdict": "ship"}))
    step("3 specific findings")
    found = ["ribs stop short of the lid edge", "label is too small to read", "bolts vanish against the ribs"]
    review.write_text(json.dumps({"digest": drawn[0], "findings": found, "verdict": "ship"}))
    assert step("LOOK FAIL") == 1  # one round never ships

    model.write_text(MODEL.replace("(0.05, 0.05)", "(0.08, 0.08)"))
    step("round 2")
    assert len(drawn) == 2
    step("LOOK FAIL")  # a review of the old model does not count for the new one
    review.write_text(json.dumps({"digest": drawn[1], "findings": [], "verdict": "ship"}))
    assert step("READY") == 0


def test_review_counts_when_model_is_fixed_before_the_next_run(tmp_path, monkeypatch):
    monkeypatch.setattr(forge_mod, "_evidence", lambda s, b, r, path: path.write_bytes(b"png"))
    (tmp_path / "brief.json").write_text(json.dumps(_brief()))
    (tmp_path / "model.py").write_text(MODEL)
    run_forge(tmp_path, ship=False)
    digest = json.loads((tmp_path / ".forge.json").read_text())["evidence"]
    review = {"digest": digest, "findings": ["ribs stop short of the lid", "label is too small", "bolts are hard to see"]}
    (tmp_path / "review.json").write_text(json.dumps({**review, "verdict": "iterate"}))
    (tmp_path / "model.py").write_text(MODEL.replace("(0.05, 0.05)", "(0.08, 0.08)"))
    assert "round 2" in run_forge(tmp_path, ship=False)[1]


def test_fast_evidence_skips_the_path_tracer(tmp_path, monkeypatch):
    from meshwork.render import pathtracer

    (tmp_path / "model.py").write_text(MODEL, encoding="utf-8")
    (tmp_path / "brief.json").write_text(json.dumps(_brief()), encoding="utf-8")

    def refuse():
        raise AssertionError("path tracer used")

    with monkeypatch.context() as m:
        m.setattr(pathtracer, "get_tracer", refuse)
        code, msg = run_forge(tmp_path, fast=True)
    assert code == 1 and "waiting for review" in msg and "fast preview" in msg
    assert (tmp_path / "evidence.png").exists()

    drawn = []
    monkeypatch.setattr(forge_mod, "_evidence", lambda s, b, r, path: drawn.append(b["_fast"]))
    run_forge(tmp_path, fast=True)
    assert drawn == []  # nothing changed
    assert "fast preview" not in run_forge(tmp_path)[1]
    assert drawn == [False]  # without the flag the unjudged preview is drawn properly


def test_critic_separates_toys_from_finished_work():
    toy = Scene("toy")
    toy.add("a", box(1, 1, 1), mat_solid("grey"), pos=(0, 0.5, 0))
    toy.add("b", cylinder(0.3, 1.0, segments=10), mat_solid("grey"), pos=(0, 1.5, 0))
    report = toy.critique()
    assert not report.passed
    assert {"RAW_BOX", "FACETED", "DETAIL", "MATERIALS"} <= {n.rule for n in report.notes}
    assert toy.critique({"RAW_BOX:a": "a brick"}).score > report.score


@pytest.mark.parametrize("bevel", [0.0, 0.1, 0.3, 5.0])
def test_extrude_with_holes_is_closed_and_beveled(bevel):
    frame = Profile2D.rect(21, 6, fillet=1.4).subtract(Profile2D.rect(18.3, 3.2, fillet=0.8))
    mesh = extrude(frame, 2.0, bevel=bevel, bevel_segs=3)
    assert _bad_edges(mesh) == 0
    sharp = extrude(frame, 2.0)
    assert mesh.volume < sharp.volume if bevel else mesh.volume == pytest.approx(sharp.volume)


@pytest.mark.parametrize("flip", [False, True])
def test_revolve_closed_section_makes_a_ring(flip):
    section = [(1.0, 0.0), (1.2, 0.0), (1.2, 0.3), (1.0, 0.3), (1.0, 0.0)]
    ring = revolve(section[::-1] if flip else section, segments=128)
    assert _bad_edges(ring) == 0
    assert ring.signed_volume == pytest.approx(np.pi * (1.44 - 1.0) * 0.3, rel=0.01)


def test_planar_uv_is_not_mirrored_from_below():
    pos, _, normals, uvs, *_ = box(1, 1, 1).with_uv("planar_y").prepare_for_render()
    top, under = normals[:, 1] > 0.9, normals[:, 1] < -0.9
    assert np.allclose(uvs[top, 0], pos[top, 0] + 0.5)
    assert np.allclose(uvs[under, 0], 0.5 - pos[under, 0])


def test_lod_keeps_parts_and_cuts_triangles():
    scene = Scene("lod")
    scene.add("pipe", cylinder(0.5, 2.0, segments=128, bevel=0.05, bevel_segs=4), mat_metal("steel"), pos=(0, 1, 0))
    slim = simplify_scene(scene, 0.4)
    assert slim.total_triangles() < 0.6 * scene.total_triangles()
    assert np.allclose(slim.bounds(), scene.bounds(), atol=0.05)
    assert _bad_edges(slim.parts["pipe"].mesh) == 0
    assert scene.parts["pipe"].mesh.triangle_count > slim.parts["pipe"].mesh.triangle_count


def test_glb_carries_material_extensions(tmp_path):
    scene = Scene("ext")
    scene.add("glass", box(0.2, 0.2, 0.2, bevel=0.01), mat_glass())
    scene.add("paint", box(0.2, 0.2, 0.2, bevel=0.01), mat_paint("red", (0.8, 0.1, 0.1)), pos=(0.4, 0, 0))
    scene.add("lamp", box(0.2, 0.2, 0.2, bevel=0.01), mat_emissive("lamp", (1.0, 0.5, 0.2), 4.0), pos=(0.8, 0, 0))
    data = scene.export(tmp_path / "m.glb").read_bytes()
    tree = json.loads(data[20 : 20 + int.from_bytes(data[12:16], "little")])
    assert {"KHR_materials_transmission", "KHR_materials_clearcoat", "KHR_materials_emissive_strength"} <= set(tree["extensionsUsed"])
    assert all("\x1f" not in m["name"] for m in tree["materials"])
    assert all(max(m.get("emissiveFactor", [0])) <= 1.0 for m in tree["materials"])


def test_bvh_references_every_primitive_once():
    rng = np.random.default_rng(1)
    lo = rng.random((500, 3))
    result = build_bvh(lo, lo + 0.02, 4)
    order = next(a for a in (result if isinstance(result, tuple) else vars(result).values()) if getattr(a, "shape", None) == (500,))
    assert sorted(order.tolist()) == list(range(500))


@pytest.mark.skipif(not supports_path_tracing(), reason="needs OpenGL 4.3")
def test_photo_lights_the_subject(tmp_path):
    from PIL import Image

    scene = Scene("shot")
    scene.add("ball", box(1, 1, 1, bevel=0.1, bevel_segs=3), mat_paint("red", (0.9, 0.05, 0.05)), pos=(0, 0.5, 0))
    scene.add("sign", decal_plate(0.3, 0.3), mat_emissive("sign", (0.2, 1.0, 0.3), 2.0), pos=(0, 0.5, 0.502))
    img = np.asarray(Image.open(scene.photo(tmp_path / "p.png", resolution=(160, 120), samples=16))).astype(int)
    assert img.shape == (120, 160, 3)
    red = (img[..., 0] > img[..., 1] + 60) & (img[..., 0] > img[..., 2] + 60)
    assert red.mean() > 0.05
    assert img.std() > 15


def test_critique_flags_coplanar_faces_only_when_visible():
    def scene(front: float, wall: bool) -> Scene:
        s = Scene("beams")
        s.add("low", box(1.0, 0.2, 0.2, bevel=0.01), mat_solid("red", (0.8, 0.1, 0.1)), pos=(0, 0.1, 0))
        s.add("high", box(1.2, 0.2, 0.2, bevel=0.01), mat_solid("black", (0.1, 0.1, 0.1)), pos=(0, 0.2, front), allow_overlap_with={"low"})
        if wall:
            for name, z in (("wall_a", 0.15), ("wall_b", -0.15)):
                s.add(name, box(3, 3, 0.1), mat_solid(name, (0.5, 0.5, 0.5)), pos=(0, 0, z))
        return s

    def flagged(s: Scene) -> bool:
        return any(n.rule == "Z_FIGHT" for n in s.critique().notes)

    assert flagged(scene(0.0, wall=False))
    assert not flagged(scene(0.01, wall=False))
    assert not flagged(scene(0.0, wall=True))


def test_clips_named_in_the_brief_are_required_and_part_of_the_digest():
    from meshwork import Scene, box
    from meshwork.forge import BRIEF_TEMPLATE, _check_spec, _check_types, scene_digest

    s = Scene("lid")
    s.add("lid", box(0.1, 0.1, 0.1, bevel=0.01))
    brief = {**BRIEF_TEMPLATE, "size_m": {"w": 0.1, "h": 0.1, "d": 0.1}, "clips": ["open"]}
    assert not _check_types(brief)
    assert any("clips missing: open" in p for p in _check_spec(s, brief))
    still = scene_digest(s)
    s.movable("lid", "lid", pivot="lid")
    assert scene_digest(s) == still
    s.animate("lid", "open", turn=("x", 90))
    assert _check_spec(s, brief) == []
    first = scene_digest(s)
    s.animate("lid", "open", slide=(0, 0.1, 0))
    assert len({still, first, scene_digest(s)}) == 3
    assert any(p.startswith("clips") for p in _check_types({**brief, "clips": "open"}))
    assert any(p.startswith("film_size") for p in _check_types({**brief, "film_size": "tall"}))
