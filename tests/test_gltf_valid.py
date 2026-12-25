"""Exports are checked with the official Khronos glTF validator. CI installs it; without it these tests are skipped."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from meshwork import (
    Scene,
    TextureCanvas,
    box,
    collision_scene,
    cylinder,
    decal_plate,
    load_scene_script,
    mat4_translate,
    mat_emissive,
    mat_glass,
    mat_metal,
    mat_paint,
    mat_solid,
    mat_wood,
    procedural_bush,
    sphere,
)
from meshwork.io.exporter import simplify_scene

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tests" / "tools" / "validate_gltf.cjs"
NODE = shutil.which("node")
# Tangents are left out on purpose: engines build the same MikkTSpace tangents when they load the file.
ALLOWED = {"MESH_PRIMITIVE_GENERATED_TANGENT_SPACE"}


def _found() -> bool:
    return bool(NODE) and subprocess.run([NODE, "-e", "require('gltf-validator')"], capture_output=True, cwd=ROOT).returncode == 0


needs_validator = pytest.mark.skipif(not os.environ.get("MESHWORK_REQUIRE_GLTF_VALIDATOR") and not _found(), reason="gltf-validator is not installed (npm)")


def _check(files: list[Path]) -> None:
    run = subprocess.run([NODE or "node", str(TOOL), *map(str, files)], capture_output=True, text=True, encoding="utf-8", check=True)
    reports = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(reports) == len(files)
    for r in reports:
        assert r["errors"] == 0 and set(r["issues"]) <= ALLOWED, r


def _awkward_scene() -> Scene:
    """Everything that has a special case in the exporter: tints, glow above 1, glass, mirrored parts, colours, artwork, a moving part."""
    s = Scene('özel "kit" & <co>')
    s.add("body", box(0.4, 0.2, 0.3, bevel=0.01), mat_wood("oak"), pos=(0, 0.1, 0))
    s.add("neon", box(0.1, 0.02, 0.02), mat_emissive("neon", (0.2, 0.9, 1.0), 18.0), pos=(0, 0.21, 0))
    s.add("hot", box(0.1, 0.02, 0.02), mat_solid("hot", (1, 1, 1), emissive=(2.1, 1.4, 0.3)), pos=(0, 0.21, 0.1))
    s.add("lens", sphere(0.05), mat_glass(), pos=(0, 0.25, 0.02))
    s.add("film", box(0.1, 0.01, 0.1), mat_solid("film", (0.2, 0.2, 0.2), alpha=0.4), pos=(0.1, 0.205, 0))
    s.add("mirrored", cylinder(0.02, 0.1, bevel=0.002), mat_metal("brass"))
    s.parts["mirrored"].transform = mat4_translate(-0.15, 0.25, 0) @ np.diag([-1.0, 1.0, 1.0, 1.0])
    s.add("crank", box(0.02, 0.02, 0.1), mat_metal("steel"), pos=(0.21, 0.1, 0))
    s.movable("crank", "crank", pivot=(0.2, 0.1, 0))
    s.movable("lens", "lens", pivot="lens")
    art = TextureCanvas(300, 120, bg=(0.9, 0.8, 0.6))
    art.text(0.5, 0.5, "OK", size_px=60)
    s.add("label", decal_plate(0.1, 0.04, facing="+z"), art.to_material("label"), pos=(0, 0.1, 0.151))
    for name, mesh, mat in procedural_bush():
        s.add(f"bush_{name}", mesh, mat, pos=(0.6, 0, 0))
    s.add_instances("bolts", [("head", cylinder(0.01, 0.02), mat_paint("red", (0.5, 0.1, 0.1)))], [mat4_translate(x, 0.21, -0.1) for x in (-0.1, 0.0, 0.1)], colors=[(1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1)])
    s.movable("bolts", "bolts", pivot=(0, 0.21, 0), parent="crank")
    s.animate("crank", "wind-loop", turn=("x", 360), seconds=1.5)
    s.animate("bolts", "wind-loop", slide=(0, 0.02, 0), scale=(1, 2, 1), start=0.25, back=True)
    s.animate("lens", "appear", scale=0.0, arrive=True, ease="spring")
    return s


@needs_validator
def test_awkward_scene_is_valid_gltf(tmp_path):
    s = _awkward_scene()
    files = [s.export(tmp_path / f"{n}.{ext}", merge=merge) for n, ext, merge in (("a", "glb", False), ("b", "glb", True), ("c", "gltf", False), ("d", "gltf", True))]
    files.append(simplify_scene(s, 0.2).export(tmp_path / "lod.glb", 128, merge=True))
    files.append(collision_scene(s).export(tmp_path / "collision.glb"))
    files.append(Scene("empty").export(tmp_path / "empty.glb"))
    _check(files)


@needs_validator
@pytest.mark.parametrize("script", ["examples/arcade_cabinet/model.py", "examples/gramophone/model.py"])
def test_showcases_are_valid_gltf(tmp_path, script):
    s = load_scene_script(ROOT / script)
    _check([s.export(tmp_path / "model.glb", merge=True), simplify_scene(s, 0.2).export(tmp_path / "lod2.glb", 512, merge=True)])
