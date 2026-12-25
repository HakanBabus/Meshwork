"""Regression tests for the showcase scenes and their spatial audit results."""

from __future__ import annotations

from pathlib import Path

import pytest

from meshwork import load_scene_script

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("script_rel", "check_grounding", "min_parts"),
    [
        ("examples/pickaxe.py", True, 18),
        ("examples/tennis_racket.py", True, 14),
        ("examples/alpine_map.py", False, 25),
        ("examples/football_stadium.py", False, 20),
        ("examples/msi_thin_15.py", True, 33),
        ("examples/table_tennis_hall.py", False, 99),
        ("examples/chronograph/model.py", True, 30),
        ("examples/arcade_cabinet/model.py", True, 25),
        ("examples/blossom_shrine/model.py", True, 30),
        ("examples/living_room/model.py", True, 100),
        ("examples/gramophone/model.py", True, 120),
        ("examples/lighthouse/model.py", True, 45),
        ("examples/fishing_boat/model.py", True, 30),
    ],
)
def test_showcase_audit_passes(script_rel: str, check_grounding: bool, min_parts: int):
    scene = load_scene_script(ROOT / script_rel)
    assert len(scene.parts) >= min_parts
    rep = scene.audit(check_grounding=check_grounding)
    assert rep.passed, rep.to_compact_text(include_contacts=True)
    if script_rel == "examples/tennis_racket.py":
        assert rep.dims_whd[1] == pytest.approx(27 * 0.0254, abs=1e-8)
