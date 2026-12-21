"""Regression tests ensuring all 3 showcase assets build fast and pass spatial audit cleanly."""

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
    ],
)
def test_showcase_audit_passes(script_rel: str, check_grounding: bool, min_parts: int):
    scene = load_scene_script(ROOT / script_rel)
    assert len(scene.parts) >= min_parts
    rep = scene.audit(check_grounding=check_grounding)
    assert rep.passed, rep.to_compact_text(include_contacts=True)
