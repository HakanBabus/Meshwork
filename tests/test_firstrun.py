"""The first minutes with Meshwork: the sample model, the self-check, and install instructions that really install Meshwork."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pytest

from meshwork import cli, firstrun
from meshwork.render import context

ROOT = Path(__file__).resolve().parents[1]


def _run(capsys, *argv: str) -> tuple[int, str]:
    with pytest.raises(SystemExit) as done:
        cli.main(list(argv))
    out = capsys.readouterr()
    return done.value.code, out.out + out.err


def _no_gpu(monkeypatch) -> None:
    def fail(**_):
        raise Exception("no display")

    monkeypatch.setattr(context, "_CTX", None)
    monkeypatch.setattr(context.moderngl, "create_context", fail)


def test_demo_writes_a_model_a_viewer_and_a_picture(tmp_path, capsys):
    code, text = _run(capsys, "demo", str(tmp_path / "demo"))
    assert code == 0 and "19,272 triangles" in text
    assert {"model.glb", "model.html", "hero.png", "model.py"} <= {p.name for p in (tmp_path / "demo").iterdir()}


def test_demo_still_gives_a_model_without_a_gpu(tmp_path, capsys, monkeypatch):
    _no_gpu(monkeypatch)
    code, text = _run(capsys, "demo", str(tmp_path / "demo"))
    assert code == 0 and "No picture: Meshwork needs OpenGL 3.3" in text
    assert (tmp_path / "demo" / "model.glb").exists() and not (tmp_path / "demo" / "hero.png").exists()


def test_demo_skips_path_tracing_without_a_gpu_driver(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(context, "is_software", lambda: True)
    monkeypatch.setattr("meshwork.Scene.photo", lambda *_, **__: pytest.fail("path traced on the processor"))
    code, _ = _run(capsys, "demo", str(tmp_path / "demo"))
    assert code == 0 and (tmp_path / "demo" / "hero.png").exists()


def test_doctor_reports_rendering_and_names_the_fix(capsys, monkeypatch):
    code, text = _run(capsys, "doctor")
    assert code == 0 and "OK    Rendering" in text
    _no_gpu(monkeypatch)
    monkeypatch.setattr(context.sys, "platform", "linux")
    code, text = _run(capsys, "doctor")
    assert code == 1 and "FAIL  Rendering" in text and "libegl1" in text


def test_the_demo_is_packed_into_the_wheel():
    wheel = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["hatch"]["build"]["targets"]["wheel"]
    source, target = next(iter(wheel["force-include"].items()))
    assert (ROOT / source).exists() and target == "meshwork/demo_model.py"
    assert firstrun._demo_script().exists()


def test_nothing_tells_people_to_install_the_unrelated_pypi_package():
    files = [*ROOT.glob("*.md"), *ROOT.glob("docs/*.md"), *ROOT.glob("skills/**/*.md"), *ROOT.glob("src/meshwork/**/*.py"), *ROOT.glob(".claude-plugin/*.json")]
    wrong = re.compile(r"(?<!Do not `)pip install \\?[\"']?meshwork|uvx (?:-q )?meshwork|\"args\": \[\"meshwork")
    assert [f.name for f in files if wrong.search(f.read_text(encoding="utf-8"))] == []


def test_the_plugin_points_at_a_real_command_and_skill():
    plugin = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    assert market["plugins"][0]["name"] == plugin["name"]
    assert plugin["mcpServers"]["meshwork"]["args"][-1] in scripts
    assert (ROOT / "skills" / "meshwork" / "SKILL.md").exists()
