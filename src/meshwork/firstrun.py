"""`meshwork demo` and `meshwork doctor`: see a finished model, or find out what is missing, before any setup."""

from __future__ import annotations

import importlib.util
import platform
import sys
import time
from pathlib import Path

from . import __version__

REPO = "https://github.com/HakanBabus/Meshwork"
# The name `meshwork` on PyPI belongs to another project, so every install hint has to point at the repository.
RUN = f"uvx -q --from git+{REPO} meshwork"


def install_hint(module: str) -> str:
    """How to add an optional package to whichever Python is running Meshwork."""
    return f"With uvx, add `--with {module}`. In a clone, run `uv sync --all-extras`. Otherwise: pip install {module}"


def _demo_script() -> Path:
    packed = Path(__file__).with_name("demo_model.py")  # placed here when the wheel is built
    return packed if packed.exists() else Path(__file__).parents[2] / "examples" / "arcade_cabinet" / "model.py"


def run_demo(directory: str | Path) -> str:
    """Build the arcade cabinet and write the model, a viewer, and a picture. Without a GPU the picture is left out."""
    from . import load_scene_script
    from .io.viewer import write_html_viewer
    from .render.context import is_software, supports_path_tracing

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    source = _demo_script()
    t0 = time.perf_counter()
    scene = load_scene_script(source)
    glb = scene.export(root / "model.glb", merge=True)
    write_html_viewer(glb, title="Arcade cabinet")
    built = time.perf_counter() - t0
    (root / "model.py").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    lines = [f"{glb.resolve()}  {scene.total_triangles():,} triangles, {built:.1f}s", f"{(root / 'model.html').resolve()}  open it in a browser"]
    try:
        hero = root / "hero.png"
        if supports_path_tracing() and not is_software():
            scene.photo(hero, lighting="studio_dark")
        else:
            scene.render(hero, mode="hero", lighting="studio_dark")
        lines.append(f"{hero.resolve()}  the finished picture")
    except RuntimeError as exc:
        lines.append(f"No picture: {exc}")
    lines.append(f"{(root / 'model.py').resolve()}  the script behind it")
    return "\n".join([*lines, "Next: ask your agent for a model of your own, or start one with `meshwork forge my_model`."])


def run_doctor() -> tuple[bool, str]:
    """What works on this machine and how to fix the rest. The flag is False when nothing can be rendered."""
    lines = [f"Meshwork {__version__}, Python {platform.python_version()}, {platform.system()} {platform.machine()}"]
    ok = True
    try:
        from .render.context import get_context, is_software

        ctx = get_context()
        lines.append(f"OK    Rendering: {ctx.info['GL_RENDERER']}, OpenGL {ctx.version_code // 100}.{ctx.version_code // 10 % 10}")
        if is_software():
            lines.append("NOTE  No GPU in use: everything works, but path-traced pictures take minutes.")
        elif ctx.version_code >= 430:
            lines.append("OK    Path-traced pictures")
        else:
            lines.append("NOTE  Path-traced pictures need OpenGL 4.3. The faster preview renderer is used instead.")
    except RuntimeError as exc:
        ok = False
        lines.append(f"FAIL  Rendering: {exc}")
    from .render.film import find_ffmpeg

    if find_ffmpeg():
        lines.append("OK    Films: FFmpeg found")
    else:
        lines.append(f"NOTE  Films as .mp4 need FFmpeg; .gif works without it. {install_hint('imageio-ffmpeg')}")
    if importlib.util.find_spec("mcp"):
        lines.append("OK    MCP server: meshwork-mcp")
    else:
        lines.append(f"NOTE  The MCP server is optional and not installed. {install_hint('mcp')}")
    if not ok:
        lines.append("Building and exporting models still works. `meshwork forge` needs rendering for its review.")
    if sys.version_info >= (3, 14):
        lines.append("NOTE  Meshwork is tested on Python 3.11 to 3.13.")
    return ok, "\n".join(lines)
