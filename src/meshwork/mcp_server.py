"""7-tool MCP Server (`meshwork-mcp`) with deep multi-scale visual/raycast inspection, persistent sessions & undo/redo."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import io
import json
import math
import tempfile
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:
    from mcp.server.fastmcp.exceptions import ToolError  # type: ignore[no-redef]
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

import meshwork as mw

from .docs_catalog import get_docs
from .forge import explain, run_forge
from .io.viewer import write_html_viewer
from .scene.scene import Scene


@dataclass
class _SceneSnapshot:
    scene: Scene
    namespace: dict[str, Any]


@dataclass
class _SessionState:
    scene: Scene = field(default_factory=lambda: Scene("session"))
    namespace: dict[str, Any] = field(default_factory=dict)
    undo_stack: list[_SceneSnapshot] = field(default_factory=list)
    redo_stack: list[_SceneSnapshot] = field(default_factory=list)
    revision: int = 0
    last_render_rev: int = -1
    render_dir: Path = field(default_factory=lambda: Path(tempfile.mkdtemp(prefix="meshwork_mcp_")))

    def snapshot(self) -> _SceneSnapshot:
        memo: dict[int, Any] = {}
        scene = copy.deepcopy(self.scene, memo)
        # Preserve top-level aliases to the scene and its parts in the snapshot.
        namespace = {key: memo.get(id(value), value) for key, value in self.namespace.items()}
        return _SceneSnapshot(scene, namespace)

    def restore(self, snapshot: _SceneSnapshot) -> None:
        self.scene = snapshot.scene
        self.namespace = snapshot.namespace

    def checkpoint(self, previous: _SceneSnapshot) -> None:
        self.undo_stack.append(previous)
        if len(self.undo_stack) > 15:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def undo(self) -> bool:
        if not self.undo_stack:
            return False
        self.redo_stack.append(self.snapshot())
        self.restore(self.undo_stack.pop())
        self.revision += 1
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        self.undo_stack.append(self.snapshot())
        self.restore(self.redo_stack.pop())
        self.revision += 1
        return True


class SessionManager:
    """Persistent in-memory scene sessions enabling ultra-fast incremental agent edits and deep inspection."""

    def __init__(self) -> None:
        self._sessions: dict[str, _SessionState] = {}

    def get(self, name: str = "default") -> _SessionState:
        if name not in self._sessions:
            self._sessions[name] = _SessionState(scene=Scene(name))
        return self._sessions[name]

    def _base_globals(self) -> dict[str, Any]:
        env: dict[str, Any] = {"math": math, "np": __import__("numpy")}
        for k in mw.__all__:
            env[k] = getattr(mw, k)
        return env

    def run_code(
        self,
        code: str,
        session: str = "default",
        mode: str = "replace",
        auto_audit: bool = True,
        strict: bool = False,
    ) -> str:
        st = self.get(session)
        t0 = time.perf_counter()
        previous = st.snapshot()
        try:
            if mode == "replace":
                ns = self._base_globals()
                ns["scene"] = Scene(session)
            else:
                ns = self._base_globals()
                ns.update(st.namespace)
                ns["scene"] = st.scene

            exec(compile(code, f"<meshwork:{session}>", "exec"), ns)

            if "build" in ns and callable(ns["build"]) and mode == "replace":
                res = ns["build"]()
                if isinstance(res, Scene):
                    ns["scene"] = res

            new_scene = ns.get("scene")
            if not isinstance(new_scene, Scene):
                raise RuntimeError("Script must populate `scene = Scene(...)` or return a Scene from `build()`.")

            report = new_scene.audit() if auto_audit or strict else None
            if strict and report is not None and not report.passed:
                st.restore(previous)
                return f"AUDIT REJECTED (rolled back to rev {st.revision})\n{report.to_compact_text()}"
            st.scene = new_scene
            st.namespace = {k: v for k, v in ns.items() if not k.startswith("__")}
            st.checkpoint(previous)
            st.revision += 1
        except (Exception, SystemExit) as exc:
            st.restore(previous)
            return f"ERROR (rolled back to rev {st.revision})\n" + "\n".join(explain(exc, f"<meshwork:{session}>", code))

        ms = (time.perf_counter() - t0) * 1000.0
        header = f"OK rev={st.revision} ({ms:.0f}ms)"
        if report is not None:
            return f"{header}\n{report.to_compact_text()}"
        return f"{header}\n{st.scene.summary()}"

    def inspect(
        self,
        action: str = "summary",
        target: str = "",
        target_b: str = "",
        params: dict[str, Any] | None = None,
        session: str = "default",
    ) -> str:
        st = self.get(session)
        sc = st.scene
        p = params or {}
        act = action.strip().lower()
        stale = "stale" if st.last_render_rev != st.revision else "fresh"
        if act == "summary":
            return f"[rev={st.revision} render={stale}]\n{sc.summary()}"
        if act == "audit":
            return f"[rev={st.revision} render={stale}]\n{sc.audit().to_compact_text(include_contacts=False)}"
        if act == "contacts":
            return f"[rev={st.revision} render={stale}]\n{sc.audit().to_compact_text(include_contacts=True)}"
        if act == "critique":
            return sc.critique().to_text(limit=12)
        if act == "part":
            return json.dumps(sc.query(target), indent=2)
        if act == "instances":
            return json.dumps(sc.inspect_instances(target), indent=2)
        if act == "region":
            center = p.get("center", [0.0, 0.0, 0.0])
            radius = float(p.get("radius", 5.0))
            return json.dumps(sc.inspect_region(center, radius), indent=2)
        if act == "raycast":
            origin = p.get("origin", [0.0, 2.0, 0.0])
            direction = p.get("direction", [0.0, 0.0, -1.0])
            ignore = p.get("ignore", ())
            return json.dumps(sc.raycast(origin, direction, ignore=ignore), indent=2)
        if act == "sockets":
            part = sc._resolve_part(target)
            out = {}
            for sname in part.mesh.list_sockets():
                sk = part.world_socket(sname)
                out[sname] = {
                    "origin": [round(float(x), 4) for x in sk.origin],
                    "normal": [round(float(x), 3) for x in sk.normal],
                }
            return json.dumps({"part": target, "sockets": out}, indent=2)
        if act == "measure":
            return json.dumps(sc.measure(target, target_b), indent=2)
        return "Unknown inspect action. Use: summary|audit|critique|contacts|part|instances|region|raycast|sockets|measure"

    def render(
        self,
        mode: str = "pbr",
        layout: str = "2x2",
        lighting: str = "studio",
        focus: str = "",
        zoom: float = 1.0,
        hide: list[str] | None = None,
        solo: list[str] | None = None,
        items: list[str] | None = None,
        eye: list[float] | None = None,
        target: list[float] | None = None,
        fov: float = 42.0,
        shots: list[dict[str, Any]] | None = None,
        slice_axis: str = "x",
        slice_pos: float | None = None,
        out_path: str = "",
        pose: str = "",
        session: str = "default",
    ) -> str:
        st = self.get(session)
        t0 = time.perf_counter()
        scene = st.scene
        if pose:
            clip, _, at = pose.rpartition("@") if "@" in pose else (pose, "", "")
            scene = scene.posed(clip, float(at) if at else None)
        target_p = Path(out_path) if out_path else (st.render_dir / f"{st.scene.name}_r{st.revision}_{mode}.png")
        if mode == "film":
            saved = st.scene.film(Path(out_path) if out_path else target_p.with_suffix(".png"), size=layout if ":" in layout else "16:9", quality="draft", lighting=lighting)
        elif mode == "photo":
            saved = scene.photo(
                target_p, eye=eye, target=target, fov=fov, focus=focus or None, zoom=zoom, lighting=lighting, hide=hide, solo=solo
            )
        elif mode == "camera":
            if not eye or not target:
                raise ValueError("mode='camera' requires `eye` and `target` 3D coordinates.")
            saved = scene.render_camera(
                target_p, eye=eye, target=target, fov=fov, lighting=lighting, hide=hide, solo=solo, label=focus or "CAMERA POV"
            )
        elif mode == "tour":
            if not shots:
                raise ValueError("mode='tour' requires `shots` list of {label, eye, target, ...} dicts.")
            saved = scene.render_tour(target_p, shots=shots, lighting=lighting)
        else:
            saved = scene.render(
                target_p,
                mode=mode,
                layout=layout,
                focus=focus or None,
                zoom=zoom,
                slice_axis=slice_axis,
                slice_pos=slice_pos,
                lighting=lighting,
                hide=hide,
                solo=solo,
                items=items,
            )
        st.last_render_rev = st.revision
        ms = (time.perf_counter() - t0) * 1000.0
        return f"RENDERED {saved.resolve()} | mode={mode} lighting={lighting} focus={focus or 'scene'} rev={st.revision} ({ms:.0f}ms)"

    def edit(
        self,
        action: str,
        part: str = "",
        params: dict[str, Any] | None = None,
        session: str = "default",
    ) -> str:
        st = self.get(session)
        p = params or {}
        act = action.strip().lower()
        if act == "undo":
            return f"UNDONE -> rev={st.revision}" if st.undo() else "Nothing to undo."
        if act == "redo":
            return f"REDONE -> rev={st.revision}" if st.redo() else "Nothing to redo."

        previous = st.snapshot()
        try:
            sc = st.scene
            if act == "move":
                sc._resolve_part(part).translate(float(p.get("dx", 0)), float(p.get("dy", 0)), float(p.get("dz", 0)))
            elif act == "rotate":
                sc._resolve_part(part).rotate(float(p.get("rx", 0)), float(p.get("ry", 0)), float(p.get("rz", 0)))
            elif act == "delete":
                if not sc.remove(part):
                    raise KeyError(f"Part '{part}' not found")
            elif act == "attach":
                sc.attach(
                    part,
                    str(p.get("child_socket", "bottom")),
                    str(p["target"]),
                    str(p.get("target_socket", "top")),
                    offset=p.get("offset", (0, 0, 0)),
                    twist_deg=float(p.get("twist_deg", 0.0)),
                    embed=float(p.get("embed", 0.0)),
                )
            elif act == "seat_on":
                sc.seat_on(
                    part,
                    target=p.get("target"),
                    x=p.get("x"),
                    z=p.get("z"),
                    sink=float(p.get("sink", 0.0)),
                    align_normal=float(p.get("align_normal", 0.0)),
                )
            elif act == "ground_all":
                sc.ground_all(float(p.get("y", 0.0)))
            elif act == "material":
                fn_name = str(p.get("preset", "mat_solid"))
                fn = getattr(mw, fn_name, None)
                if fn is None or not fn_name.startswith("mat_"):
                    raise ValueError(f"Unknown material preset '{fn_name}'")
                m_kwargs = {k: v for k, v in p.items() if k != "preset"}
                sc._resolve_part(part).material = fn(**m_kwargs)
            else:
                raise ValueError(f"Unknown edit action '{action}'")
            report = sc.audit()
            st.checkpoint(previous)
            st.revision += 1
        except Exception as exc:
            st.restore(previous)
            return f"EDIT ERROR (rolled back): {exc}"

        return f"EDITED {action}({part}) rev={st.revision}\n{report.to_compact_text()}"

    def export(self, out_path: str, write_viewer: bool = False, session: str = "default", strict: bool = False) -> str:
        st = self.get(session)
        t0 = time.perf_counter()
        if strict:
            report = st.scene.audit()
            if not report.passed:
                return f"EXPORT BLOCKED by audit\n{report.to_compact_text()}"
        saved = st.scene.export(out_path)
        kb = saved.stat().st_size / 1024.0
        msg = f"EXPORTED {saved.resolve()} ({kb:.1f} KB in {(time.perf_counter() - t0)*1000:.0f}ms)"
        if write_viewer and saved.suffix.lower() == ".glb":
            vp = write_html_viewer(saved, title=st.scene.name)
            msg += f"\nVIEWER {vp.resolve()}"
        return msg


_MANAGER = SessionManager()
mcp = _MCPServer(
    "meshwork",
    instructions="Builds finished 3D models. Start with `forge`. Tool output is for you: never paste or retell logs, scores, or JSON to the user. Give short, plain sentences about the model, then the picture and the files.",
)

# OpenGL belongs to the thread that created it, and sessions are not thread-safe. So all work runs on this one thread, in order.
_ENGINE = ThreadPoolExecutor(max_workers=1, thread_name_prefix="meshwork")


async def _run(job: Callable[..., str], *args: Any, **kwargs: Any) -> str:
    """Run one tool call on the engine thread. Errors reach the agent as text, and prints never touch the protocol."""

    def work() -> str:
        said = io.StringIO()
        try:
            with contextlib.redirect_stdout(said), warnings.catch_warnings(record=True) as heard:
                warnings.simplefilter("always", UserWarning)
                out = job(*args, **kwargs)
        except (Exception, SystemExit) as exc:
            raise ToolError("\n".join(explain(exc))) from exc
        out += "".join(f"\nNOTE: line {w.lineno}: {w.message}" for w in heard[:4] if issubclass(w.category, UserWarning))
        text = said.getvalue().strip()
        return f"{out}\nPRINTED: {text[:600]}{'...' if len(text) > 600 else ''}" if text else out

    return await asyncio.get_running_loop().run_in_executor(_ENGINE, work)


@mcp.tool()
async def scene_run(code: str, session: str = "default", mode: str = "replace", auto_audit: bool = True, strict: bool = False) -> str:
    """Execute Meshwork Python (`replace` or `patch`). Strict mode also rolls back scene edits on audit warnings or errors."""
    return await _run(_MANAGER.run_code, code=code, session=session, mode=mode, auto_audit=auto_audit, strict=strict)


@mcp.tool()
async def scene_inspect(
    action: str = "summary",
    target: str = "",
    target_b: str = "",
    params: dict[str, Any] | None = None,
    session: str = "default",
) -> str:
    """Deep spatial inspection: summary | audit | critique | contacts | part | instances | region | raycast | sockets | measure."""
    return await _run(_MANAGER.inspect, action=action, target=target, target_b=target_b, params=params, session=session)


@mcp.tool()
async def scene_render(
    mode: str = "pbr",
    layout: str = "2x2",
    lighting: str = "studio",
    focus: str = "",
    zoom: float = 1.0,
    hide: list[str] | None = None,
    solo: list[str] | None = None,
    items: list[str] | None = None,
    eye: list[float] | None = None,
    target: list[float] | None = None,
    fov: float = 42.0,
    shots: list[dict[str, Any]] | None = None,
    slice_axis: str = "x",
    slice_pos: float | None = None,
    out_path: str = "",
    pose: str = "",
    session: str = "default",
) -> str:
    """Render HD GPU visual checks: pbr | part_id | wireframe | xray | closeup | isolate | catalog | slice | minimap | hero | camera | tour | photo (path traced, final quality) | film (the shots of the scene: a storyboard by default, a draft video when out_path ends in .mp4, layout "9:16" for a tall one). `pose="open"` or "open@0.4" shows an animation clip. Lighting: studio, studio_dark, studio_white, daylight, overcast, golden_hour, evening, night_stadium."""
    return await _run(
        _MANAGER.render,
        mode=mode,
        layout=layout,
        lighting=lighting,
        focus=focus,
        zoom=zoom,
        hide=hide,
        solo=solo,
        items=items,
        eye=eye,
        target=target,
        fov=fov,
        shots=shots,
        slice_axis=slice_axis,
        slice_pos=slice_pos,
        out_path=out_path,
        pose=pose,
        session=session,
    )


@mcp.tool()
async def scene_edit(
    action: str,
    part: str = "",
    params: dict[str, Any] | None = None,
    session: str = "default",
) -> str:
    """Surgical scene edit without rewriting code: move | rotate | attach | seat_on | material | delete | ground_all | undo | redo."""
    return await _run(_MANAGER.edit, action=action, part=part, params=params, session=session)


@mcp.tool()
async def scene_export(out_path: str, write_viewer: bool = False, session: str = "default", strict: bool = False) -> str:
    """Export the scene (.glb/.gltf/.obj/.stl/.ply/.3mf/.usdz/.step). Strict mode blocks output on audit warnings or errors."""
    return await _run(_MANAGER.export, out_path=out_path, write_viewer=write_viewer, session=session, strict=strict)


@mcp.tool()
async def scene_docs(topic: str = "overview") -> str:
    """On-demand API & high-craft reference: overview | craft | primitives | curves | modifiers | materials | kits | sockets | animation | terrain | control | examples."""
    return await _run(get_docs, topic)


@mcp.tool()
async def forge(directory: str, fast: bool = False) -> str:
    """Start here for a finished model. Checks one build folder gate by gate and returns the single NEXT step. Call until SHIPPED. `fast` reviews with quick previews, for slow computers."""
    return (await _run(lambda: run_forge(directory, fast=fast)[1]))


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
