"""Command-line interface (`meshwork`) for building, deep inspection, HD rendering, viewing, and MCP."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import webbrowser
from pathlib import Path

from . import __version__, collision_scene, inspect_mesh_file, load_scene_script, render_camera_shot, repair_mesh_file
from .docs_catalog import get_docs
from .firstrun import install_hint, run_demo, run_doctor
from .forge import explain, run_forge
from .io.viewer import write_html_viewer
from .render import ENVIRONMENT_NAMES
from .render.film import QUALITIES, SIZES
from .render.pathtracer import VIEWS

_RENDER_MODES = ["pbr", "part_id", "wireframe", "xray", "closeup", "isolate", "catalog", "slice", "minimap", "hero", "camera"]
_LIGHT_MODES = list(ENVIRONMENT_NAMES)


def _run_render(scene, args: argparse.Namespace, out_path: str) -> Path:
    if args.mode == "camera":
        if not args.eye or not args.target:
            raise ValueError("--mode camera requires --eye X Y Z and --target X Y Z")
        return render_camera_shot(
            scene,
            out_path,
            eye=args.eye,
            target=args.target,
            fov=args.fov,
            lighting=args.lighting,
            hide=args.hide,
            solo=args.solo,
            label=args.label or "CAMERA POV",
        )
    return scene.render(
        out_path,
        mode=args.mode,
        layout=args.layout,
        focus=args.focus,
        zoom=args.zoom,
        slice_axis=args.slice_axis,
        slice_pos=args.slice_pos,
        lighting=args.lighting,
        hide=args.hide,
        solo=args.solo,
        items=args.items,
    )


def cmd_build(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    scene = load_scene_script(args.script)
    t_build = time.perf_counter() - t0

    if args.audit or args.strict:
        rep = scene.audit(check_grounding=args.check_grounding)
        print(rep.to_compact_text(include_contacts=args.contacts))
        if args.strict and not rep.passed:
            return 2
    else:
        print(scene.summary(limit=0))

    if args.out:
        t1 = time.perf_counter()
        out_p = scene.export(args.out, merge=args.merge)
        print(f"EXPORTED: {out_p} ({out_p.stat().st_size / 1024:.1f} KB in {(time.perf_counter() - t1)*1000:.0f}ms)")
        if args.collision:
            shapes = collision_scene(scene)
            print(f"COLLISION: {shapes.export(out_p.with_stem(out_p.stem + '_collision'))} ({len(shapes.parts)} convex shapes)")
        if args.viewer:
            vp = write_html_viewer(out_p, html_path=args.viewer if isinstance(args.viewer, str) else None, title=scene.name)
            print(f"VIEWER:   {vp}")

    if args.render:
        t2 = time.perf_counter()
        rp = _run_render(scene, args, args.render)
        print(f"RENDERED: {rp} ({(time.perf_counter() - t2)*1000:.0f}ms)")

    print(f"BUILD_TIME: {t_build*1000:.0f}ms | TOTAL: {(time.perf_counter() - t0)*1000:.0f}ms")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    scene = _stands(load_scene_script(args.script), args.pose)
    rp = _run_render(scene, args, args.out)
    print(f"RENDERED: {rp} | mode={args.mode} lighting={args.lighting} | {(time.perf_counter() - t0)*1000:.0f}ms")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    scene = load_scene_script(args.script)
    rep = scene.audit(check_grounding=args.check_grounding)
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(rep.to_compact_text(include_contacts=args.contacts))
    return 2 if rep.error_count or (args.strict and rep.warning_count) else 0


def cmd_inspect(args: argparse.Namespace) -> int:
    scene = load_scene_script(args.script)
    if args.part:
        print(json.dumps(scene.query(args.part), indent=2))
    elif args.instances:
        print(json.dumps(scene.inspect_instances(args.instances), indent=2))
    elif args.region:
        x, y, z, r = args.region
        print(json.dumps(scene.inspect_region((x, y, z), r), indent=2))
    elif args.raycast:
        ox, oy, oz, dx, dy, dz = args.raycast
        print(json.dumps(scene.raycast((ox, oy, oz), (dx, dy, dz)), indent=2))
    elif args.measure:
        print(json.dumps(scene.measure(args.measure[0], args.measure[1]), indent=2))
    else:
        print(scene.summary())
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    glb = Path(args.glb)
    if not glb.exists():
        print(f"Error: GLB not found: {glb}", file=sys.stderr)
        return 1
    out = write_html_viewer(glb, html_path=args.out)
    print(f"VIEWER: {out.resolve()}")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


def cmd_docs(args: argparse.Namespace) -> int:
    print(get_docs(args.topic))
    return 0


def cmd_repair(args: argparse.Namespace) -> int:
    if args.check_only:
        print(json.dumps(inspect_mesh_file(args.input), indent=2))
        return 0
    out_p = args.out or str(Path(args.input).with_stem(Path(args.input).stem + "_repaired"))
    res = repair_mesh_file(args.input, out_p, solid_union=args.solid, thicken_open=args.thicken)
    print("BEFORE:", json.dumps(res["before"]))
    print("AFTER: ", json.dumps(res["after"]))
    return 0


def cmd_photo(args: argparse.Namespace) -> int:
    # A focused photo is a check, so it is quick unless told otherwise.
    args.size = args.size or ((960, 600) if args.focus else (1600, 1000))
    args.samples = args.samples or (32 if args.focus else 96)
    scene = _stands(load_scene_script(args.script), args.pose)
    out = scene.photo(
        args.out,
        view=args.view,
        lighting=args.lighting,
        resolution=tuple(args.size),
        samples=args.samples,
        eye=args.eye,
        target=args.target,
        fov=args.fov,
        focus=args.focus,
        zoom=args.zoom,
        fstop=args.fstop,
        exposure=args.exposure,
        hide=args.hide,
        solo=args.solo,
    )
    print(f"PHOTO: {out} ({scene.metadata['last_photo']['seconds']}s, {args.samples} samples)")
    return 0


def _stands(scene, pose: str | None):
    """The scene as it stands in a clip: `open` for its widest point, `open@0.4` for a time in seconds."""
    if not pose:
        return scene
    clip, _, at = pose.rpartition("@") if "@" in pose else (pose, "", "")
    return scene.posed(clip, float(at) if at else None)


def cmd_film(args: argparse.Namespace) -> int:
    size = tuple(int(x) for x in args.size.lower().split("x")) if "x" in args.size.lower() else args.size
    scene = load_scene_script(args.script)
    out = scene.film(args.out, size=size, quality=args.quality, fps=args.fps, lighting=args.lighting, audio=args.audio, only=args.only, progress=lambda line: print(line, file=sys.stderr, flush=True))
    did = scene.metadata["last_film"]
    if out.suffix.lower() == ".png":
        print(f"STORYBOARD: {out} ({len(args.only or scene.shots)} shots, {did['length']}s of film). Each row shows the start, middle, and end of a shot.")
    else:
        print(f"FILM: {out} ({did['length']}s, {did['size'][0]}x{did['size'][1]}, {did['pictures']} pictures in {did['seconds']}s)\nBOARD: {out.with_name(out.stem + '_board.png')}")
    return 0


def cmd_critique(args: argparse.Namespace) -> int:
    report = load_scene_script(args.script).critique()
    print(report.to_text(limit=20))
    return 0 if report.passed else 2


def cmd_forge(args: argparse.Namespace) -> int:
    code, message = run_forge(args.directory, ship=not args.check, fast=args.fast)
    print(message)
    return code


def cmd_demo(args: argparse.Namespace) -> int:
    print(run_demo(args.directory))
    if args.open:
        webbrowser.open((Path(args.directory) / "model.html").resolve().as_uri())
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    ok, text = run_doctor()
    print(text)
    return 0 if ok else 1


def cmd_mcp(_args: argparse.Namespace) -> int:
    try:
        from .mcp_server import main as mcp_main
    except ModuleNotFoundError as exc:
        print(f"The MCP server needs '{exc.name}'. {install_hint('mcp')}", file=sys.stderr)
        return 1

    mcp_main()
    return 0


def _add_render_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", default="pbr", choices=_RENDER_MODES)
    parser.add_argument("--layout", default="2x2", choices=["2x2", "3x2"])
    parser.add_argument("--lighting", default="studio", choices=_LIGHT_MODES)
    parser.add_argument("--focus", default=None, help="Part name, wildcard ('cottage_*'), InstanceGroup, or 'part.socket'")
    parser.add_argument("--zoom", type=float, default=1.0)
    parser.add_argument("--hide", nargs="+", default=None, help="Glob patterns of parts/instances to hide (e.g. roof_*)")
    parser.add_argument("--solo", nargs="+", default=None, help="Glob patterns of parts/instances to render solo")
    parser.add_argument("--items", nargs="+", default=None, help="Specific parts/instances/wildcards for --mode catalog")
    parser.add_argument("--eye", nargs=3, type=float, metavar=("X", "Y", "Z"), default=None)
    parser.add_argument("--target", nargs=3, type=float, metavar=("X", "Y", "Z"), default=None)
    parser.add_argument("--fov", type=float, default=42.0)
    parser.add_argument("--label", default="")
    parser.add_argument("--slice-axis", default="x", choices=["x", "y", "z"])
    parser.add_argument("--slice-pos", type=float, default=None)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="meshwork", description=f"Meshwork {__version__} — Agent-native 3D modeling CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pb = sub.add_parser("build", help="Run a modeling script, audit, render, and export")
    pb.add_argument("script", help="Path to Python modeling script")
    pb.add_argument("--out", "-o", help="Export model path (.glb/.gltf/.obj/.stl/.ply/.3mf/.usdz/.step)")
    pb.add_argument("--merge", action="store_true", help="Join GLB/glTF parts by material for fewer draw calls")
    pb.add_argument("--collision", action="store_true", help="Also write simple convex collision shapes for game engines")
    pb.add_argument("--render", "-r", help="Render diagnostic contact sheet PNG path")
    _add_render_flags(pb)
    pb.add_argument("--audit", action="store_true", help="Run spatial/topological audit")
    pb.add_argument("--strict", action="store_true", help="Fail on audit warnings or errors before writing outputs")
    pb.add_argument("--contacts", action="store_true", help="Include contact graph in audit")
    pb.add_argument("--check-grounding", action="store_true")
    pb.add_argument("--viewer", nargs="?", const=True, default=False, help="Also generate standalone HTML viewer")
    pb.set_defaults(func=cmd_build)

    pr = sub.add_parser("render", help="Render HD studio, isolated asset, catalog, camera POV, or diagnostic views")
    pr.add_argument("script", help="Path to Python modeling script")
    pr.add_argument("--out", "-o", required=True, help="Output PNG path")
    _add_render_flags(pr)
    pr.add_argument("--pose", help="Show an animation clip: 'open' at its widest point, 'open@0.4' at a time in seconds")
    pr.set_defaults(func=cmd_render)

    pa = sub.add_parser("audit", help="Run spatial + geometric audit on a modeling script")
    pa.add_argument("script")
    pa.add_argument("--contacts", action="store_true")
    pa.add_argument("--check-grounding", action="store_true")
    pa.add_argument("--json", action="store_true")
    pa.add_argument("--strict", action="store_true", help="Fail on audit warnings as well as errors")
    pa.set_defaults(func=cmd_audit)

    pi = sub.add_parser("inspect", help="Deep programmatic inspection: part, instances, region, raycast, measure")
    pi.add_argument("script")
    pi.add_argument("--part", default=None)
    pi.add_argument("--instances", default=None, help="Inspect an InstanceGroup (template dims, elevations, clearances)")
    pi.add_argument("--region", nargs=4, type=float, metavar=("X", "Y", "Z", "R"), default=None)
    pi.add_argument("--raycast", nargs=6, type=float, metavar=("OX", "OY", "OZ", "DX", "DY", "DZ"), default=None)
    pi.add_argument("--measure", nargs=2, metavar=("REF_A", "REF_B"), default=None)
    pi.set_defaults(func=cmd_inspect)

    pv = sub.add_parser("view", help="Generate (and optionally open) standalone HTML Three.js viewer for a GLB")
    pv.add_argument("glb", help="Path to .glb file")
    pv.add_argument("--out", "-o", default=None, help="Output HTML path")
    pv.add_argument("--open", action="store_true", help="Open in default browser")
    pv.set_defaults(func=cmd_view)

    pd = sub.add_parser("docs", help="Print API & craft-standard reference by topic")
    pd.add_argument("topic", nargs="?", default="overview")
    pd.set_defaults(func=cmd_docs)

    prep = sub.add_parser("repair", help="Inspect or repair any .glb/.stl/.obj mesh (0 holes, 0 zero-area tris, watertight!)")
    prep.add_argument("input", help="Input .glb/.gltf/.stl/.obj file")
    prep.add_argument("--out", "-o", default=None, help="Output repaired file path")
    prep.add_argument("--solid", action="store_true", help="Boolean-union all shells into 1 single print-ready Manifold3D solid")
    prep.add_argument("--thicken", type=float, default=0.001, help="Thickness (m) to solidify 0-thickness open sheets/decals")
    prep.add_argument("--check-only", action="store_true", help="Only print Meshy/STL mesh health metrics without saving")
    prep.set_defaults(func=cmd_repair)

    pf = sub.add_parser("forge", help="Guided build: checks brief, spec, mesh, craft, and review, then ships")
    pf.add_argument("directory", help="Build folder (created on first run)")
    pf.add_argument("--check", action="store_true", help="Run the gates without exporting")
    pf.add_argument("--fast", action="store_true", help="Draw evidence.png with the preview renderer, for slow computers. The final hero.png stays path traced")
    pf.set_defaults(func=cmd_forge)

    ph = sub.add_parser("photo", help="Path-trace a finished image (OpenGL 4.3)")
    ph.add_argument("script")
    ph.add_argument("--out", "-o", required=True)
    ph.add_argument("--view", default="hero", choices=list(VIEWS))
    ph.add_argument("--lighting", default="studio", choices=_LIGHT_MODES)
    ph.add_argument("--size", nargs=2, type=int, metavar=("W", "H"), help="Default 1600 1000, or 960 600 with --focus")
    ph.add_argument("--samples", type=int, help="Default 96, or 32 with --focus")
    ph.add_argument("--eye", nargs=3, type=float, metavar=("X", "Y", "Z"))
    ph.add_argument("--target", nargs=3, type=float, metavar=("X", "Y", "Z"))
    ph.add_argument("--fov", type=float, default=30.0)
    ph.add_argument("--focus", help="Part or group to frame")
    ph.add_argument("--zoom", type=float, default=1.0)
    ph.add_argument("--fstop", type=float, help="Depth of field, e.g. 2.8")
    ph.add_argument("--exposure", type=float, default=1.0)
    ph.add_argument("--hide", nargs="+")
    ph.add_argument("--solo", nargs="+")
    ph.add_argument("--pose", help="Show an animation clip: 'open' at its widest point, 'open@0.4' at a time in seconds")
    ph.set_defaults(func=cmd_photo)

    pm4 = sub.add_parser("film", help="Render the shots of a scene to a video, or to a storyboard picture")
    pm4.add_argument("script")
    pm4.add_argument("--out", "-o", required=True, help=".mp4, .mov, .gif, .webp, or .png for a quick storyboard")
    pm4.add_argument("--size", default="16:9", help=f"{', '.join(SIZES)}, or a size such as 1280x720")
    pm4.add_argument("--quality", default="good", choices=list(QUALITIES))
    pm4.add_argument("--fps", type=int, default=24)
    pm4.add_argument("--lighting", default="studio", choices=_LIGHT_MODES, help="For shots that do not name their own")
    pm4.add_argument("--audio", help="Music or voice to put under the film")
    pm4.add_argument("--only", nargs="+", type=int, metavar="SHOT", help="Render only these shots, counted from 1")
    pm4.set_defaults(func=cmd_film)

    pc = sub.add_parser("critique", help="Score craftsmanship out of 100")
    pc.add_argument("script")
    pc.set_defaults(func=cmd_critique)

    pe = sub.add_parser("demo", help="Build a finished sample model, to see what you get")
    pe.add_argument("directory", nargs="?", default="meshwork_demo", help="Output folder (default: meshwork_demo)")
    pe.add_argument("--open", action="store_true", help="Open the viewer in the default browser")
    pe.set_defaults(func=cmd_demo)

    po = sub.add_parser("doctor", help="Check what works on this machine and how to fix the rest")
    po.set_defaults(func=cmd_doctor)

    pm = sub.add_parser("mcp", help="Run Meshwork stdio MCP server")
    pm.set_defaults(func=cmd_mcp)
    return p


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        rc = args.func(args)
    except Exception as exc:
        if os.environ.get("MESHWORK_DEBUG"):
            raise
        script = getattr(args, "script", None)
        print("ERROR " + "\n  ".join(explain(exc, Path(script).resolve() if script else None)), file=sys.stderr)
        rc = 1
    raise SystemExit(rc)


def mcp_entry() -> None:
    """`meshwork-mcp`"""
    raise SystemExit(cmd_mcp(argparse.Namespace()))


if __name__ == "__main__":
    main()
