"""Command-line interface (`meshwork` v0.2.1) for building, deep inspection, HD rendering, viewing, and MCP."""

from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from pathlib import Path

from . import inspect_mesh_file, load_scene_script, render_camera_shot, repair_mesh_file
from .docs_catalog import get_docs
from .io.viewer import write_html_viewer

_RENDER_MODES = ["pbr", "part_id", "wireframe", "xray", "closeup", "isolate", "catalog", "slice", "minimap", "hero", "camera"]
_LIGHT_MODES = ["studio", "daylight", "golden_hour", "night_stadium"]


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

    if args.audit:
        rep = scene.audit(check_grounding=args.check_grounding)
        print(rep.to_compact_text(include_contacts=args.contacts))
    else:
        print(scene.summary())

    if args.out:
        t1 = time.perf_counter()
        out_p = scene.export(args.out)
        print(f"EXPORTED: {out_p} ({out_p.stat().st_size / 1024:.1f} KB in {(time.perf_counter() - t1)*1000:.0f}ms)")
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
    scene = load_scene_script(args.script)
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
    return 0 if rep.error_count == 0 else 2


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


def cmd_mcp(_args: argparse.Namespace) -> int:
    from .mcp_server import main as mcp_main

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
    p = argparse.ArgumentParser(prog="meshwork", description="Meshwork v0.2.1 — Agent-native 3D modeling CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pb = sub.add_parser("build", help="Run a modeling script, audit, render, and export")
    pb.add_argument("script", help="Path to Python modeling script")
    pb.add_argument("--out", "-o", help="Export model path (.glb/.gltf/.obj/.stl/.ply)")
    pb.add_argument("--render", "-r", help="Render diagnostic contact sheet PNG path")
    _add_render_flags(pb)
    pb.add_argument("--audit", action="store_true", help="Run spatial/topological audit")
    pb.add_argument("--contacts", action="store_true", help="Include contact graph in audit")
    pb.add_argument("--check-grounding", action="store_true")
    pb.add_argument("--viewer", nargs="?", const=True, default=False, help="Also generate standalone HTML viewer")
    pb.set_defaults(func=cmd_build)

    pr = sub.add_parser("render", help="Render HD studio, isolated asset, catalog, camera POV, or diagnostic views")
    pr.add_argument("script", help="Path to Python modeling script")
    pr.add_argument("--out", "-o", required=True, help="Output PNG path")
    _add_render_flags(pr)
    pr.set_defaults(func=cmd_render)

    pa = sub.add_parser("audit", help="Run spatial + geometric audit on a modeling script")
    pa.add_argument("script")
    pa.add_argument("--contacts", action="store_true")
    pa.add_argument("--check-grounding", action="store_true")
    pa.add_argument("--json", action="store_true")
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

    pm = sub.add_parser("mcp", help="Run Meshwork stdio MCP server")
    pm.set_defaults(func=cmd_mcp)
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    rc = args.func(args)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
