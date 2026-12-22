"""Comprehensive pytest suite for Meshwork core, geometry, sockets, auditor, exporter, renderer, and MCP."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh

from meshwork import (
    Curve3D,
    MeshData,
    Profile2D,
    SDF,
    Scene,
    TerrainField,
    box,
    capsule,
    csg_hull,
    csg_subtract,
    csg_union,
    cylinder,
    deform_bend,
    deform_bulge,
    deform_taper,
    displace,
    loft_along_curve,
    mat_bark,
    mat_foliage,
    mat_forged_steel,
    mat_stone,
    mat_wood,
    revolve,
    roof_gable,
    subdivide,
    sweep,
    torus,
    write_html_viewer,
)
from meshwork.mcp_server import SessionManager


def test_primitives_watertight_and_bounds():
    b = box(2.0, 1.0, 0.5, bevel=0.06, bevel_segs=2)
    assert b.is_watertight
    assert np.allclose(b.size, [2.0, 1.0, 0.5], atol=0.02)

    c = cylinder(0.3, 1.2, radius_top=0.2, bevel=0.02)
    assert c.is_watertight
    assert abs(c.size[1] - 1.2) < 1e-3

    cap = capsule(0.2, 1.0)
    assert cap.is_watertight
    assert abs(cap.size[1] - 1.0) < 1e-2

    t = torus(0.5, 0.1, plane="xy")
    assert t.is_watertight


def test_curves_sweep_loft_revolve_csg():
    # S-curved sweep via parallel transport frames (no twists/flips)
    c = Curve3D.catmull_rom([(0, 0, 0), (0.04, 0.3, 0), (-0.03, 0.65, 0), (0, 0.9, 0)], samples=28)
    m = sweep(Profile2D.ellipse(0.02, 0.03, 20), c, scale_fn=lambda t: 1.0 + 0.15 * math.sin(t * math.pi))
    assert m.is_watertight
    assert "start" in m.sockets and "end" in m.sockets

    # Loft morphing octagon -> circle -> diamond
    c2 = Curve3D.line((0, 0, 0), (0, 0.5, 0), samples=12)
    ml = loft_along_curve(c2, [(0.0, Profile2D.octagon(0.08)), (0.5, Profile2D.circle(0.05)), (1.0, Profile2D.diamond(0.06, 0.04))])
    assert ml.is_watertight

    # Revolve turned pommel
    mr = revolve([(0.01, 0.0), (0.04, 0.02), (0.025, 0.08), (0.03, 0.12)], segments=24)
    assert mr.is_watertight

    # Manifold3D CSG subtract & hull
    base = box(0.2, 0.2, 0.2, bevel=0.01)
    hole = cylinder(0.05, 0.3)
    cut = csg_subtract(base, hole)
    assert cut.is_watertight
    assert cut.volume < base.volume

    hl = csg_hull(box(0.1, 0.1, 0.1), box(0.1, 0.1, 0.1).translate(0.2, 0.2, 0))
    assert hl.is_watertight


@pytest.mark.parametrize("operation", [csg_subtract, csg_union])
def test_csg_rejects_empty_operand(operation):
    empty = MeshData(vertices=np.empty((0, 3)), faces=np.empty((0, 3), dtype=np.int32))
    with pytest.raises(ValueError, match="nonempty manifold solid"):
        operation(box(), empty)


def test_csg_repairs_inconsistent_operand_winding():
    base, cutter = box(), cylinder(0.15, 2.0)
    cutter.faces[0] = cutter.faces[0, ::-1]
    result = csg_subtract(base, cutter)
    assert result.topology_stats()["watertight"]
    assert result.volume == pytest.approx(base.volume - cylinder(0.15, 1.0).volume, abs=1e-6)


@pytest.mark.parametrize("order", [("outer", "inner"), ("inner", "outer")])
def test_audit_detects_containment_in_either_part_order(order):
    scene = Scene("embedded part")
    meshes = {"outer": box(2, 2, 2), "inner": box(1, 1, 1)}
    for name in order:
        scene.add(name, meshes[name])
    assert any(issue.code == "UNINTENDED_OVERLAP" for issue in scene.audit().issues)
    scene.allow_overlap("outer", "inner")
    assert scene.audit().passed


def test_modifiers_subdiv_displace_sdf():
    b = box(0.4, 0.4, 0.4)
    sub = subdivide(b, levels=1, crease_angle=40.0)
    assert sub.triangle_count == b.triangle_count * 4
    assert sub.is_watertight

    disp = displace(sub, strength=0.01, scale=8.0, kind="hammered", seed=5)
    assert disp.triangle_count == sub.triangle_count

    bent = deform_bend(deform_bulge(deform_taper(cylinder(0.05, 0.5), end_scale=0.7), amount=0.2), angle_deg=25.0)
    assert bent.triangle_count > 0

    sdf_mesh = (
        SDF.sphere(0.25)
        .smooth_union(SDF.capsule((0, 0, 0), (0.35, 0, 0), 0.12), k=0.06)
        .to_mesh((-0.4, -0.4, -0.4), (0.6, 0.4, 0.4), resolution=22)
    )
    assert sdf_mesh.triangle_count > 100


def test_sockets_attach_and_spatial_auditor():
    sc = Scene("socket_test")
    shaft = sc.add("shaft", cylinder(0.03, 0.6), material=mat_wood("ash"))
    head = sc.add("head", box(0.3, 0.08, 0.08, bevel=0.01), material=mat_forged_steel())
    sc.attach(head, "bottom", shaft, "top", embed=0.005)
    sc.ground_all(0.0)

    rep = sc.audit(check_grounding=True)
    assert rep.passed, rep.to_compact_text(include_contacts=True)

    # Measure exact total height (~0.6 + 0.08 - 0.005 = 0.675)
    meas = sc.measure("shaft.bottom", "head.top")
    assert abs(meas["distance_m"] - 0.675) < 0.005

    # Now add a deliberately floating part -> auditor MUST detect FLOATING!
    sc.add("ghost", box(0.05, 0.05, 0.05), pos=(0.5, 0.5, 0.0))
    rep2 = sc.audit()
    assert not rep2.passed
    assert any(iss.code == "FLOATING" and iss.part == "ghost" for iss in rep2.issues)


def test_terrain_erosion_scatter_export_and_render(tmp_path: Path):
    t = TerrainField(size_x=24, size_z=24, resolution=40, height_scale=3.5, seed=7).erode(iterations=15)
    t.carve_river([(-12, 0), (0, 2), (12, -1)], width=3.0, depth=1.2)
    t.carve_road([(-10, -8), (0, -4), (10, 6)], width=2.0)
    pad_y = t.flatten_pad(-5.0, -5.0, radius=2.5)
    assert abs(t.elevation_at(-5.0, -5.0) - pad_y) < 0.05

    sc = Scene("mini_map")
    sc.add_terrain(t, add_water=True)
    hut = sc.add("hut", box(2.0, 1.5, 2.0, bevel=0.04), material=mat_stone("plaster"))
    sc.seat_on(hut, x=-5.0, z=-5.0, sink=0.1)
    roof = sc.add("hut_roof", roof_gable(2.0, 2.0, 1.0), material=mat_stone("slate_roof"))
    sc.attach(roof, "bottom", hut, "top")

    tree_tpl = [
        ("trunk", cylinder(0.12, 1.4, radius_top=0.08, center=False), mat_bark()),
        ("canopy", cylinder(0.75, 2.0, radius_top=0.05, center=False).translate(0, 1.0, 0), mat_foliage("pine")),
    ]
    grp = sc.scatter_on_terrain("trees", tree_tpl, count=12, min_spacing=2.0, seed=13)
    assert grp.instance_count >= 5

    # Export GLB & verify reload with trimesh
    glb = sc.export(tmp_path / "mini_map.glb")
    assert glb.exists() and glb.stat().st_size > 10_000
    reloaded = trimesh.load(str(glb))
    assert isinstance(reloaded, trimesh.Scene)

    # Interactive HTML viewer
    html = write_html_viewer(glb, tmp_path / "mini_map.html")
    assert html.exists() and "GLTFLoader" in html.read_text(encoding="utf-8")

    # Headless GPU renders: PBR, Part-ID, Minimap, Closeup
    for mode, extra in [
        ("pbr", {"layout": "2x2"}),
        ("part_id", {"layout": "2x2"}),
        ("wireframe", {"layout": "2x2"}),
        ("closeup", {"focus": "hut"}),
        ("minimap", {}),
    ]:
        png = sc.render(tmp_path / f"render_{mode}.png", mode=mode, **extra)
        assert png.exists() and png.stat().st_size > 5_000


def test_mcp_session_run_edit_undo_and_render(tmp_path: Path):
    mgr = SessionManager()
    code = """
scene = Scene("mcp_prop")
base = scene.add("base", cylinder(0.04, 0.25, bevel=0.005), material=mat_wood("walnut"))
cap = scene.add("cap", sphere(0.05), material=mat_metal("brass"))
scene.attach(cap, "bottom", base, "top", embed=0.004)
scene.ground_all(0.0)
"""
    res = mgr.run_code(code, session="t1")
    assert "OK rev=1" in res and "AUDIT [PASS]" in res

    # Surgical edit + undo
    ed = mgr.edit("move", part="cap", params={"dy": 0.25}, session="t1")
    assert "FLOATING" in ed
    blocked = tmp_path / "blocked.glb"
    assert "EXPORT BLOCKED" in mgr.export(str(blocked), session="t1", strict=True)
    assert not blocked.exists()
    un = mgr.edit("undo", session="t1")
    assert "UNDONE" in un
    aud = mgr.inspect("audit", session="t1")
    assert "AUDIT [PASS]" in aud

    # Render + export via session manager
    r_msg = mgr.render(mode="pbr", out_path=str(tmp_path / "mcp.png"), session="t1")
    assert "RENDERED" in r_msg and (tmp_path / "mcp.png").exists()
    e_msg = mgr.export(str(tmp_path / "mcp.glb"), write_viewer=True, session="t1", strict=True)
    assert "EXPORTED" in e_msg and (tmp_path / "mcp.glb").exists() and (tmp_path / "mcp.html").exists()

    # Rollback on syntax/runtime error
    err = mgr.run_code("1 / 0", session="t1", mode="patch")
    assert "rolled back" in err


def test_mcp_rejected_patch_preserves_revision_and_scene_history():
    mgr = SessionManager()
    assert "OK rev=1" in mgr.run_code("base = scene.add('base', box())", strict=True)
    mgr.edit("move", part="base", params={"dx": 1})
    assert mgr.edit("undo") == "UNDONE -> rev=3"

    rejected = mgr.run_code("base.translate(2, 0, 0)\nscene.add('open', plane(1, 1))", mode="patch", strict=True)
    assert "AUDIT REJECTED (rolled back to rev 3)" in rejected and "OPEN_EDGES" in rejected
    assert set(mgr.get().scene.parts) == {"base"}
    assert mgr.get().scene.parts["base"].center[0] == 0.0
    assert mgr.edit("redo") == "REDONE -> rev=4"
    assert mgr.get().scene.parts["base"].center[0] == 1.0

    failed = mgr.run_code("base.translate(4, 0, 0)\n1/0", mode="patch")
    assert "ERROR (rolled back to rev 4)" in failed
    assert mgr.edit("redo") == "Nothing to redo."
    assert "OK rev=5" in mgr.run_code("base.translate(1, 0, 0)", mode="patch", strict=True)
    assert mgr.get().scene.parts["base"].center[0] == 2.0
