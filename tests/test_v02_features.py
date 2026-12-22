"""Tests for Meshwork v0.2.1 deep inspection, hardware instancing colors, TextureCanvas, kits, and raycast."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pygltflib import GLTF2

from meshwork import (
    Scene,
    TextureCanvas,
    box,
    cone,
    cylinder,
    decal_plate,
    football_goal_assembly,
    make_football_pitch_material,
    mat4_trs,
    mat_metal,
    mat_solid,
    plane,
    procedural_oak_tree,
    procedural_pine_tree,
    repair_mesh_file,
    revolve,
    stadium_seat_mesh,
    string_lattice,
)
from meshwork.cli import main
from meshwork.core.math3d import mat4_translate
from meshwork.render.sheets import _get_renderer


def test_texture_canvas_and_kits():
    c = TextureCanvas(256, 128, bg=(0.1, 0.2, 0.4)).rect(0.1, 0.1, 0.9, 0.9, fill=(0.8, 0.2, 0.2)).text(0.5, 0.5, "GO")
    mat = c.to_material("banner", bump_strength=1.2)
    arrs = mat.get_texture_arrays()
    assert arrs is not None and arrs[0].shape == (128, 256, 3)

    pitch_mat = make_football_pitch_material(width_px=512, height_px=360)
    assert pitch_mat.get_texture_arrays()[0].shape == (360, 512, 3)

    frame, net = football_goal_assembly()
    assert frame.triangle_count > 100 and net.triangle_count > 100

    pine = procedural_pine_tree(height=6.0, seed=1)
    oak = procedural_oak_tree(height=6.5, seed=2)
    assert len(pine) == 2 and pine[0][1].triangle_count > 200 and pine[1][1].triangle_count > 200
    assert len(oak) == 2 and oak[0][1].triangle_count > 100 and oak[1][1].triangle_count > 200


def test_texture_cache_separates_materials_that_share_albedo(tmp_path: Path):
    renderer = _get_renderer()
    first = TextureCanvas(32, 32).to_material("first")
    second = TextureCanvas(32, 32).to_material("second")
    albedo, mr, normal = first.get_texture_arrays()
    second.custom_textures = (albedo, np.zeros_like(mr), normal)

    try:
        first_gpu = renderer._get_or_upload_textures(first)
        second_gpu = renderer._get_or_upload_textures(second)
        assert first_gpu is renderer._get_or_upload_textures(first)
        assert first_gpu[1].read() != second_gpu[1].read()
        scene = Scene("texture cache lifetime")
        scene.add("cube", box(), material=first)
        scene.render(tmp_path / "textured.png", mode="hero")
        assert not renderer._tex_cache
    finally:
        renderer._release_textures()


def test_hardware_instancing_colors_isolate_catalog_raycast_tour(tmp_path: Path):
    sc = Scene("v02_inspection_test")
    sc.add("floor", plane(20.0, 20.0, y=0.0), material=mat_solid("gnd", (0.3, 0.4, 0.3)), tags={"ground"})
    sc.add("roof_cap", box(8.0, 0.4, 8.0).translate(0.0, 4.0, 0.0), material=mat_metal("steel"))
    sc.add("wall_box", box(2.0, 2.0, 2.0, bevel=0.05).translate(0.0, 1.0, 0.0), material=mat_solid("wall", (0.7, 0.6, 0.5)))

    seat = stadium_seat_mesh()
    xforms = [mat4_translate(x, 0.0, 4.0) for x in np.linspace(-3.0, 3.0, 12)]
    cols = [(0.1, 0.3, 0.8, 1.0) if i % 2 == 0 else (0.95, 0.95, 0.95, 1.0) for i in range(12)]
    sc.add_instances("seats", [("seat", seat, mat_solid("s", (1, 1, 1)))], xforms, colors=cols)
    sc.add_instances("pines", procedural_pine_tree(height=5.0), [mat4_translate(-6.0, 0.0, -5.0), mat4_translate(6.0, 0.0, -5.0)])

    # Programmatic inspection: instances, region, raycast
    inst_info = sc.inspect_instances("seats")
    assert inst_info["count"] == 12 and inst_info["has_per_instance_colors"]

    reg = sc.inspect_region((0.0, 1.0, 0.0), radius=3.0)
    assert any(p["part"] == "wall_box" for p in reg["parts"])

    # Raycast from (0, 1, 8) toward -Z must hit wall_box at z=+1 -> distance = 7.0m
    hit = sc.raycast((0.0, 1.0, 8.0), (0.0, 0.0, -1.0))
    assert hit["hit"] and hit["part"] == "wall_box" and abs(hit["distance_m"] - 7.0) < 0.05

    # Visual deep inspection modes: isolate, catalog, hide=["roof_*"], camera, tour
    p_iso = sc.render(tmp_path / "iso_pine.png", mode="isolate", focus="pines")
    p_cat = sc.render(tmp_path / "catalog.png", mode="catalog")
    p_hide = sc.render(tmp_path / "peeled.png", mode="pbr", hide=["roof_*"], lighting="golden_hour")
    p_cam = sc.render_camera(tmp_path / "cam.png", eye=(6, 3, 9), target=(0, 1, 0), lighting="night_stadium")
    p_tour = sc.render_tour(
        tmp_path / "tour.png",
        shots=[
            {"label": "A", "eye": (5, 4, 8), "target": (0, 1, 0)},
            {"label": "B", "eye": (-5, 5, 7), "target": (0, 1, 0), "hide": ["roof_*"], "lighting": "daylight"},
        ],
    )
    for p in (p_iso, p_cat, p_hide, p_cam, p_tour):
        assert p.exists() and p.stat().st_size > 10_000


@pytest.mark.parametrize("extension", [".glb", ".gltf"])
def test_instance_tints_share_exported_geometry(tmp_path: Path, extension: str):
    scene = Scene("tints")
    material = TextureCanvas(64, 32, bg=(0.8, 0.8, 0.8)).to_material("textured seat")
    scene.add_instances(
        "seats",
        [("seat", box(), material)],
        [mat4_trs((x, 0, 0)) for x in (0, 2, 4, 6)],
        colors=[(1, 1, 1), (1, 0.1, 0.3), (0.1, 1, 0.3, 0.6), (1, 0.1, 0.3)],
    )
    gltf = GLTF2().load(str(scene.export(tmp_path / f"tints{extension}")))
    nodes = {node.name: node for node in gltf.nodes}
    seats = [nodes[f"seats_{i}_seat"] for i in range(4)]
    primitives = [gltf.meshes[node.mesh].primitives[0] for node in seats]
    materials = [gltf.materials[primitive.material] for primitive in primitives]
    pbr = [material.pbrMetallicRoughness for material in materials]

    assert {primitive.attributes.POSITION for primitive in primitives} == {primitives[0].attributes.POSITION}
    assert {material.baseColorTexture.index for material in pbr} == {pbr[0].baseColorTexture.index}
    assert seats[1].mesh == seats[3].mesh and seats[0].mesh != seats[1].mesh
    assert np.allclose(pbr[1].baseColorFactor, np.asarray(pbr[0].baseColorFactor) * [1, 0.1**2.2, 0.3**2.2, 1])
    assert np.allclose(pbr[2].baseColorFactor, np.asarray(pbr[0].baseColorFactor) * [0.1**2.2, 1, 0.3**2.2, 0.6])
    assert materials[2].alphaMode == "BLEND"


def test_audit_checks_instance_templates_once_and_rejects_singular_poses():
    scene = Scene("invalid instances")
    scene.add_instances(
        "panels",
        [("panel", plane(1, 1), mat_solid())],
        [mat4_trs(), mat4_trs((2, 0, 0), scale=(1, 0, 1))],
    )
    report = scene.audit()
    assert report.open_edges == 4
    assert {(issue.code, issue.part) for issue in report.issues} == {
        ("OPEN_EDGES", "panels/panel"),
        ("DEGENERATE", "panels"),
    }
    assert not Scene().audit().passed


def test_strict_build_rejects_audit_warnings_before_writing_files(tmp_path: Path):
    script = tmp_path / "open_panel.py"
    script.write_text('from meshwork import Scene, plane\nscene = Scene()\nscene.add("panel", plane(1, 1))\n')
    out = tmp_path / "model.glb"
    render = tmp_path / "preview.png"

    with pytest.raises(SystemExit) as result:
        main(["build", str(script), "--strict", "--out", str(out), "--render", str(render)])
    assert result.value.code == 2
    assert not out.exists() and not render.exists()

    for flags, expected in [([], 0), (["--strict"], 2)]:
        with pytest.raises(SystemExit) as result:
            main(["audit", str(script), *flags])
        assert result.value.code == expected


def test_watertight_zero_degenerate_primitives_and_uv_parity(tmp_path: Path):
    # Laptop keycap micro-scale beveled box, cone, revolve, string_lattice, decal_plate -> ZERO open/nm/inv/zero-area!
    for name, m in [
        ("keycap_bevel", box(0.015, 0.004, 0.015, bevel=0.0015)),
        ("cone_tip", cone(0.3, 0.8)),
        ("revolve_pole", revolve([(0.0, 0.0), (0.02, 0.01), (0.015, 0.04), (0.0, 0.05)], segments=24)),
        ("cyl_bevel", cylinder(0.01, 0.02, bevel=0.002)),
        ("strings", string_lattice(0.12, 0.16, mains=6, crosses=8)),
        ("decal_front", decal_plate(0.34, 0.19, thickness=0.0015, facing="+z")),
        ("decal_back_lid", decal_plate(0.08, 0.03, thickness=0.0015, facing="-z")),
        ("solid_slab", plane(2.0, 2.0, thickness=0.02)),
    ]:
        st = m.topology_stats()
        assert st["watertight"], f"{name} failed watertight check: {st}"
        assert st["open_edges"] == 0 and st["non_manifold_edges"] == 0 and st["zero_area_tris"] == 0, f"{name}: {st}"

    # Verify exact glTF 2.0 UV parity for front (+Z) AND back-of-lid (-Z) MSI logo!
    c = TextureCanvas(128, 64, bg=(0.1, 0.1, 0.1)).text(0.5, 0.5, "MSI", color=(1.0, 0.2, 0.2), size_px=36)
    sc = Scene("msi_uv_parity")
    sc.add("front_logo", decal_plate(1.0, 0.5, thickness=0.02, facing="+z"), material=c.to_material("m1"))
    sc.add("back_logo", decal_plate(1.0, 0.5, thickness=0.02, facing="-z"), pos=(2.0, 0.0, 0.0), material=c.to_material("m2"))
    glb = sc.export(tmp_path / "msi_parity.glb")
    g = GLTF2().load(str(glb))
    blob = g.binary_blob()

    def _read_prim(mesh_idx: int):
        prim = g.meshes[mesh_idx].primitives[0]
        def _acc(i):
            a = g.accessors[i]
            bv = g.bufferViews[a.bufferView]
            cols = {"VEC3": 3, "VEC2": 2}[a.type]
            st = (bv.byteOffset or 0) + (a.byteOffset or 0)
            return np.frombuffer(blob[st : st + a.count * cols * 4], dtype=np.float32).reshape(a.count, cols)
        return _acc(prim.attributes.POSITION), _acc(prim.attributes.TEXCOORD_0)

    # Front (+Z): top-left (-0.5, +0.25, +0.01) MUST have glTF UV (0.0, 0.0) [top-left of PNG!]
    pos0, uv0 = _read_prim(0)
    tl_front = uv0[(pos0[:, 0] < -0.4) & (pos0[:, 1] > 0.2) & (pos0[:, 2] > 0.005)][0]
    assert np.allclose(tl_front, [0.0, 0.0], atol=1e-4), f"Front top-left UV wrong: {tl_front}"

    # Back (-Z, laptop lid back): when standing behind lid looking at -Z, top-left is (+0.5, +0.25, -0.01) -> MUST have glTF UV (0.0, 0.0)!
    pos1, uv1 = _read_prim(1)
    tl_back = uv1[(pos1[:, 0] > 0.4) & (pos1[:, 1] > 0.2) & (pos1[:, 2] < -0.005)][0]
    assert np.allclose(tl_back, [0.0, 0.0], atol=1e-4), f"Back top-left UV wrong (mirrored/flipped!): {tl_back}"

    # Repair tool turns a broken 0-thickness open plane GLB into a 100% watertight 0-open-edge GLB!
    broken = Scene("broken")
    broken.add("open_screen", plane(0.34, 0.19), material=mat_solid("s", (0.2, 0.2, 0.2)))
    broken_glb = broken.export(tmp_path / "broken.glb")
    res = repair_mesh_file(broken_glb, tmp_path / "fixed.glb")
    assert res["before"]["open_edges"] > 0 and not res["before"]["watertight"]
    assert res["after"]["open_edges"] == 0 and res["after"]["zero_area_tris"] == 0 and res["after"]["watertight"]
