"""Exports are read back with independent tools, and the NumPy mesh checks are compared with known shapes."""

from __future__ import annotations

import re
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import trimesh
from pygltflib import GLTF2

from meshwork import (
    MeshData,
    Scene,
    box,
    csg_subtract,
    cylinder,
    grass_tuft,
    mat4_translate,
    mat_glass,
    mat_metal,
    mat_paint,
    procedural_bush,
    procedural_oak_tree,
    procedural_pine_tree,
    procedural_rock,
    sphere,
)
from meshwork.core.noise import perlin2d
from meshwork.core.topology import components, inside, nearest, orient, weld
from meshwork.io.exporter import simplify_scene


@pytest.fixture(scope="module")
def scene() -> Scene:
    s = Scene("kit & <co>")
    s.add("body", csg_subtract(box(0.4, 0.2, 0.3, bevel=0.01), cylinder(0.05, 0.5)), mat_paint("red", (0.5, 0.1, 0.1)), pos=(0, 0.1, 0))
    s.add("lens", sphere(0.05), mat_glass(), pos=(0, 0.3, 0.02))
    s.add_instances("bolts", [("head", cylinder(0.01, 0.02), mat_metal("steel"))], [mat4_translate(x, 0.21, 0.1) for x in (-0.1, 0.1, 0.15)])
    return s


def test_glb_shares_meshes_and_stores_linear_colour(scene, tmp_path):
    g = GLTF2().load(str(scene.export(tmp_path / "a.glb")))
    assert len(g.nodes) == 5 and len(g.meshes) == 3
    red = next(m for m in g.materials if m.name == "red")
    assert red.pbrMetallicRoughness.baseColorFactor[0] == pytest.approx(0.5**2.2, abs=1e-6)
    assert "KHR_materials_transmission" in g.extensionsUsed


@pytest.mark.parametrize("ext", ["glb", "gltf", "obj", "stl", "ply"])
def test_mesh_formats_keep_size_and_volume(scene, tmp_path, ext):
    loaded = trimesh.load(str(scene.export(tmp_path / f"a.{ext}")), force="scene")
    lo, hi = scene.bounds()
    assert np.allclose(loaded.bounds, [lo, hi], atol=1e-5)
    want = sum(p.mesh.signed_volume for p in scene.parts.values()) + 3 * scene.instances["bolts"].pieces[0].mesh.signed_volume
    assert loaded.to_mesh().volume == pytest.approx(want, rel=1e-3)


def test_3mf_and_usdz_packages(scene, tmp_path):
    with zipfile.ZipFile(scene.export(tmp_path / "a.3mf")) as z:
        model = z.read("3D/3dmodel.model").decode()
    assert 'unit="millimeter"' in model and model.count("<item ") == 5 and model.count("<object ") == 3
    path = scene.export(tmp_path / "a.usdz")
    raw = path.read_bytes()
    with zipfile.ZipFile(path) as z:
        assert z.namelist()[0] == "model.usda"
        for info in z.infolist():
            name, extra = (int.from_bytes(raw[info.header_offset + o : info.header_offset + o + 2], "little") for o in (26, 28))
            assert info.compress_type == zipfile.ZIP_STORED and (info.header_offset + 30 + name + extra) % 64 == 0
        text = z.read("model.usda").decode()
    assert text.count("{") == text.count("}")


def test_step_solids_reference_real_entities(scene, tmp_path):
    text = scene.export(tmp_path / "a.step").read_text()
    ids = set(re.findall(r"^#(\d+)=", text, re.M))
    assert set(re.findall(r"#(\d+)", text)) <= ids
    assert text.count("FACETED_BREP(") == 5 and "AUTOMOTIVE_DESIGN" in text
    numbers = [n for row in re.findall(r"(?:CARTESIAN_POINT|DIRECTION)\('',\((.*?)\)", text) for n in row.split(",")]
    assert numbers and all("." in n for n in numbers)  # STEP reals need a decimal point


def test_unknown_format_names_the_choices(scene, tmp_path):
    with pytest.raises(ValueError, match="step"):
        scene.export(tmp_path / "a.xyz")


def test_orient_repairs_flipped_faces_and_shells():
    m = MeshData.combine([sphere(0.5, 1), box(1, 1, 1).translate(3, 0, 0)])
    v, f = weld(m.vertices, m.faces)
    broken = f.copy()
    broken[::3] = broken[::3, ::-1]
    broken[-12:] = broken[-12:, ::-1]
    fixed = MeshData(v, orient(v, broken))
    assert fixed.topology_stats()["inverted_edges"] == 0
    assert fixed.signed_volume == pytest.approx(m.signed_volume)


def test_topology_helpers():
    assert components(6, np.array([0, 4]), np.array([1, 5])).tolist() == [0, 0, 1, 2, 3, 3]
    ball = sphere(1.0, 3)
    pts = np.random.default_rng(0).uniform(-1.2, 1.2, (200, 3))
    r = np.linalg.norm(pts, axis=1)
    clear = np.abs(r - 1) > 0.03
    assert np.array_equal(inside(pts, ball.vertices, ball.faces)[clear], (r < 1)[clear])
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2) + np.eye(200) * 9
    assert np.allclose(nearest(pts, pts, skip_self=True), d.min(axis=1))


@pytest.mark.parametrize("period", [None, 6])
def test_grid_noise_matches_point_noise(period):
    x, y = np.meshgrid(np.linspace(-3, 9, 70), np.linspace(0, 6, 50, endpoint=False))
    assert np.allclose(perlin2d(x, y, 3, period), perlin2d(x.ravel(), y.ravel(), 3, period).reshape(x.shape))


def test_nature_kit_is_watertight_and_makes_lods():
    kits = [procedural_pine_tree(detail=0.4), procedural_oak_tree(season="blossom", detail=0.4), procedural_oak_tree(season="autumn", detail=0.4), procedural_bush(), grass_tuft(), procedural_rock()]
    for pieces in kits:
        for name, mesh, _ in pieces:
            t = mesh.topology_stats()
            assert (t["open_edges"], t["non_manifold_edges"], t["inverted_edges"]) == (0, 0, 0), name
            assert mesh.signed_volume > 0
    s = Scene("tree")
    for name, mesh, mat in kits[1]:
        s.add(name, mesh, mat)
    slim = simplify_scene(s, 0.25)
    assert slim.parts["foliage"].mesh.triangle_count < 0.3 * s.parts["foliage"].mesh.triangle_count
    assert slim.parts["foliage"].mesh.topology_stats()["open_edges"] == 0


def test_import_stays_light():
    code = "import sys, meshwork; print([m for m in ('scipy', 'trimesh', 'networkx', 'mcp', 'shapely') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


def test_file_repair_fills_a_small_hole_instead_of_doubling_the_wall(tmp_path):
    from meshwork import repair_mesh_file

    ball = sphere(0.5)
    trimesh.Trimesh(ball.vertices, ball.faces[2:], process=False).export(tmp_path / "hole.stl")
    repair_mesh_file(tmp_path / "hole.stl", tmp_path / "ok.stl")
    fixed = trimesh.load(str(tmp_path / "ok.stl"))
    assert len(fixed.faces) == len(ball.faces) and fixed.is_watertight


def test_merged_glb_joins_by_material_and_keeps_moving_parts(tmp_path):
    from meshwork.io.formats import draw_calls

    s = Scene("winch")
    for i in range(6):  # equal finishes made separately must still count as one
        s.add(f"leg_{i}", box(0.1, 0.4, 0.1, bevel=0.01), mat_paint("green", (0.1, 0.4, 0.1)), pos=(0.3 * i, 0.2, 0))
    s.add("axle", cylinder(0.02, 0.1), mat_metal("steel"), pos=(0, 0.6, 0.4), rot=(90, 0, 0))
    s.add("crank_arm", box(0.02, 0.3, 0.02, bevel=0.002), mat_metal("steel"), pos=(0, 0.75, 0.5))
    s.add("window", sphere(0.05), mat_glass(), pos=(0.5, 0.6, 0))
    s.add("mirrored", box(0.1, 0.2, 0.3, bevel=0.01), mat_paint("green", (0.1, 0.4, 0.1)), pos=(-0.4, 0.2, 0), scale=(-1, 1, 1))
    s.add_instances("bolts", [("head", cylinder(0.01, 0.02), mat_metal("steel"))], [mat4_translate(x, 0.21, 0.1) for x in (0.1, 0.2)])
    s.movable("crank", "crank_*", pivot="axle")
    s.movable("bolt_pair", "bolts", pivot=(0.0, 1.0, 0.0))
    s.ground_all(2.0)
    path = s.export(tmp_path / "m.glb", merge=True)
    nodes = {n.name: n for n in GLTF2().load(str(path)).nodes}
    assert set(nodes) == {"winch", "crank", "bolt_pair", "window"}
    assert draw_calls(path) == 5  # paint, steel, glass, crank, bolts
    assert np.allclose(nodes["crank"].translation, s.parts["axle"].center)
    assert nodes["bolt_pair"].translation[1] == pytest.approx(3.0, abs=1e-6)  # the pivot follows ground_all
    loaded = trimesh.load(str(path), force="scene")
    assert np.allclose(loaded.bounds, s.bounds(), atol=1e-5)
    want = sum(abs(p.world_mesh().signed_volume) for p in s.parts.values()) + 2 * s.instances["bolts"].pieces[0].mesh.signed_volume
    assert loaded.to_mesh().volume == pytest.approx(want, rel=1e-3)  # a flipped part would subtract
    with pytest.raises(KeyError, match="nothing is named"):
        s.movable("door", "door_*", pivot="axle")


def test_viewer_gives_metals_something_to_reflect(tmp_path, scene):
    from meshwork import write_html_viewer

    html = write_html_viewer(scene.export(tmp_path / "v.glb", merge=True)).read_text(encoding="utf-8")
    assert "RoomEnvironment" in html and "scene.environment" in html


def test_lods_reduce_textured_and_coloured_parts_without_moving_their_artwork():
    """Parts with their own texture coordinates or vertex colours used to keep every triangle."""
    ball = sphere(0.5, 4)
    ball.uvs, ball.uv_mode = ball.vertices[:, :2] + 0.5, "preserve"
    tinted = sphere(0.5, 4)
    tinted.vertex_colors = np.column_stack([tinted.vertices + 0.5, np.ones(len(tinted.vertices))])
    s = Scene("lods")
    s.add("printed", ball, mat_paint("a", (0.5, 0.5, 0.5)))
    s.add("tinted", tinted, mat_paint("b", (0.5, 0.5, 0.5)), pos=(2, 0, 0))
    slim = simplify_scene(s, 0.2)
    for name in s.parts:
        mesh = slim.parts[name].mesh
        assert mesh.triangle_count <= 0.2 * s.parts[name].mesh.triangle_count
        assert mesh.topology_stats()["open_edges"] == 0
    printed, coloured = slim.parts["printed"].mesh, slim.parts["tinted"].mesh
    assert np.allclose(printed.uvs, printed.vertices[:, :2] + 0.5, atol=0.02)  # LODs may move a surface by 2% at most
    assert np.allclose(coloured.vertex_colors[:, :3], coloured.vertices + 0.5, atol=0.02)  # LODs may move a surface by 2% at most


def test_lods_reduce_a_part_with_a_texture_seam():
    tube = cylinder(0.3, 1.0, segments=96, bevel=0.02)
    pos, faces, _, uvs, _ = tube.prepare_for_render()  # split along the seam, as in a finished file
    part = MeshData(pos.astype(float), faces, uvs=uvs.astype(float), uv_mode="preserve")
    s = Scene("seam")
    s.add("tube", part, mat_paint("a", (0.5, 0.5, 0.5)))
    slim = simplify_scene(s, 0.3).parts["tube"].mesh
    assert slim.triangle_count < 0.5 * part.triangle_count
    assert slim.uvs.min() >= uvs.min() - 1e-5 and slim.uvs.max() <= uvs.max() + 1e-5
