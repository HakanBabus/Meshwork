"""Progressive API & Mastercraft Standards reference (`meshwork docs` & MCP `scene_docs`)."""

from __future__ import annotations

DOCS_TOPICS: dict[str, str] = {
    "overview": """MESHWORK v0.2.1 — SELF-CONTAINED MASTERCRAFT WORKFLOW (Right-handed Y-up, meters, Y=0 ground)
ZERO SOURCE-READING CONTRACT: Never read `src/meshwork/` source files; every exact signature is here (`meshwork docs all`).
Import everything from top-level: `from meshwork import *`
Script contract: define `def build() -> Scene:` returning `scene`.
Mindset: AUTONOMOUS MAXIMUM CRAFTSMANSHIP! Even from a 5-word prompt, derive real-world dimensions, 4 layers of engineering & storytelling detail, and verify at multiple scales:
  0. RESEARCH FIRST: identify the exact subject (make/model/standard), look it up (web/image search, spec sheets, regulations) and write a spec docstring: real dimensions, part list, materials, signature details. No web access? State your assumptions. Never model from a guess.
  1. Decompose into 4 detail layers (Macro Silhouette & Real Scale -> Structural Systems -> Hero Micro-Details -> PBR Materials, TextureCanvas & Lighting).
  2. Assemble via Sockets (`scene.attach`, `scene.seat_on`) and hardware-instance repeated assets (`scene.add_instances` + `mat4_trs` + optional `colors`).
  3. Always keep 100% watertight geometry (`decal_plate` for signs/screens/logos; `plane(..., thickness>0)` for slabs; `audit()` must report `mesh_health(open=0, nm=0, inv=0, zero_area=0)`).
  4. Verify visually at multiple scales (`3x2`, `minimap`, `catalog`, `isolate`, roof/wall cutaway `hide=[...]`, interior/human-eye `render_tour`) across 2-3 polish passes, then `scene.export("out.glb")` + `write_html_viewer` + `inspect_mesh_file("out.glb")`.
Topics: craft, primitives, curves, modifiers, materials, kits, sockets, terrain, control, examples""",
    "craft": """DEFAULT MASTERCRAFT QUALITY STANDARD (NON-NEGOTIABLE)
Never stop at bare boxes or toy placeholders! First RESEARCH the real subject (exact model/standard, real dimensions, parts, materials, signature details, reference views) and record it in a spec docstring; after building, compare renders against that spec. Even if the prompt is brief, autonomously build ALL 4 layers:
  L1 Macro Silhouette & Exact Real-World Proportions (regulation sports courts/tables, realistic architecture heights 6-14m, beveled/swept/lofted forms)
  L2 Secondary Structural Engineering (steel trusses, structural columns, skylights/clerestory windows, acoustic baffles, stepped bleachers & stair aisles, guardrails, lighting rigs, CSG-recessed doorways & alcoves)
  L3 Tertiary Hero Micro-Details & Storytelling Props (instanced seating mosaics, competition equipment, nets/clamps, scoreboards, umpire chairs, court surround barriers, benches, racks, exit signs, wall clocks, bolts/trim)
  L4 Rich PBR, TextureCanvas & Lighting (crisp signage/court markings/scoreboards on watertight `decal_plate` solids, seamless procedural normal/roughness maps, emissive interior light fixtures, `studio`/`daylight`/`golden_hour`/`night_stadium` lighting with HDR Bloom!).""",
    "primitives": """PRIMITIVES, WATERTIGHT DECAL PLATES & 2D PROFILES (All return MeshData)
Primitives:
  box(width=1.0, height=1.0, depth=1.0, bevel=0.0, bevel_segs=2, center=True)
  cylinder(radius=0.5, height=1.0, radius_top=None, segments=32, bevel=0.0, bevel_segs=2, center=True)
  capsule(radius=0.25, height=1.0, segments=28, rings=8, center=True)
  sphere(radius=0.5, subdivisions=3) | cone(radius=0.5, height=1.0, segments=32, center=True)
  torus(major_radius=0.5, minor_radius=0.12, major_segs=48, minor_segs=24, plane="xz"|"xy"|"yz")
  tube(outer_radius, inner_radius, height, segments=32, bevel=0.0, center=True)
  prism(sides=6, radius=0.5, height=1.0, bevel=0.0, center=True) | wedge(width=1.0, height=0.5, depth=1.0, top_width=0.02, center=True)
  plane(width=10.0, depth=10.0, segs_x=1, segs_z=1, y=0.0, thickness=0.0)  # ALWAYS pass thickness>0 for watertight slabs!
  decal_plate(width, height, thickness=0.0015, facing="+z"|"-z"|"+y"|"-y"|"+x"|"-x")  # Watertight upright non-mirrored screens/logos/signs! Centered at origin; front face at +t/2.
MeshData fluent ops:
  .translate(x,y,z) .rotate(rx,ry,rz) .scale(sx,sy,sz) .transform(mat4) .mirror("x"|"y"|"z") .center("xyz") .ground(0.0)
  .with_crease(deg) .with_uv("box"|"planar_y"|"cylindrical"|"preserve", scale=1.0) .with_socket(name, origin, normal, tangent)
  .fix_winding() .repair(force_manifold=False) .topology_stats() | MeshData.combine([m1, m2, ...])
4x4 Matrix helpers (top-level imports):
  mat4_trs(pos=(0,0,0), rot=(0,0,0), scale=1.0) | mat4_translate | mat4_rotate_x/y/z/euler | mat4_scale | mat4_identity | mat4_from_frame
Profile2D (Shapely .union/.subtract/.intersect/.offset/.scale/.rotate/.translate/.resample):
  circle | ellipse | rect(w, h, fillet, corner_segs) | stadium | octagon | diamond | airfoil | ngon | ring | arch | star | polygon(pts, fillet)""",
    "curves": """CURVES, SWEEPS, LOFTS & GENERATORS
Curve3D (Parallel-Transport frames -> zero twists):
  Curve3D.line(p0, p1, samples=8) | .polyline(pts, closed=False) | .bezier(ctrl_pts, samples=48)
  Curve3D.catmull_rom(pts, closed=False, samples=64) | .arc(r, start_deg, end_deg, plane="xy", center=(0,0,0))
  Curve3D.circle(r, plane="xz") | .ellipse(rx, ry, plane="xy") | .helix(r, height, turns, radius_end=None, axis="y")
Generators:
  extrude(profile, height=1.0, bevel=0.0, bevel_segs=2, twist_deg=0.0, scale_top=1.0, steps=1, center_y=False)
  revolve(profile_rz, segments=48, angle_deg=360.0, cap_ends=True)  # list of (radius, y) pairs
  sweep(profile, curve, scale_fn=None, twist_deg=0.0, twist_fn=None, samples=None, cap=True)
  loft(sections, closed_loop=False, cap=True, resample_count=None)  # [(Profile2D, y_or_CurveFrame), ...]
  loft_along_curve(curve, profile_stops, samples=32, cap=True, resample_count=24)  # [(t, Profile2D), ...]
  tube_along_curve(curve, radius=0.02, radius_end=None, segments=16, cap=True)
  string_lattice(rx, ry, mains=16, crosses=19, string_radius=0.00085, weave_amp=0.0006, center=(0,0,0), plane="xy")
  roof_gable(width, length, pitch_height, overhang=0.25, thickness=0.14)""",
    "modifiers": """CSG BOOLEANS, MODIFIERS & SDF
Watertight C++ Manifold3D CSG (auto-simplified for 0 zero-area slivers):
  csg_union(base, *others) | csg_subtract(base, *cutters) | csg_intersect(base, *others) | csg_hull(*meshes) | csg_slice(mesh, normal, offset)
Modifiers:
  subdivide(mesh, levels=1, crease_angle=42.0) | displace(mesh, strength=0.008, scale=12.0, kind="fbm"|"hammered"|"worley"|"ridged"|"bark", seed=0, mask_fn=None)
  deform_taper(mesh, axis="y", start_scale=1.0, end_scale=0.5) | deform_bulge(mesh, amount=0.2, axis="y")
  deform_bend(mesh, angle_deg=30.0, along_axis="x", bend_toward="y") | deform_twist(mesh, angle_deg=90.0, axis="y")
  smooth_taubin(mesh, iterations=3) | shell(mesh, thickness=0.01)
Organic SDF (Surface Nets): SDF.sphere/ellipsoid/box/capsule/torus -> .smooth_union(o, k) / .smooth_subtract(o, k) -> .to_mesh(bmin, bmax, resolution=48)""",
    "materials": """PROCEDURAL PBR MATERIALS & TEXTURECANVAS (EXACT SIGNATURES!)
Preset Procedural Materials (1st arg is PRESET NAME string, NOT RGB!):
  mat_metal(kind="steel"|"iron"|"titanium"|"aluminum"|"chrome"|"gold"|"brass"|"copper", roughness=None, tiling=(2,2))
  mat_wood(species="ash"|"oak"|"walnut"|"pine"|"dark_timber", roughness=None, rings=11.0, tiling=(2,2))
  mat_stone(kind="granite"|"cobble"|"brick"|"slate_roof"|"terracotta_roof"|"plaster"|"rock", tiling=(2,2))
  mat_leather(color="brown"|"tan"|"black"|"white"|"navy"|(r,g,b), wrap_seams=True, roughness=0.58)
  mat_foliage(kind="pine"|"oak"|"autumn") | mat_forged_steel(...) | mat_carbon_fiber(...) | mat_bark() | mat_terrain_biome()
Custom Named Color Materials (1st arg `name`, 2nd arg `color=(r,g,b)` in 0..1):
  mat_solid(name="solid", color=(r,g,b), metallic=0.0, roughness=0.5, alpha=1.0, emissive=(0,0,0), double_sided=False)
  mat_paint(name="paint", color=(r,g,b), roughness=0.22, metallic=0.12)
  mat_emissive(name="emissive", color=(r,g,b), strength=1.0)
Direct-Color Materials (1st arg `color=(r,g,b)` in 0..1):
  mat_rubber(color=(0.1,0.1,0.11)) | mat_glass(color=(0.78,0.89,0.95), alpha=0.42) | mat_water(color=(0.11,0.36,0.48), alpha=0.78) | mat_string(color=(0.88,0.9,0.38))
Custom 2D PBR TextureCanvas (NORMALIZED [0..1] UV coords: u=0 left..1 right, v=0 TOP..1 BOTTOM!):
  c = TextureCanvas(width=1024, height=512, bg=(0.1,0.2,0.4))
  c.rect(u0, v0, u1, v1, fill=..., outline=..., line_px=2) | .line(u0, v0, u1, v1, color, width_px=3) | .ellipse(...) | .arc(...)
  c.text(u, v, "LABEL", color=(1,1,1), size_px=36, anchor="mm") | .add_micro_grain(strength=0.05)
  mat = c.to_material(name="sign", roughness=0.5, metallic=0.0, emissive=(0,0,0), bump_strength=0.0)
Built-in canvases: make_football_pitch_material(), make_scoreboard_material(home, away, score, clock, banner), make_led_ribbon_material(text, bg, accent), mat_from_textures(...)""",
    "kits": """ARCHITECTURAL, STRUCTURAL & NATURE KITS (top-level imports)
  strut(p0, p1, radius=0.08, segments=8) -> MeshData
  space_truss(nodes, edges, radius=0.14, segments=8) -> MeshData
  cantilever_truss_beam(p_back, p_front, depth_back=3.6, depth_front=1.0, width=1.2, bays=6, chord_r=0.18, web_r=0.10, segments=6)
  net_panel(p00, p10, p11, p01, cols=12, rows=8, cord_radius=0.012, sag=0.0, skip_borders=())  # 3D tensioned nets (skip shared borders for manifoldness!)
  football_goal_assembly(width=7.32, height=2.44) -> (frame_mesh, net_mesh)
  stadium_seat_mesh(width=0.46, depth=0.44, height=0.56) -> MeshData  # Molded contoured seat facing +Z, resting at Y=0
  procedural_pine_tree(height=6.8, crown_radius=1.85, seed=42) -> list[tuple[str, MeshData, Material]]
  procedural_oak_tree(height=7.2, canopy_radius=2.9, seed=77) -> list[tuple[str, MeshData, Material]]""",
    "sockets": """SCENE, SOCKETS, MATING & HARDWARE INSTANCING
  scene.add(name, mesh, material=None, pos=(0,0,0), rot=(0,0,0), scale=1.0, parent=None, tags=(), allow_overlap_with=())
  scene.attach(child, child_socket, target, target_socket, offset=(0,0,0), twist_deg=0.0, embed=0.0, allow_overlap=True)
  scene.seat_on(part, target=None, x=None, z=None, sink=0.0, align_normal=0.0)
  scene.align(part, target, axis="y", mode="center"|"flush_min"|"flush_max"|"above"|"below", gap=0.0)
  scene.allow_overlap(part_a, part_b) | scene.mirror_part(...) | scene.radial_array(...) | scene.curve_array(...) | scene.ground_all(0.0)
  Hardware Instancing (renders 20,000+ colored instances in <3ms; build transforms with `mat4_trs(pos, rot, scale)`!):
  `scene.add_instances("seats", [("seat", seat_m, mat_solid("seat",(1,1,1),roughness=0.32))], [mat4_trs((x,y,z),(0,yaw,0),1.0), ...], colors=[(r,g,b,1.0), ...])`""",
    "terrain": """TERRAIN, EROSION, RIVERS, ROADS & SCATTER
  t = TerrainField(size_x=64, size_z=64, resolution=128, height_scale=8.0, ridge_weight=0.45, valley_bowl=0.4, seed=42)
  t.erode(iterations=60).carve_river(pts_xz, width=5.5, depth=2.2).carve_road(pts_xz, width=2.8)
  y = t.flatten_pad(x, z, radius=4.5)
  scene.add_terrain(t, add_water=True)
  scene.scatter_on_terrain("pines", procedural_pine_tree(), count=65, min_spacing=3.0, sink=0.2)""",
    "control": """DEEP MULTI-SCALE INSPECTION, ENCLOSED INTERIORS & EXPORT
1. Mathematical Audit & Sightlines:
   `scene.audit(check_grounding=True).to_compact_text(include_contacts=True)`  # Must achieve mesh_health(open=0, nm=0, inv=0, zero_area=0)!
   `scene.raycast(origin=(x,y,z), direction=(dx,dy,dz), ignore=[...])`
   `scene.inspect_instances("group_name")` | `scene.inspect_region(center=(x,y,z), radius=8.0)`
   `scene.query("part")` | `scene.measure("a.top", "b.bottom")`
2. HD Visual Inspection Modes (lighting = "studio" | "daylight" | "golden_hour" | "night_stadium"):
   `scene.render("sheet.png", mode="pbr", layout="3x2", lighting="studio")`
   `scene.render("catalog.png", mode="catalog")`                     # HD isolated QA board of EVERY instanced asset!
   `scene.render("item.png", mode="isolate", focus="group_or_part*")`# HD 2x2 turntable of 1 isolated asset!
   `scene.render("inside.png", mode="pbr", layout="2x2", hide=["roof_*", "ceiling_*", "wall_south*"])`  # Peel roof/walls on enclosed rooms/halls!
   `scene.render("joint.png", mode="closeup", focus="part_name")`    # Auto occlusion-avoiding closeup + X-Ray!
   `scene.render("cut.png", mode="slice", slice_axis="x")`           # Real-time cross-section cutaway!
   `scene.render("map.png", mode="minimap", lighting="daylight")`    # Top-down ortho with metric X/Z grid!
   `scene.render_camera("pov.png", eye=(x,y,z), target=(x,y,z), fov=48.0, lighting="studio", label="POV", hide=None)`
   `scene.render_tour("tour.png", shots=[{"label":"...", "eye":(x,y,z), "target":(x,y,z), "fov":48.0, "hide":[...]}], cols=2, tile_size=(800,580), lighting="studio")`
3. Export, Viewer & Exported-GLB Topology Check:
   `scene.export("output/model.glb")` | `write_html_viewer("output/model.glb", "output/model.html", title="Model")`
   `inspect_mesh_file("output/model.glb")` | CLI: `uv run meshwork repair broken.glb --out fixed.glb [--solid]`""",
    "examples": """SHOWCASE SCRIPTS IN `examples/` (Reference only — build your own fresh design!)
  examples/pickaxe.py          # Forged medieval pickaxe (20 watertight parts)
  examples/tennis_racket.py    # Pro carbon tennis racket (16x19 3D strings, spiral overgrip)
  examples/alpine_map.py       # 64m Alpine valley with eroded terrain, river, bridge, cottages, multi-branch pine forest
  examples/football_stadium.py # UEFA-grade 2-tier football stadium with FIFA pitch, 12.9K colored seats, cantilever trusses, floodlights & Jumbotrons
  examples/msi_thin_15.py      # MSI Thin 15 gaming laptop (33 watertight parts, CSG ports/vents, 84 backlit keys, upright decal_plate logos)""",
}


def get_docs(topic: str = "overview") -> str:
    key = (topic or "overview").strip().lower()
    if key == "all":
        return "\n\n---\n\n".join(DOCS_TOPICS.values())
    if key in DOCS_TOPICS:
        return DOCS_TOPICS[key]
    return f"Unknown topic '{topic}'. Available: {', '.join(sorted(DOCS_TOPICS))} (or 'all')."
