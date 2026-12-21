---
name: meshwork
description: Build museum/AAA-grade, extraordinarily detailed, 100% watertight 3D models, props, sports gear, architectural interiors, stadiums, and full terrain worlds using Meshwork (`meshwork` v0.2.1) with autonomous maximum craftsmanship, hardware instancing, TextureCanvas PBR graphics, and uncompromising multi-scale visual + programmatic self-verification — without ever reading engine source code.
---

# Meshwork (`meshwork` v0.2.1) — Self-Contained Mastercraft Skill

Use this skill whenever creating, refining, inspecting, or exporting 3D models, interiors, architecture, or worlds with `meshwork`.

> **ZERO SOURCE-READING CONTRACT**: Treat `meshwork` as an installed black-box 3D engine. **Do NOT read, grep, or inspect `src/meshwork/` internal source files.** Every exact API signature, parameter default, material preset, socket name, CLI flag, and craft workflow you need is completely documented below (and available via `uv run meshwork docs all`).

---

## 1. Core Mandate: Autonomous Maximum Craftsmanship

- **Default Effort = Maximum — Even From a Minimal Prompt.**
  When a user gives a short, high-level request (e.g., *"build a table tennis hall"*, *"make a vintage camera"*, *"build a medieval tavern"*, *"create a football stadium"*), **do NOT deliver a minimalist box or ask them for obvious details**. Autonomously derive real-world engineering dimensions, international sports/architectural standards, functional spatial layout, and rich storytelling props!
- **Coordinate System**: Right-handed, **Y-up**, units in **meters (`m`)**, floor/ground at `Y = 0`.
- **Script Contract**: Always structure your script with `def build() -> Scene:` returning a `Scene` so both Python execution and `uv run meshwork ...` CLI commands work seamlessly.

### Phase 0 — Know What You Are Building (Research BEFORE the first line of geometry)

Never model from a guess. A model of a real thing starts with knowing the real thing. Before writing any geometry:

1. **Identify the subject precisely.** Exact make/model/variant/standard (e.g. *MSI Thin 15 B13V*, *ITTF table*, *FIFA Law 1 pitch*, *Gothic half-timber tavern*), not just a category.
2. **Look it up.** Use web search / image search / official spec sheets / standards documents whenever you have them. Gather:
   - **Real dimensions** in meters (overall size, thickness, clearances, regulation sizes).
   - **Part breakdown**: every distinct component a close-up viewer would notice (ports, hinges, rivets, aisles, vents, labels).
   - **Materials & finishes**: metals, woods, paints, textures, colors, emissive/lit parts.
   - **Signature details & branding** that make it instantly recognizable (logos, markings, proportions, silhouette quirks).
   - **Reference views**: front/side/top/back, plus close-ups of the hardest areas.
3. **Write the spec down.** Put a short docstring at the top of the script: subject, sources/standards used, key dimensions, the part list by layer, and the materials. This is your contract; the final QA compares renders against it.
4. **No web access? Say so, then fall back honestly.** Use well-known standards and your own knowledge, list your assumptions in the spec, and flag anything uncertain.
5. **Ask only when it truly matters.** If the request is ambiguous in a way that changes the model (which variant? open or closed? which era?), ask one short question. Otherwise decide, record the decision in the spec, and build.
6. **Keep researching during the build.** When a detail turns out to be unclear (port layout, truss spacing, tree species), look it up instead of inventing it.

### The 4-Layer Craftsmanship Standard (Required on EVERY Model)
Plan ALL 4 layers with real-world measurements at the top of your script before writing geometry:
1. **Layer 1 — Iconic Macro Silhouette & Exact Real-World Scale**:
   - Use authentic engineering proportions (e.g., regulation sports dimensions, architectural ceiling clearances `6–14m`, realistic furniture/doorway heights `2.1m`, ergonomic curved handles/frames).
   - Never rely on bare un-beveled cubes for hero forms; use `bevel > 0`, `extrude(Profile2D.rect(..., fillet=...))`, `sweep`, `loft`, `loft_along_curve`, `revolve`, stepped profiles, arches, and curved ribs.
2. **Layer 2 — Secondary Structural Engineering**:
   - Build what makes the architecture or object physically believable: exposed steel roof trusses (`space_truss`, `cantilever_truss_beam`, `strut`), structural columns & pilasters, clerestory windows / skylights / acoustic wall baffles, tiered spectator bleachers with guardrails & stair aisles, ventilation ducts / lighting rigs, hinged mechanisms, chamfered joints, recessed doorways & alcoves (`csg_subtract`).
3. **Layer 3 — Tertiary Hero Micro-Details & Storytelling Props**:
   - Populate the scene with authentic fine details that reward close-up inspection: hardware-instanced seating rows (`scene.add_instances` + `mat4_trs` + per-instance `colors`), sport-specific equipment (e.g. regulation tables/nets/clamps/paddles/balls, umpire chairs, score-flippers, court surround barriers, ball baskets, towel boxes, player benches, trophy cases, water bottles, equipment racks), wall clocks, exit signs, hanging acoustic/light fixtures, rivets, bolts, and trim moldings.
4. **Layer 4 — Rich Procedural PBR, Custom `TextureCanvas` Graphics & Atmospheric Lighting**:
   - Combine seamless procedural materials (`mat_wood`, `mat_metal`, `mat_stone`, `mat_carbon_fiber`, `mat_leather`) with crisp `TextureCanvas` (or PIL + `mat_from_textures`) signage, court lines, brand banners, digital scoreboards, posters, and decals mounted on watertight `decal_plate(...)` solids.
   - Pick the lighting preset that showcases the scene best (`studio` for props & bright indoor arenas, `daylight` for sunlit exteriors/halls with skylights, `golden_hour` or `night_stadium` for dramatic lighting with optical HDR Bloom!).

---

## 2. Watertight & Upright Text/Logo Rules (Zero Meshy / STL Errors!)

- **NEVER use 0-thickness `plane()`** for screens, signs, posters, scoreboards, stickers, court lines, or table markings on solid models (creates open boundary holes & fails watertightness).
- **ALWAYS use**:
  - `plane(w, d, segs_x, segs_z, y=0.0, thickness=0.08)` with `thickness > 0` for watertight floors/courts/fields.
  - `decal_plate(w, h, thickness=0.0015, facing="+z" | "-z" | "+y" | "-y" | "+x" | "-x")` for ALL signs, scoreboards, screens, logos, stickers, and wall posters!
    - 100% watertight solid (`0` open edges, `0` zero-area triangles).
    - Guaranteed **upright AND left-to-right (non-mirrored)** in BOTH Meshwork preview AND exported `.glb` (Meshy, Three.js, Blender)!
- **Avoid Non-Manifold Coplanar Stacking**: When combining separate sub-parts into one `MeshData.combine([...])`, offset touching trim/beams by `0.002–0.005m` or skip duplicate shared borders (`net_panel(..., skip_borders=...)`) so two separate shells never weld onto coincident faces/edges.
- **Mesh Health Gate**: `scene.audit()` checks float32 topology on every part and reports `mesh_health(open=0, nm=0, inv=0, zero_area=0)`. Resolve EVERY non-zero metric before final export!

---

## 3. Complete Exact API Reference (100% Self-Contained)

Import everything directly from top-level `meshwork` (never import internal submodules):
```python
from meshwork import *
```

### A. Primitives & Watertight Plates (`MeshData` fluent methods below)
```python
box(width=1.0, height=1.0, depth=1.0, bevel=0.0, bevel_segs=2, center=True)
cylinder(radius=0.5, height=1.0, radius_top=None, segments=32, bevel=0.0, bevel_segs=2, center=True)
capsule(radius=0.25, height=1.0, segments=28, rings=8, center=True)
sphere(radius=0.5, subdivisions=3)
cone(radius=0.5, height=1.0, segments=32, center=True)
torus(major_radius=0.5, minor_radius=0.12, major_segs=48, minor_segs=24, plane="xz")  # "xz"|"xy"|"yz"
tube(outer_radius, inner_radius, height, segments=32, bevel=0.0, center=True)
prism(sides=6, radius=0.5, height=1.0, bevel=0.0, center=True)
wedge(width=1.0, height=0.5, depth=1.0, top_width=0.02, center=True)
plane(width=10.0, depth=10.0, segs_x=1, segs_z=1, y=0.0, thickness=0.0)  # ALWAYS pass thickness>0 for watertight slabs!
decal_plate(width, height, thickness=0.0015, facing="+z")  # facing: "+z"|"-z"|"+y"|"-y"|"+x"|"-x" (centered at origin!)
```
> **Note on `decal_plate` placement**: `decal_plate` is centered at `(0, 0, 0)` with total thickness `t`. Its front face sits at `+t/2` along the `facing` normal (e.g. for `facing="+z"`, front face is at `z = +t/2`; for `facing="+y"`, top face is at `y = +t/2`).

### B. `MeshData` Fluent Operations & Transforms
```python
mesh.translate(x, y, z) -> MeshData
mesh.rotate(rx=0.0, ry=0.0, rz=0.0) -> MeshData   # Euler degrees (X, then Y, then Z)
mesh.scale(sx, sy=None, sz=None) -> MeshData
mesh.transform(mat4) -> MeshData
mesh.mirror(axis="x") -> MeshData                 # "x"|"y"|"z"
mesh.center(axes="xyz") -> MeshData
mesh.ground(y=0.0) -> MeshData                    # Shifts min Y to y
mesh.with_crease(angle_deg) -> MeshData
mesh.with_uv(mode="box", scale=1.0) -> MeshData   # "box"|"planar_y"|"cylindrical"|"preserve"|"xatlas"
mesh.with_socket(name, origin, normal, tangent=None) -> MeshData
mesh.fix_winding() -> MeshData
mesh.repair(force_manifold=False, weld_tol=1e-5) -> MeshData
mesh.topology_stats() -> dict                     # {faces, open_edges, non_manifold_edges, inverted_edges, zero_area_tris, shells, watertight}
MeshData.combine([m1, m2, ...]) -> MeshData       # Combine list of MeshData into 1 part
```
**4×4 Transform Matrix Helpers (for `add_instances` & `.transform(...)`)**:
```python
mat4_trs(pos=(0, 0, 0), rot=(0, 0, 0), scale=1.0) -> np.ndarray  # pos=(x,y,z), rot=(rx,ry,rz) deg, scale=float or (sx,sy,sz)
mat4_translate(x, y, z) | mat4_rotate_x(deg) | mat4_rotate_y(deg) | mat4_rotate_z(deg)
mat4_rotate_euler(rx=0, ry=0, rz=0) | mat4_scale(sx, sy=None, sz=None) | mat4_identity() | mat4_from_frame(o, x, y, z)
```

### C. 2D Profiles (`Profile2D`) & 3D Curves (`Curve3D`)
```python
Profile2D.circle(radius, segments=32)
Profile2D.ellipse(rx, ry, segments=32)
Profile2D.rect(width, height, fillet=0.0, corner_segs=6)
Profile2D.stadium(width, height, segments=24)
Profile2D.octagon(width, height=None, chamfer=0.28)
Profile2D.diamond(width, height, bevel=0.0)
Profile2D.airfoil(width, thickness, segments=28)
Profile2D.ngon(sides, radius, rotation_deg=0.0)
Profile2D.ring(outer_radius, inner_radius, segments=32)
Profile2D.arch(width, total_height, spring_height=None, segments=24)
Profile2D.star(num_points, r_outer, r_inner)
Profile2D.polygon([(x, y), ...], fillet=0.0, corner_segs=4)
# Boolean & 2D ops: .union(o), .subtract(o), .intersect(o), .offset(dist), .scale(sx, sy), .rotate(deg), .translate(dx, dy), .resample(n)

Curve3D.line(p0, p1, samples=8)
Curve3D.polyline(points, closed=False, samples_per_seg=1)
Curve3D.bezier(control_points, samples=48)
Curve3D.catmull_rom(points, closed=False, samples=64, alpha=0.5)
Curve3D.arc(radius, start_deg=0.0, end_deg=180.0, plane="xy", center=(0,0,0), samples=36)
Curve3D.circle(radius, plane="xz", center=(0,0,0), samples=64)
Curve3D.ellipse(rx, ry, plane="xy", center=(0,0,0), samples=72)
Curve3D.helix(radius, height, turns, radius_end=None, axis="y", samples=128)
# Curve ops: .translate/.rotate/.scale/.transform/.resample/.reverse/.point_at(t)/.frame_at(t)
```

### D. Procedural Generators, CSG & Modifiers
```python
extrude(profile, height=1.0, bevel=0.0, bevel_segs=2, twist_deg=0.0, scale_top=1.0, steps=1, center_y=False)
revolve(profile_rz, segments=48, angle_deg=360.0, cap_ends=True, crease_angle=42.0)  # list of (radius, y) pairs
sweep(profile, curve, scale_fn=None, twist_deg=0.0, twist_fn=None, samples=None, cap=True, crease_angle=48.0)
loft(sections, closed_loop=False, cap=True, resample_count=None, crease_angle=48.0)  # [(Profile2D, y_float_or_CurveFrame), ...]
loft_along_curve(curve, profile_stops, samples=32, cap=True, resample_count=24, crease_angle=48.0)  # [(t, Profile2D), ...]
tube_along_curve(curve, radius=0.02, radius_end=None, segments=16, samples=None, cap=True)
string_lattice(rx, ry, mains=16, crosses=19, string_radius=0.00085, weave_amp=0.0006, center=(0,0,0), plane="xy", segments=6)
roof_gable(width, length, pitch_height, overhang=0.25, thickness=0.14)

# Exact C++ Manifold3D Watertight CSG Booleans:
csg_union(base, *others) | csg_subtract(base, *cutters) | csg_intersect(base, *others) | csg_hull(*meshes) | csg_slice(mesh, normal=(0,1,0), offset=0.0)

# Modifiers & Organic SDF:
subdivide(mesh, levels=1, crease_angle=42.0)
displace(mesh, strength=0.008, scale=12.0, kind="fbm", octaves=4, seed=0, mask_fn=None)  # kind: "fbm"|"hammered"|"worley"|"ridged"|"bark"
deform_taper(mesh, axis="y", start_scale=1.0, end_scale=0.5, power=1.0)
deform_bulge(mesh, amount=0.2, axis="y", center_t=0.5, width=0.3)
deform_bend(mesh, angle_deg=30.0, along_axis="x", bend_toward="y")
deform_twist(mesh, angle_deg=90.0, axis="y")
smooth_taubin(mesh, iterations=3) | shell(mesh, thickness=0.01)
SDF.sphere/ellipsoid/box/capsule/torus -> .smooth_union(o, k=0.05) / .smooth_subtract(o, k=0.05) -> .to_mesh(bmin, bmax, resolution=48)
```

### E. Architectural, Structural & Nature Kits
```python
strut(p0, p1, radius=0.08, segments=8) -> MeshData
space_truss(nodes, edges, radius=0.14, segments=8) -> MeshData
cantilever_truss_beam(p_back, p_front, depth_back=3.6, depth_front=1.0, width=1.2, bays=6, chord_r=0.18, web_r=0.10, segments=6)
net_panel(p00, p10, p11, p01, cols=12, rows=8, cord_radius=0.012, sag=0.0, skip_borders=())  # skip_borders=("top","bottom","left","right")
football_goal_assembly(width=7.32, height=2.44, depth_top=1.05, depth_bot=2.15, post_radius=0.065) -> (frame_mesh, net_mesh)
stadium_seat_mesh(width=0.46, depth=0.44, height=0.56) -> MeshData  # Contoured molded seat facing +Z, resting at Y=0!
procedural_pine_tree(height=6.8, crown_radius=1.85, seed=42) -> list[tuple[str, MeshData, Material]]
procedural_oak_tree(height=7.2, canopy_radius=2.9, seed=77) -> list[tuple[str, MeshData, Material]]
```

### F. Procedural PBR Materials & `TextureCanvas` (WATCH EXACT ARG ORDER!)
```python
# Procedural preset materials (1st arg is PRESET STRING, NOT an RGB tuple!):
mat_metal(kind="steel", roughness=None, tiling=(2.0, 2.0), seed=37)       # kind: "steel"|"iron"|"titanium"|"aluminum"|"chrome"|"gold"|"brass"|"copper"
mat_wood(species="ash", roughness=None, rings=11.0, tiling=(2.0, 2.0), seed=11)  # species: "ash"|"oak"|"walnut"|"pine"|"dark_timber"
mat_stone(kind="granite", tiling=(2.0, 2.0), seed=61)                     # kind: "granite"|"cobble"|"brick"|"slate_roof"|"terracotta_roof"|"plaster"|"rock"
mat_leather(color="brown", wrap_seams=True, roughness=0.58, tiling=(2.0, 2.0))   # color: "brown"|"tan"|"black"|"white"|"navy" OR (r,g,b)
mat_foliage(kind="pine", tiling=(2.0, 2.0))                               # kind: "pine"|"oak"|"autumn"
mat_forged_steel(name="forged_steel", base=(0.24,0.26,0.29), highlight=(0.6,0.63,0.68), hammered=0.8, roughness=0.34)
mat_carbon_fiber(name="carbon_fiber", dark=(0.06,0.07,0.085), light=(0.2,0.22,0.26), cells=24.0, roughness=0.24)
mat_bark(tiling=(2.0, 2.0)) | mat_terrain_biome(tiling=(14.0, 14.0))

# Custom-color named materials (1st arg is `name`, 2nd arg is `color=(r,g,b)` in 0..1!):
mat_solid(name="solid", color=(0.75, 0.75, 0.75), metallic=0.0, roughness=0.5, alpha=1.0, emissive=(0.0, 0.0, 0.0), double_sided=False)
mat_paint(name="paint", color=(0.85, 0.16, 0.14), roughness=0.22, metallic=0.12)
mat_emissive(name="emissive", color=(1.0, 0.75, 0.3), strength=1.0)

# Direct-color materials (1st arg is `color=(r,g,b)` in 0..1!):
mat_rubber(color=(0.10, 0.10, 0.11))
mat_glass(color=(0.78, 0.89, 0.95), alpha=0.42)
mat_water(color=(0.11, 0.36, 0.48), alpha=0.78)
mat_string(color=(0.88, 0.90, 0.38))

# High-Res 2D Graphic Canvas (NORMALIZED [0..1] coords: u=0 left..1 right, v=0 TOP..1 BOTTOM!):
c = TextureCanvas(width=1024, height=512, bg=(0.08, 0.12, 0.22))
c.rect(u0, v0, u1, v1, fill=(r,g,b), outline=(r,g,b), line_px=3)
c.line(u0, v0, u1, v1, color=(r,g,b), width_px=3)
c.ellipse(u0, v0, u1, v1, fill=..., outline=..., width_px=3)
c.arc(u0, v0, u1, v1, start_deg=0, end_deg=180, color=..., width_px=3)
c.text(u, v, "WORLD CHAMPIONSHIPS", color=(1.0, 1.0, 1.0), size_px=48, anchor="mm")
c.add_micro_grain(strength=0.04, freq=24.0, seed=17)
mat = c.to_material(name="banner", roughness=0.5, metallic=0.0, emissive=(0.0, 0.0, 0.0), bump_strength=0.0)
# Built-in canvases: make_football_pitch_material(), make_scoreboard_material(home, away, score, clock, banner), make_led_ribbon_material(text, bg, accent)
# Custom numpy RGB textures: mat_from_textures(name, albedo_rgb, mr_rgb=None, normal_rgb=None, metallic=0.0, roughness=0.65, emissive=(0,0,0), tiling=(1,1))
```

### G. `Scene`, Sockets, Hardware Instancing & Terrain
```python
scene = Scene("my_scene")
scene.add(name, mesh, material=None, pos=(0,0,0), rot=(0,0,0), scale=1.0, parent=None, tags=(), allow_overlap_with=())
scene.attach(child, child_socket, target, target_socket, offset=(0,0,0), twist_deg=0.0, embed=0.0, allow_overlap=True)
scene.seat_on(part, target=None, x=None, z=None, sink=0.0, align_normal=0.0)
scene.align(part, target, axis="y", mode="center"|"flush_min"|"flush_max"|"above"|"below", gap=0.0)
scene.allow_overlap(part_a, part_b)
scene.mirror_part(source, new_name, axis="x")
scene.radial_array(source, prefix, count, axis="y", center=(0,0,0), include_source=False)
scene.curve_array(template_mesh, material, prefix, curve, count, align=True, allow_overlap_with=())
scene.ground_all(y=0.0)

# Hardware Instancing (1 draw call for 10,000+ colored chairs, tables, lamps, barriers, trees!):
# `pieces`: list of `(suffix_str, MeshData, Material)` | `transforms`: list of 4x4 matrices (`mat4_trs(...)`)
# `colors`: optional list of `(r, g, b, a)` floats in 0..1 multiplying the template base color per instance!
scene.add_instances(group_name, pieces, transforms, colors=None)

# Terrain:
t = TerrainField(size_x=64, size_z=64, resolution=128, height_scale=8.0, ridge_weight=0.45, seed=42, valley_bowl=0.4)
t.erode(iterations=60).carve_river(pts_xz, width=5.0, depth=2.0).carve_road(pts_xz, width=2.6)
y_pad = t.flatten_pad(x, z, radius=4.5)
scene.add_terrain(t, add_water=True)
scene.scatter_on_terrain("pines", procedural_pine_tree(), count=50, min_spacing=3.0, sink=0.15)
```

### H. Rendering, Multi-Scale Inspection & Export
```python
# Programmatic Audit & Spatial Diagnostics:
rep = scene.audit(check_grounding=True)          # check_grounding=False for terrain/stadium scenes with skirt below Y=0
print(rep.to_compact_text(include_contacts=True))
scene.inspect_instances("group_name")            # Count, template dims, min/max Y, spacing
scene.inspect_region(center=(x,y,z), radius=5.0) # Every part/instance inside sphere
scene.raycast(origin=(x,y,z), direction=(dx,dy,dz), ignore=[...])  # Sightline / visibility verification!
scene.query("part_name") | scene.measure("part_a.top", "part_b.bottom")

# HD Visual Inspection (lighting: "studio" | "daylight" | "golden_hour" | "night_stadium"):
scene.render("overview.png", mode="pbr", layout="3x2", lighting="studio")
scene.render("minimap.png", mode="minimap", lighting="daylight")
scene.render("catalog.png", mode="catalog", lighting="studio")                     # HD isolated QA of EVERY InstanceGroup!
scene.render("prop_hd.png", mode="isolate", focus="group_or_part_or_wildcard*")    # HD 2x2 turntable of 1 isolated asset!
scene.render("interior.png", mode="pbr", layout="2x2", hide=["roof_*", "wall_south*"])  # Peel roof/walls cleanly!
scene.render("cut.png", mode="slice", slice_axis="x")                              # Cross-section cutaway
scene.render("joint.png", mode="closeup", focus="part_name")                       # Auto occlusion-avoiding closeup + X-Ray
scene.render_camera("pov.png", eye=(x,y,z), target=(x,y,z), fov=45.0, lighting="studio", label="POV", hide=None)
# Multi-shot Tour Sheet (`shots` MUST be a list of dicts!):
scene.render_tour(
    "tour.png",
    shots=[
        {"label": "1. Interior Wide POV", "eye": (0, 2.2, 10), "target": (0, 1.0, 0), "fov": 52.0},
        {"label": "2. Hero Table Macro", "eye": (1.8, 1.5, 2.0), "target": (0, 0.76, 0), "fov": 38.0},
        {"label": "3. Cutaway Floorplan", "eye": (14, 16, 18), "target": (0, 1.0, 0), "fov": 45.0, "hide": ["roof_*", "wall_south*"]},
    ],
    cols=2,
    tile_size=(800, 580),
    lighting="studio",
    title="MULTI-ANGLE INSPECTION TOUR",
)

# Export + Interactive 3D Viewer + Exported-GLB Topology Verification:
scene.export("output/model.glb")
write_html_viewer("output/model.glb", "output/model.html", title="My Model")
print(inspect_mesh_file("output/model.glb"))  # Verify open_edges=0, non_manifold_edges=0, inverted_edges=0, zero_area_tris=0, watertight=True!
```

---

## 4. Mandatory Multi-Scale Verification Loop (Do Not Skip!)

1. **Gate 1 — Mathematical Audit & Sightlines**: Run `scene.audit().to_compact_text(include_contacts=True)` + `inspect_instances()` + `raycast()` (for spectator/player sightlines). Fix **EVERY** `FLOATING`, `UNINTENDED_OVERLAP`, `NEAR_GAP`, `OPEN_EDGES`, `NON_MANIFOLD_EDGES`, `INVERTED_NORMALS`, and `ZERO_AREA_TRIS` warning!
2. **Gate 2 — Macro Structure (`3x2` + `minimap`)**: Check global proportions, silhouette, and layout.
3. **Gate 3 — Isolated Hero & Instanced Asset QA (`catalog` + `isolate`)**: Inspect EVERY hero assembly & instanced template (e.g. a single table, chair, net, barrier, tree, scoreboard) alone at 100% HD frame fill.
4. **Gate 4 — Enclosed Interior Architecture Rule (`hide=[...]`, `slice`, interior POV)**:
   - On indoor halls, rooms, stadiums, or covered buildings: ALWAYS render with `hide=["roof_*", "ceiling_*", "wall_south*"]` (and/or `slice`) so you inspect the interior layout unobstructed!
   - Include bright emissive ceiling light panels/fixtures + skylights or clerestory windows so interior POV shots (even with the roof ON!) look vivid, well-lit, and architectural instead of dark!
5. **Gate 5 — Human-Eye POV Tour & Macro Close-Ups (`render_tour`)**: Place cameras at real human eye height (`Y ≈ 1.65m`) inside the space + tight macro close-ups (`0.5–2m` away) on hero objects & text/signage!
6. **Gate 6 — Reference Check**: Compare your renders against the Phase 0 spec and reference images. Is every researched part present? Do proportions, colors, markings and signature details match the real subject? Fix every deviation, not just geometry errors.
7. **Iterate Across 2–3 Polish Passes**: Inspect EVERY rendered PNG visually (`read_file`), list concrete flaws (floating props, dull empty walls, clipped text, bad lighting, missing details), fix them cleanly in the script, and re-verify until every view looks extraordinary AND `inspect_mesh_file("output/...glb")` reports `watertight=True` with `0/0/0/0` defects!

---

## 5. Common Pitfalls (Avoid on First Try!)
- **Do NOT pass RGB tuples to `mat_metal` / `mat_wood` / `mat_stone`** — use preset strings (`mat_metal("steel")`, `mat_wood("oak")`, `mat_stone("plaster")`), or use `mat_solid("my_mat", (r, g, b), metallic=..., roughness=...)` / `mat_paint("my_paint", (r, g, b))` for arbitrary custom colors!
- **Do NOT pass pixel coordinates to `TextureCanvas`** — `rect/line/ellipse/text` use normalized `[0.0..1.0]` coordinates (`u=0.5, v=0.5` is center; `v=0` is top, `v=1` is bottom)!
- **Do NOT pass tuples to `scene.render_tour(..., shots=...)`** — each shot MUST be a `dict`: `{"label": "...", "eye": (x,y,z), "target": (x,y,z), "fov": 45.0}`.
- **Do NOT leave parent/overlap links undeclared** — when placing objects on a floor or attaching parts, either use `scene.attach` / `scene.seat_on` or pass `parent="..."` and `allow_overlap_with={...}` so `audit()` distinguishes intentional joints from accidental collisions!
- **Do NOT use `plane(..., thickness=0.0)`** on solid models — always pass `thickness > 0` or use `decal_plate(...)`!

## 6. CLI Quick Reference
- `uv run meshwork docs <overview|craft|primitives|curves|modifiers|materials|kits|sockets|terrain|control|all>`
- `uv run meshwork build script.py --out output/model.glb --render output/sheet.png --layout 3x2 --audit --viewer`
- `uv run meshwork render script.py --out output/view.png --mode <pbr|isolate|catalog|camera|slice|minimap|closeup> [--focus ...] [--hide "roof_*"] [--eye X Y Z --target X Y Z]`
- `uv run meshwork audit script.py --contacts --check-grounding`
- `uv run meshwork inspect script.py --instances <group> | --raycast OX OY OZ DX DY DZ | --region X Y Z R`
- `uv run meshwork repair broken.glb --out fixed.glb [--solid] [--thicken 0.001] [--check-only]`
