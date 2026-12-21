# Meshwork Modeling Agent Guidelines

**EFFORT LEVEL IS MAXIMUM BY DEFAULT.** Never deliver a minimalist toy approximation when asked to build a real-world object, room, sports hall, stadium, vehicle, or environment.

> **Zero Source-Reading Contract for External Modeling Agents**: When building 3D models with Meshwork, treat `meshwork` as an installed black-box 3D engine — **do NOT inspect or read `src/meshwork/` engine source files**. Every exact API signature, material preset, socket convention, CLI flag, and craft workflow you need is self-contained in `skills/meshwork/SKILL.md` and `uv run meshwork docs [topic|all]`.

### 0. Research First (Required Before Any Geometry)
A model must know what it is drawing. Before modeling, identify the exact subject (make/model/standard), **research it** (web/image search, spec sheets, regulations), and capture real dimensions, the part breakdown, materials/finishes, and signature details in a spec docstring at the top of the script. If you have no web access, state your assumptions explicitly. Ask the user only when an ambiguity would change the model. After building, compare renders against the spec and reference images (Gate 6).

### 1. The 4-Layer Craftsmanship Checklist (Required on Every Model)
1. **Layer 1 — Iconic Silhouette & Real-World Exact Scale (meters, Y-up)**:
   - Use real engineering proportions (`105×68m` FIFA pitch, `7.32×2.44m` goal, `0.86m` pickaxe, `0.686m` racket).
   - Never use raw un-beveled cubes for hero shapes; use `sweep`, `loft_along_curve`, `revolve`, `bevel > 0`, curved ribs, arches, and stepped profiles.
2. **Layer 2 — Secondary Structural Engineering**:
   - Build what makes the object structurally believable: tubular roof trusses, compression rings, exoskeleton ribs, stair aisles, vomitories, glass balustrades, bridge vaults & approach ramps, half-timber wall framing, multi-branch tree boughs (`procedural_pine_tree`, `procedural_oak_tree`).
3. **Layer 3 — Tertiary Hero Micro-Details**:
   - Add the details that provoke awe in close-up shots: thousands of hardware-instanced contoured stadium seats with team mosaic coloring, 3D tensioned goal nets, corner flags, glass team dugouts, LED ad ribbons, HD Jumbotron scoreboards, brass rivets, locking wedges, helical overgrips, stone chimneys, glowing warm windows.
4. **Layer 4 — Rich PBR Materials, Custom Canvases & Atmospheric Lighting**:
   - Combine procedural materials (`mat_forged_steel`, `mat_wood`, `mat_carbon_fiber`, `mat_stone`, `mat_bark`) with `TextureCanvas` for razor-sharp markings, pitches, signage, and displays.
   - Choose the lighting preset that showcases the scene best (`studio` for props, `daylight` for outdoor maps, `golden_hour` or `night_stadium` for dramatic architectural & stadium lighting with optical HDR Bloom!).

### 2. Quality-First Multi-Scale Inspection Protocol (Never Inspect Blind!)
In verification, **visual and spatial quality ALWAYS beats skimping on inspection**. Never approve a large scene from a single zoomed-out render!

1. **Gate 1 — Mathematical & Programmatic Control**:
   - Run `scene.audit().to_compact_text(include_contacts=True)` — resolve every `FLOATING`, `UNINTENDED_OVERLAP`, `NEAR_GAP`, or `DEGENERATE` issue.
   - For instanced assets (trees, seats, boulders, lamps), run `scene.inspect_instances("group_name")` to verify real dimensions, counts, spacing, and terrain clearance.
   - For architectural sightlines or camera clearances (e.g. stadium upper-tier rows seeing the touchline), verify mathematically with `scene.raycast(eye, dir)`.
2. **Gate 2 — Macro Structure (`3x2` + `minimap`)**:
   - Render `mode="pbr", layout="3x2"` (includes Part-ID + legend) and `mode="minimap"` for maps/venues.
3. **Gate 3 — Isolated Asset QA (`mode="catalog"` & `mode="isolate"`)**:
   - Run `mode="catalog"` to inspect **every repeated/instanced template individually at 100% HD fill** (trees, rocks, stadium seats, dugouts, goals, cottages).
   - Inspect specific hero sub-assemblies alone via `mode="isolate", focus="pine_forest"` or `focus="cottage_west_*"`!
4. **Gate 4 — Interior Layer Peel (`hide=[...]`, `slice`, `xray`)**:
   - On covered structures (stadiums, buildings, vehicles), render with `hide=["roof_*", "truss_*"]` so you inspect the interior bowl/rooms completely unobstructed!
5. **Gate 5 — Human-Eye POV Tour & Macro Close-Ups (`render_tour` / `render_camera` / `closeup`)**:
   - Place free cameras INSIDE the scene (`render_tour` with pitch-level, spectator-seat, street-level, facade, and roof-truss shots) + occlusion-aware `closeup` on critical joints.
   - Inspect every rendered PNG critically and iterate across 2–3 refinement passes until EVERY angle (from 200m aerial down to 1m close-up) looks extraordinary!
6. **Gate 6 — Reference Check**:
   - Compare renders against the research spec and reference images. Check dimensions, parts, materials, markings, and signature details, then correct any discrepancies.
