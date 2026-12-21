# Meshwork (`meshwork` v0.2.1)

**The agent-native alternative to Blender.**  
Engineered so AI agents create **extraordinarily detailed, architectural/AAA-grade, 100% watertight 3D assets and worlds by default** — props, weapons/tools, sports gear, UEFA-caliber stadiums, architecture, and eroded multi-biome maps — with effortless **multi-scale visual + programmatic control**, hardware GPU instancing, HDR Bloom PBR rendering, and zero blind coordinate math.

## Quick Start

```bash
uv sync --python 3.12 --extra dev
uv run pytest

# UEFA Football Stadium (7.1M faces, 12,904 colored instanced seats, twin mega-arches, FIFA pitch, Jumbotrons):
uv run meshwork build examples/football_stadium.py --out output/football_stadium.glb --render output/stadium_3x2.png --layout 3x2 --lighting golden_hour --audit --viewer

# Inspect individual repeated assets (trees, seats, dugouts, goals) at 100% HD fill:
uv run meshwork render examples/alpine_map.py --out output/map_tree_isolate.png --mode isolate --focus pine_forest
uv run meshwork render examples/alpine_map.py --out output/map_catalog.png --mode catalog

# Peel off roofs to inspect interiors & stand at pitch-level POV:
uv run meshwork render examples/football_stadium.py --out output/bowl.png --mode pbr --hide "roof_*" "floodlight_*" --lighting daylight
uv run meshwork render examples/football_stadium.py --out output/pitch_pov.png --mode camera --eye 36 1.8 2.5 --target 58 5.5 0 --fov 50 --lighting night_stadium
```

## Highlights (v0.2.1)
- **Zero Blind Coordinates**: Named **Sockets / Mating Frames** (`attach`, `seat_on`, `align`, `mirror_part`, `radial_array`, `curve_array`).
- **Always-Valid Watertight Geometry & UV Parity**: Every primitive and generator produces `0` open edges, `0` non-manifold edges, `0` inverted normals, and `0` float32 zero-area triangles, with unified Preview ↔ glTF 2.0 UVs, watertight `decal_plate(...)` decals, and built-in `meshwork repair` for external `.glb`/`.stl`/`.obj` files.
- **Hybrid Procedural Kernel & Architectural Kits**: Parallel-transport `sweep`, `loft_along_curve`, `revolve`, `extrude`, C++ `Manifold3D` CSG, Loop+crease `subdivide`, 3D `displace`, `SDF` Surface Nets, eroded `TerrainField` + river/road/pads, plus reusable kits (`cantilever_truss_beam`, `space_truss`, `football_goal_assembly`, `stadium_seat_mesh`, `procedural_pine_tree`, `procedural_oak_tree`).
- **Hardware Instancing + Per-Instance Colors**: Render **10,000–50,000+ colored instances** in a single GPU draw call (< 3ms).
- **Procedural PBR & `TextureCanvas`**: Seamless 384px periodic textures + high-res 2D `TextureCanvas` for FIFA pitch markings, HD scoreboards, LED ribbons, and signage.
- **Uncompromising Multi-Scale Agent Control**:
  - Mathematical: `audit()`, exact `raycast()` sightline verification, `inspect_instances()`, `inspect_region()`, `query()`, `measure()`.
  - Visual (HDR PBR + Optical Bloom + 2048px PCF Shadows + 4 lighting presets: `studio`, `daylight`, `golden_hour`, `night_stadium`): `pbr` (`2x2`/`3x2`), `part_id`, `wireframe`, `xray`, occlusion-aware `closeup`, `isolate`, `catalog`, `slice`, `minimap`, free `camera`, and multi-shot `tour`, with `hide`/`solo` glob layer peeling.
  - Standalone interactive Three.js browser viewer (`meshwork view model.glb`).
- **6-Tool Persistent MCP Server**: `uv run meshwork-mcp` ([docs/MCP_SETUP.md](docs/MCP_SETUP.md)).

## Docs
- [ARCHITECTURE.md](ARCHITECTURE.md) — System Architecture & Technical Design
- [docs/MCP_SETUP.md](docs/MCP_SETUP.md) — MCP Server Setup Guide
- [skills/meshwork/SKILL.md](skills/meshwork/SKILL.md) — Plug-and-Play Mastercraft Agent Skill
