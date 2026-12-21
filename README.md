<div align="center">

# ⬡ MESHWORK

### The 3D engine built for AI agents, not for mice.

**Describe a stadium. Get a stadium.** &nbsp;·&nbsp; 7M-triangle arenas, watertight laptops, whole alpine valleys — procedurally built, self-audited and rendered on your GPU in seconds.

![Python](https://img.shields.io/badge/python-3.11%20→%203.13-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-13%20passing-2ea44f)
![Geometry](https://img.shields.io/badge/mesh%20health-0%20open%20·%200%20non--manifold%20·%200%20inverted-00c2ff)
![MCP](https://img.shields.io/badge/MCP-ready-8A2BE2)
![Engine](https://img.shields.io/badge/CSG-Manifold3D-orange)

<br/>

<img src="docs/assets/hero_stadium.jpg" alt="Aether Arena — 7.1M triangle stadium built entirely by script" width="920"/>

<sub><b>Aether Arena</b> · 216 × 178 × 56 m · 7,149,496 faces · 12,904 individually colored seats · 28 roof trusses · 2048px FIFA pitch — one Python script, one GPU draw call for the seats.</sub>

</div>

---

## Why Meshwork?

Blender is a phenomenal tool — **for humans**. It's built around a viewport, a mouse, and a million UI buttons. Hand it to an AI agent and you get fragile `bpy` scripts, blind `(x, y, z)` guesswork, and models that look right until you rotate the camera.

**Meshwork is what a 3D suite looks like when the user is an agent.**

|  | Blender (`bpy`) | OpenSCAD-style CSG | **Meshwork** |
| :--- | :--- | :--- | :--- |
| **Built for** | Humans + viewport | Engineers, blocky parts | **AI agents, end-to-end** |
| **Placing parts** | Blind coordinate math | Manual transforms | **Semantic sockets** — `attach`, `seat_on`, `align` |
| **Organic shapes** | BMesh / modifier stacks | Very limited | **Sweeps, lofts, Loop subdivision, SDF, displacement** |
| **Whole worlds** | Heavy manual scripting | ✗ | **Eroded terrain, rivers, roads, instanced forests** |
| **Is the mesh valid?** | You find out in Meshy/Slicer | Usually | **Guaranteed watertight, audited on every part** |
| **Seeing the result** | Slow Cycles / EEVEE setup | Flat shaded | **HDR PBR + bloom + shadows in < 100 ms, from any camera, inside any room** |
| **Spatial awareness** | None | Basic | **Contact graph, raycasts, sightlines, measurements** |
| **10,000+ repeated objects** | Painful | ✗ | **True GPU instancing + per-instance colors** |
| **Token cost** | Enormous scripts | Low | **6-tool MCP server, ~550 tokens of schema** |

> Meshwork isn't trying to replace Blender's sculpting, animation or Cycles. It's the thing you give an agent so it can **build, check and ship** real 3D assets without a human in the loop.

---

## ✨ What makes it different

### 🔩 Zero blind coordinate math
Every part exposes named **sockets** — `top`, `bottom`, `front`, `back`, `left`, `right`, `center`, plus `start` / `mid` / `end` on curves. Parts snap together by meaning, not by magic numbers.

```python
from meshwork import *

def build() -> Scene:
    scene = Scene("mallet")
    shaft = scene.add("shaft", cylinder(0.03, 0.6, bevel=0.004), material=mat_wood("ash"))
    head  = scene.add("head",  box(0.3, 0.08, 0.08, bevel=0.01), material=mat_forged_steel())
    scene.attach(head, "bottom", shaft, "top", embed=0.005)   # no coordinates. ever.
    scene.ground_all(0.0)
    return scene
```

### 💧 Always-valid, watertight geometry
Every generator ships **0 open edges · 0 non-manifold edges · 0 inverted normals · 0 zero-area triangles** — checked in float32 export precision. Models go straight into Meshy, slicers and game engines. `meshwork repair` even fixes *other people's* broken `.glb` / `.stl` / `.obj` files for free.

### 👁 Inspection that never lies
Agents are told to *never* approve a big scene from one zoomed-out shot. Meshwork makes the whole ladder cheap:

| Gate | Tool |
| :--- | :--- |
| **Math** | `audit()` · `raycast()` sightlines · `inspect_instances()` · `measure()` |
| **Macro** | `3x2` sheets · top-down `minimap` with metric grid |
| **Every repeated asset** | `catalog` — each seat, tree and goal alone at 100% frame fill |
| **Inside the building** | `hide=["roof_*"]` · `slice` cutaways · `xray` |
| **Human eye** | free POV `camera` + multi-shot `tour` from seat level, pitch level, street level |

### ⚡ Absurdly fast
No per-vertex Python loops. NumPy vectorization + OpenGL hardware instancing: **10,000–50,000+ instances build and render in under 3 seconds.**

### 🎨 Real materials, real signage
Procedural PBR (wood, forged steel, carbon fiber, granite, bark…) and a high-res **`TextureCanvas`** for razor-sharp pitch markings, scoreboards, LED ribbons and logos — upright and unmirrored in the preview **and** in the exported `.glb`.

---

## 🖼 Showcase

Every model below is **one script in [`examples/`](examples/)**, passes `audit()` with 0 errors, and exports as a watertight `.glb` + a standalone interactive Three.js viewer.

<table>
<tr>
<td width="50%"><img src="docs/assets/laptop.jpg" alt="MSI Thin 15 laptop"/><br/><b>MSI Thin 15</b><br/><sub>360 × 245 × 334 mm · 33 parts · CSG-carved ports & vents · 84 backlit keys · 19.5K faces</sub></td>
<td width="50%"><img src="docs/assets/hall.jpg" alt="Championship table tennis hall"/><br/><b>Championship Table Tennis Hall</b><br/><sub>33 × 24 × 11 m · 99 parts + 21 instance groups · 4 regulation courts · Warren trusses · 339K faces<br/>Built by an external agent from a <b>one-sentence prompt</b>.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/assets/alpine.jpg" alt="Alpine river valley map"/><br/><b>Alpine River Valley</b><br/><sub>64 × 64 m eroded terrain · river, stone bridge, cottages, watchtower · 58 pines, 14 oaks, 32 boulders · 884K faces</sub></td>
<td width="50%"><img src="docs/assets/racket.jpg" alt="Carbon tennis racket"/><br/><b>Pro Carbon Tennis Racket</b><br/><sub>0.692 m (exact 27") · 16×19 interwoven 3D strings · carbon twill · helical overgrip · 22K faces</sub></td>
</tr>
</table>

| Showcase | Script | Faces | Mesh health | Audit |
| :--- | :--- | ---: | :---: | :---: |
| UEFA Aether Arena | `examples/football_stadium.py` | 7,149,496 | 0 / 0 / 0 / 0 | ✅ |
| Alpine River Valley | `examples/alpine_map.py` | 879,358 | 0 / 0 / 0 / 0 | ✅ |
| Table Tennis Hall | `examples/table_tennis_hall.py` | 339,500 | 0 / 0 / 0 / 0 | ✅ |
| Tennis Racket | `examples/tennis_racket.py` | 22,552 | 0 / 0 / 0 / 0 | ✅ |
| MSI Thin 15 | `examples/msi_thin_15.py` | 19,578 | 0 / 0 / 0 / 0 | ✅ |
| Forged Pickaxe | `examples/pickaxe.py` | 13,392 | 0 / 0 / 0 / 0 | ✅ |

<sub>Measured on an RTX 3050 Laptop GPU.</sub>

---

## 💬 Prompt gallery — just ask

Meshwork's agent skill carries the whole craft standard (real-world scale, structural engineering, hero details, PBR + lighting, multi-scale QA), so **short prompts are enough**. The engine fills in the engineering. Drop any of these into your agent with the MCP server or skill connected.

> [!NOTE]
> The prompts below are written in the style that works well with Meshwork. The table tennis hall in the gallery was built by an external agent from a one-sentence prompt of exactly this kind, with zero source-reading.

### 🏟 Architecture & venues

```text
Build a championship table tennis hall.
```

```text
Build a 40,000-seat UEFA football stadium with a twin-arch roof, a regulation
FIFA pitch, colored seating bowls, floodlights and big screens.
Render it at night.
```

```text
Build a medieval tavern with half-timber framing, a stone chimney, glowing
windows and a hanging sign. Show me the interior with the roof peeled off.
```

### 🌄 Worlds & terrain

```text
Make a 64 m alpine river valley: eroded mountains, a river, a stone arch bridge,
three cottages, a watchtower and a pine and oak forest. Golden-hour lighting.
```

```text
Make a desert canyon with a dry riverbed, a rope bridge and a small trading
post. Scatter boulders and dead trees. Give me a top-down minimap.
```

### 💻 Products & hard-surface props

```text
Model an MSI Thin 15 gaming laptop, open at 110 degrees: real port layout,
backlit keyboard, thermal vents, upright logos and palmrest stickers.
```

```text
Make a vintage rangefinder camera in brushed brass and black leather, with a
working-looking lens barrel, dials and a film advance lever.
```

### 🏓 Sports gear & tools

```text
Make a pro carbon tennis racket at exact 27-inch size, with woven strings,
carbon twill, a helical overgrip and a dampener.
```

```text
Make a forged medieval pickaxe with hammered steel, riveted langets,
brass ferrules and a leather-wrapped grip.
```

### 🔍 Prompts that make the agent *prove* it

```text
Now inspect it properly: audit for floating parts, show every repeated asset on
its own, peel the roof off, and give me three human-eye-height POV shots.
```

```text
Verify the upper-tier seats can actually see the touchline with a raycast,
then fix anything that fails.
```

```text
Export a watertight .glb and an interactive HTML viewer, and confirm the
exported file has zero open edges.
```

### 🧠 Tips for great results

- **Say *what*, not *how*.** "Build a tavern" beats a list of boxes. The skill derives real dimensions and detail layers by itself.
- **Name the mood.** `studio` for props, `daylight` for halls, `golden_hour` or `night_stadium` for drama.
- **Ask for a QA pass.** The agent has `audit`, `raycast`, `catalog`, `isolate` and `tour` at its disposal. Telling it to use them is the fastest way to a better model.
- **Iterate in small edits.** "Move the scoreboard higher", "make the roof slate", "add a second tier": the MCP `scene_edit` tool patches the model with automatic undo.

---

## 🚀 Quick start

```bash
git clone https://github.com/HakanBabus/Meshwork.git && cd Meshwork
uv sync --python 3.12 --extra dev
uv run pytest
```

Build a model, audit it, render a contact sheet, export a `.glb` and an interactive viewer — in one command:

```bash
uv run meshwork build examples/football_stadium.py \
    --out output/football_stadium.glb \
    --render output/stadium_3x2.png --layout 3x2 --lighting golden_hour \
    --audit --viewer
```

Look closer — at *anything*:

```bash
# Every tree, alone, at 100% frame fill
uv run meshwork render examples/alpine_map.py --out output/trees.png --mode isolate --focus pine_forest
uv run meshwork render examples/alpine_map.py --out output/catalog.png --mode catalog

# Peel the roof off and stand on the pitch
uv run meshwork render examples/football_stadium.py --out output/bowl.png --hide "roof_*" "floodlight_*" --lighting daylight
uv run meshwork render examples/football_stadium.py --out output/pov.png --mode camera \
    --eye 36 1.8 2.5 --target 58 5.5 0 --fov 50 --lighting night_stadium

# Fix a broken mesh from anywhere
uv run meshwork repair broken.glb --out fixed.glb
```

**Lighting presets:** `studio` · `daylight` · `golden_hour` · `night_stadium`

---

## 🤖 Plug it into your agent

Meshwork ships a **6-tool MCP server** with persistent sessions, transactional rollback on errors, and instant undo/redo — so an agent can iterate on a model the way you iterate in a viewport.

```json
{
  "mcpServers": {
    "meshwork": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/Meshwork", "meshwork-mcp"]
    }
  }
}
```

| Tool | What the agent does with it |
| :--- | :--- |
| `scene_run` | Build or patch a scene; auto-rollback on error, auto-audit |
| `scene_inspect` | `audit` · `contacts` · `raycast` · `instances` · `region` · `sockets` · `measure` |
| `scene_render` | PBR, part-ID, wireframe, x-ray, close-up, isolate, catalog, slice, minimap, camera, tour |
| `scene_edit` | `move` · `rotate` · `attach` · `seat_on` · `material` · `delete` · `undo` · `redo` |
| `scene_export` | `.glb` `.gltf` `.obj` `.stl` `.ply` + single-file Three.js viewer |
| `scene_docs` | On-demand API cheat sheets — nothing to memorize up front |

There's also a drop-in **agent skill** — [`skills/meshwork/SKILL.md`](skills/meshwork/SKILL.md) — that carries the entire API and the *Mastercraft* standard, so an agent can build from a one-line prompt **without ever reading engine source**. Full setup: [docs/MCP_SETUP.md](docs/MCP_SETUP.md).

---

## 🧱 Under the hood

```text
 Agent interfaces      MCP server · CLI · Python DSL · SKILL.md
          │
 Semantic scene        sockets · constraints · hardware instancing · contact-graph auditor
          │
 Geometry kernel       parallel-transport sweeps/lofts · revolve · Manifold3D CSG
                       Loop+crease subdivision · displacement · SDF · eroded terrain
          │
 Materials & export    procedural PBR · TextureCanvas · glTF 2.0 / GLB (true instancing)
          │
 GPU studio            ModernGL · HDR + bloom · 2048px PCF shadows · MSAA · ACES filmic
```

Design decisions, in depth: [ARCHITECTURE.md](ARCHITECTURE.md).

**Conventions:** right-handed · **Y-up** · meters · ground at `Y = 0` · OpenGL/glTF UVs (`v = 0` bottom-left).

---

## 📚 Docs

- [ARCHITECTURE.md](ARCHITECTURE.md) — why it's built this way
- [docs/MCP_SETUP.md](docs/MCP_SETUP.md) — connect Claude Code, Cursor, Antigravity, Windsurf…
- [skills/meshwork/SKILL.md](skills/meshwork/SKILL.md) — the complete agent skill & API reference
- `uv run meshwork docs all` — the same reference, from the CLI

<div align="center">
<br/>

**Build the thing. Check the thing. Ship the thing.**

</div>
