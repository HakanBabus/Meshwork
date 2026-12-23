<div align="center">

**English** · [Türkçe](README.tr.md)

# Meshwork

**3D models your AI agent can actually finish.**

Game props, products, rooms, and whole worlds, written as Python and checked before they ship.

[![Tests](https://github.com/HakanBabus/Meshwork/actions/workflows/tests.yml/badge.svg)](https://github.com/HakanBabus/Meshwork/actions/workflows/tests.yml)
![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11–3.13-3776AB?logo=python&logoColor=white)
![MCP ready](https://img.shields.io/badge/MCP-ready-8A2BE2)
![MIT license](https://img.shields.io/badge/license-MIT-2ea44f)

<img src="docs/assets/living_room.jpg" alt="Living room at dusk with a lit fireplace, a cream sofa, a patterned rug, and warm lamps" width="100%"/>

[Start](#start) · [How it works](#agents-stop-too-early-meshwork-doesnt-let-them) · [Gallery](#gallery) · [Agent skill](skills/meshwork/SKILL.md) · [MCP](docs/MCP_SETUP.md)

</div>

## One sentence made that room

> Read `skills/meshwork/SKILL.md`, then build a **cozy modern living room** in `output/living_room`.

That was the whole request. Claude Sonnet 5.6 took 12 minutes and three review rounds. It chose the furniture, the fireplace, and the light itself, and its [model.py](examples/living_room/model.py) is as it wrote it, except that we later lowered three blanket rolls by 1 cm when a stricter audit found them hovering over their basket. <sub>The picture was rendered later from the same script, after we improved the floorboard material.</sub>

## Agents stop too early. Meshwork doesn't let them.

Ask an agent for a 3D model and you usually get grey boxes and a cheerful "done". Meshwork puts the agent through one command that keeps saying no until the work holds up:

```console
$ uv run meshwork forge examples/chronograph
brief > build 4.0s > spec > MESH FAIL
  - OPEN_EDGES buckle: 6 open boundary edges in float32 precision.
NEXT: fix the geometry in model.py.
```

Each run checks the gates in order, stops at the first problem, and prints one next step.

```mermaid
flowchart LR
  A[Brief] --> B[Build] --> C[Spec] --> D[Mesh] --> E[Craft] --> F[Look] --> G([Shipped])
  F -- fix what looks cheapest --> B
```

| Gate | The agent can't pass until |
| :-- | :-- |
| **Brief** | it has named the exact subject, its sources, and its real size |
| **Build** | the script runs; a wrong call gets the right signature back |
| **Spec** | measured size, parts, and triangle budget match the brief |
| **Mesh** | geometry is closed and clean, and every part and instance really touches what holds it up |
| **Craft** | it scores 80/100 on edges, facets, detail, finishes, texture scale, and flickering coplanar faces |
| **Look** | it has reviewed the renders, named the weakest part, and changed it; two rounds at least |

Then you get `model.glb`, two LODs for game assets, a browser viewer, and a finished hero image. Parts are joined by material on the way out, so the gramophone below ships as 24 draw calls instead of 130.

<table>
<tr>
<td width="50%"><img src="docs/assets/watch_before.jpg" alt="First round: the watch dial is buried under bare steel"/></td>
<td width="50%"><img src="docs/assets/watch_after.jpg" alt="Final: a detailed blue chronograph on a leather strap"/></td>
</tr>
<tr>
<td><b>Before.</b> Every numeric check passed with the dial buried inside the case. The forced review caught it. <sub>(Bug recreated for this picture.)</sub></td>
<td><b>Shipped.</b> After the review rounds. <a href="examples/chronograph/model.py">Source</a></td>
</tr>
</table>

## Start

You need [uv](https://docs.astral.sh/uv/) and OpenGL 4.3 for path-traced images (3.3 is enough for previews). Without a GPU, software OpenGL such as Mesa works too, just slower.

```bash
git clone https://github.com/HakanBabus/Meshwork.git
cd Meshwork
uv sync
uv run meshwork forge output/my_model
```

Then tell your agent:

> Read `skills/meshwork/SKILL.md`, then build a **game-ready sci-fi supply crate under 15k triangles** in `output/crate`.

For MCP clients, add the server. Its `forge` tool runs the same gates. Details are in [docs/MCP_SETUP.md](docs/MCP_SETUP.md).

```json
{
  "mcpServers": {
    "meshwork": {
      "command": "uv",
      "args": ["run", "--extra", "mcp", "--directory", "/path/to/Meshwork", "meshwork-mcp"]
    }
  }
}
```

## Light to run

- The core install is 68 MB with NumPy included. MCP support and mesh repair are optional extras.
- `import meshwork` takes about 0.7 s. The arcade cabinet goes from script to audited, textured GLB in about 3 s.
- It writes GLB, glTF, USDZ, OBJ, STL, PLY, 3MF, and STEP itself, with no export libraries.

<sub>Measured on a Windows laptop with Python 3.12.</sub>

## Easy on tokens

- The skill is about 1,700 tokens. API topics load only when needed.
- A forge run prints nine lines at most.
- Each review round is one image: the whole model twice, plus close-ups that move on to new parts every round.
- Rendering is cached, so an unchanged model is never drawn twice.

## Gallery

<img src="docs/assets/gramophone.jpg" alt="Antique gramophone with a petalled brass horn, an oak cabinet, and a shellac record" width="100%"/>

<a href="examples/gramophone/model.py">Gramophone</a> · 97,480 triangles, two LODs, 24 draw calls. The turntable, crank, tone arm, and brake are separate, so a game can move them.

<img src="docs/assets/shrine.jpg" alt="Red torii gate and a small shrine under a cherry tree, on a floating island at sunset" width="100%"/>

<a href="examples/blossom_shrine/model.py">Blossom shrine</a> · 128,424 triangles, two LODs

<img src="docs/assets/arcade.jpg" alt="Arcade cabinet with a glowing marquee, invaders on the screen, and lit coin slots" width="100%"/>

<a href="examples/arcade_cabinet/model.py">Arcade cabinet</a> · 19,272 triangles, two LODs

<table>
<tr>
<td width="50%"><img src="docs/assets/laptop.jpg" alt="Gaming laptop with a lit keyboard"/><br/><a href="examples/msi_thin_15.py">Gaming laptop</a> · 19.5k triangles</td>
<td width="50%"><img src="docs/assets/racket.jpg" alt="Carbon tennis racket"/><br/><a href="examples/tennis_racket.py">Tennis racket</a> · woven strings, 22.5k</td>
</tr>
<tr>
<td><img src="docs/assets/stadium.jpg" alt="Football stadium at night"/><br/><a href="examples/football_stadium.py">Football stadium</a> · 12,904 seats, 7.1M</td>
<td><img src="docs/assets/alpine.jpg" alt="Alpine valley diorama with a forest and watchtower"/><br/><a href="examples/alpine_map.py">Alpine valley</a> · eroded terrain and 72 trees, 1.6M</td>
</tr>
</table>

Every image comes straight from Meshwork's own path tracer, with no Blender and no retouching:

```bash
uv run meshwork photo examples/msi_thin_15.py -o laptop.png --lighting studio_dark
```

## What a model looks like

```python
from meshwork import *

def build() -> Scene:
    s = Scene("lamp")
    s.add("base", cylinder(0.09, 0.02, bevel=0.004), mat_metal("brass"))
    s.add("stem", cylinder(0.008, 0.30, bevel=0.001), mat_metal("brass"))
    s.attach("stem", "bottom", "base", "top", embed=0.002)
    s.ground_all(0.0)
    return s
```

Parts join by named sockets, so the agent isn't guessing coordinates. Underneath:

| | |
| :-- | :-- |
| **Shapes** | bevelled solids, sweeps, lofts, lathes, booleans, SDF blends |
| **Soft goods** | pillows, upholstery, curtains, throws |
| **Nature** | terrain with erosion and rivers, trees in three seasons, rocks, grass |
| **Finishes** | wood, floorboards, metal, leather, stone, woven fabric, and a canvas for labels and artwork |
| **Light** | eight presets, and every lamp in the scene really lights it |
| **Scale** | hardware instancing for tens of thousands of copies |

## Blender vs Sculta vs Meshwork

| | Blender | [Sculta](https://github.com/wrong-nebula/sculta) | **Meshwork** |
| :-- | :-- | :-- | :-- |
| **Built for** | artists, with an app to work in | agents making CAD-style parts | **agents making finished assets and scenes** |
| **The agent writes** | `bpy` scripts | its own pipe language | **plain Python** |
| **Stops unfinished work** | no | strict geometry checks and lint | **six gates, with at least two visual reviews** |
| **Textures** | full node editor, painting, baking | colour, metal, and roughness values | **procedural wood, leather, fabric, stone, and drawn artwork** |
| **Final image** | Cycles and EEVEE | quick CPU preview | **built-in GPU path tracer** |
| **Terrain and trees** | yes, by hand or with add-ons | in a separate tool | **built in** |
| **Game LODs** | set up yourself | decimate yourself | **two, made automatically** |
| **Characters and animation** | ✅ the best choice here | in a separate tool | ❌ |
| **STEP for CAD** | ❌ without an add-on | ✅ exact curves | flat facets only |
| **Install** | about 950 MB | ✅ about 1.7 MB | 68 MB |
| **Works without a GPU** | yes, slower | ✅ yes | yes, slower, with software OpenGL |
| **License** | GPL | GPL-3.0 | **MIT** |

<sub>Sculta's details and Blender's install size come from Sculta's README. We haven't benchmarked the three against each other. More in [Meshwork and Sculta](docs/VS_SCULTA.md).</sub>

## More

[Agent skill](skills/meshwork/SKILL.md) · [MCP setup](docs/MCP_SETUP.md) · [Architecture](ARCHITECTURE.md) · [MIT license](LICENSE)

Built something good? Open a pull request with its forge folder and we'll add it to the gallery.
