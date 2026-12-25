<div align="center">

**English** · [Türkçe](README.tr.md)

# Meshwork

**3D models your AI agent can actually finish.**

[![Tests](https://github.com/HakanBabus/Meshwork/actions/workflows/tests.yml/badge.svg)](https://github.com/HakanBabus/Meshwork/actions/workflows/tests.yml)
![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11–3.13-3776AB?logo=python&logoColor=white)
![MCP ready](https://img.shields.io/badge/MCP-ready-8A2BE2)
![MIT license](https://img.shields.io/badge/license-MIT-2ea44f)

<img src="docs/assets/living_room.jpg" alt="Living room at dusk with a lit fireplace, a cream sofa, a patterned rug, and warm lamps" width="100%"/>

*"Build a cozy modern living room."* One sentence, 12 minutes, Claude Sonnet 5.6. [See the script](examples/living_room/model.py).<br/>
<sub>Touched up since: three blankets lowered by 1 cm, and a better floor material in the engine.</sub>

[Film](#two-models-one-short-film) · [How it works](#it-says-no-until-the-work-holds-up) · [Gallery](#gallery) · [Install](#for-agents) · [Compare](#which-tool-for-what)

</div>

## Paste this to your agent

```text
Follow https://raw.githubusercontent.com/HakanBabus/Meshwork/master/skills/meshwork/SKILL.md
and build a game-ready sci-fi supply crate under 15k triangles.
```

You get a textured `model.glb`, a viewer that opens in the browser, and a path-traced `hero.png`. With a triangle budget you also get two LODs and collision shapes for your game:

<img src="docs/assets/game_files.jpg" alt="The same gramophone three times: the full model with 97,600 triangles, the second LOD with 17,162, and 18 coloured convex collision shapes" width="100%"/>

<sub>GLB files pass the official Khronos validator with no errors and import into Blender 4.5 at the right size. Godot, Unity, and Unreal imports are not tested yet.</sub>

## It moves

<img src="docs/assets/little_gardener.webp" alt="A small yellow robot rolls up to a flower pot, waters it, and a red flower grows and opens" width="270" align="right"/>

Any model can move, not only game assets: a lid that opens, a crank that turns, an arm with several joints, a stalk that bends, a product that assembles itself.

```python
s.movable("lid", "lid_*", pivot="hinge")
s.animate("lid", "open", turn=("x", -100), seconds=0.8)
s.assemble()   # an exploded view in one line
```

- The clips are in the GLB. Blender 4.5 opens them, bones included, and the browser viewer has a button for each.
- Every clip is played before it ships. A door that swings through its frame or a drawer that slides right out is refused.
- Scripts can hold camera shots too. `meshwork film` turns them into an MP4, wide or 9:16, with captions, motion blur, and your music.

[Script of this short](examples/little_gardener/model.py) · `meshwork docs animation`

<br clear="right"/>

## Try it yourself first

You need `git` and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv brings Python. This builds the arcade cabinet from the gallery and opens it in your browser:

```bash
uvx --from git+https://github.com/HakanBabus/Meshwork meshwork demo --open
```

If no picture appears, run `meshwork doctor` the same way. It says what is missing.

<details>
<summary><b>Install it as a Claude Code plugin</b></summary>

<br/>

```bash
claude plugin marketplace add HakanBabus/Meshwork
claude plugin install meshwork@meshwork
```

This adds the skill and the MCP server. Then just ask for a model.

</details>

## Two models, one short film

<img src="docs/assets/film/preview.webp" alt="Silent loop: a fishing boat in a storm, a keeper lighting the lamp, the beam finding the boat, and the boat at the jetty in the morning" width="100%"/>

*"One Light Is Enough"*, a 30-second film. A boat is lost in a storm, a keeper lights the lamp, and by morning everyone is home. This is a silent 9-second cut.

<table>
<tr>
<td width="50%"><img src="docs/assets/cards/lighthouse.jpg" alt="Red and white lighthouse on a rock islet with a keeper's cottage and a timber jetty"/><br/><a href="examples/lighthouse/model.py">Lighthouse</a> · 121k triangles, 5.1 MB GLB</td>
<td width="50%"><img src="docs/assets/cards/fishing_boat.jpg" alt="Blue wooden fishing boat with a lit wheelhouse, a mast, and tyre fenders"/><br/><a href="examples/fishing_boat/model.py">Fishing boat</a> · 68k triangles, 3.2 MB GLB</td>
</tr>
</table>

**What Meshwork made:** the lighthouse islet and the boat, nothing else. The sea, sky, rain, light beam, and camera come from a separate WebGL2 renderer written for the film. The people are 2D silhouettes. Blender was not used.

<details>
<summary><b>More frames from the film</b></summary>

<br/>

<table>
<tr>
<td width="50%"><img src="docs/assets/film/boat.jpg" alt="The boat on dark waves, its wheelhouse glowing"/></td>
<td width="50%"><img src="docs/assets/film/light.jpg" alt="The keeper on the gallery as the lamp comes on"/></td>
</tr>
<tr>
<td><img src="docs/assets/film/beam.jpg" alt="The beam reaching the boat, seen from above the tower"/></td>
<td><img src="docs/assets/film/morning.jpg" alt="Morning: the boat at the jetty below the lighthouse"/></td>
</tr>
</table>

</details>

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/lods.dark.svg"/>
<img src="docs/assets/charts/lods.light.svg" alt="Triangles per version. Lighthouse: 120,560 full, 66,952 LOD 1, 37,976 LOD 2. Fishing boat: 68,132 full, 27,646 LOD 1, 9,584 LOD 2." width="100%"/>
</picture>

## It says no until the work holds up

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/flow.dark.svg"/>
<img src="docs/assets/charts/flow.light.svg" alt="Your sentence passes six gates: brief, build, spec, mesh, craft, look. A failed gate names one next step and the script runs again. Then the files are finished." width="100%"/>
</picture>

```console
$ uv run -q meshwork forge examples/chronograph
brief > build 4.0s > spec > MESH FAIL
  - OPEN_EDGES buckle: 6 open boundary edges in float32 precision.
NEXT: fix the geometry in model.py.
```

Numbers are not enough, so the last gate makes the agent look at the renders twice and fix the part that looks cheapest.

<table>
<tr>
<td width="50%"><img src="docs/assets/watch_before.jpg" alt="First round: the watch dial is buried under bare steel"/></td>
<td width="50%"><img src="docs/assets/watch_after.jpg" alt="Final: a detailed blue chronograph on a leather strap"/></td>
</tr>
<tr>
<td><b>Before.</b> Every number passed, but the dial was buried. <sub>(Bug recreated for this picture.)</sub></td>
<td><b>After.</b> The forced look caught it, and this shipped.</td>
</tr>
</table>

## Gallery

<table>
<tr>
<td width="33%"><img src="docs/assets/cards/gramophone.jpg" alt="Antique gramophone with a petalled brass horn"/><br/><a href="examples/gramophone/model.py">Gramophone</a><br/><sub>Crank and tone arm can move</sub></td>
<td width="33%"><img src="docs/assets/cards/shrine.jpg" alt="Red torii gate and a small shrine under a cherry tree"/><br/><a href="examples/blossom_shrine/model.py">Blossom shrine</a><br/><sub>A floating island at sunset</sub></td>
<td width="33%"><img src="docs/assets/cards/arcade.jpg" alt="Arcade cabinet with a glowing marquee and invaders on the screen"/><br/><a href="examples/arcade_cabinet/model.py">Arcade cabinet</a><br/><sub>Drawn screen and side art</sub></td>
</tr>
<tr>
<td><img src="docs/assets/cards/stadium.jpg" alt="Football stadium at night"/><br/><a href="examples/football_stadium.py">Stadium</a><br/><sub>12,904 seats</sub></td>
<td><img src="docs/assets/cards/alpine.jpg" alt="Alpine valley with a forest and a watchtower"/><br/><a href="examples/alpine_map.py">Alpine valley</a><br/><sub>Eroded terrain and a forest</sub></td>
<td><img src="docs/assets/cards/chronograph.jpg" alt="Blue chronograph on a leather strap"/><br/><a href="examples/chronograph/model.py">Chronograph</a><br/><sub>Steel, leather, printed dial</sub></td>
</tr>
<tr>
<td><img src="docs/assets/cards/laptop.jpg" alt="Gaming laptop with a lit keyboard"/><br/><a href="examples/msi_thin_15.py">Gaming laptop</a><br/><sub>Backlit keys</sub></td>
<td><img src="docs/assets/cards/racket.jpg" alt="Carbon tennis racket"/><br/><a href="examples/tennis_racket.py">Tennis racket</a><br/><sub>Woven strings</sub></td>
<td><img src="docs/assets/cards/pickaxe.jpg" alt="Pickaxe with a forged steel head and a wooden handle"/><br/><a href="examples/pickaxe.py">Pickaxe</a><br/><sub>Forged head, wooden handle</sub></td>
</tr>
</table>

Every gallery image comes from the built-in path tracer. They are cropped, not retouched.

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/triangles.dark.svg"/>
<img src="docs/assets/charts/triangles.light.svg" alt="Triangles per example: pickaxe 13,100; arcade cabinet 19,272; gaming laptop 19,474; tennis racket 22,552; fishing boat 68,132; chronograph 74,398; gramophone 97,480; lighthouse 120,560; blossom shrine 128,424; living room 281,804. Alpine valley has 1.6 million and the stadium 7.1 million." width="100%"/>
</picture>

## For agents

1. **Install.** Nothing to clone. You need `git` and [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. **Read** [`skills/meshwork/SKILL.md`](skills/meshwork/SKILL.md), about 1,700 tokens. It is the only file you need. Do not read `src/`.
3. **Build.** Run this, do the one `NEXT:` step it prints, and run it again until it says `SHIPPED`.

   ```bash
   uvx -q --from git+https://github.com/HakanBabus/Meshwork meshwork forge output/my_model
   ```

4. **Show** the user `hero.png` and link `model.glb`. Keep the logs to yourself.

Look up an API with `meshwork docs <topic>`, run the same way. Images need OpenGL 4.3, or 3.3 for previews. Without a GPU, Mesa works, only slower.

<details>
<summary><b>Use it over MCP instead</b></summary>

<br/>

Seven tools. Start with `forge`.

```json
{
  "mcpServers": {
    "meshwork": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/HakanBabus/Meshwork", "--with", "mcp", "meshwork-mcp"]
    }
  }
}
```

All tools, running from a clone, and fixes for common problems: [docs/MCP_SETUP.md](docs/MCP_SETUP.md)

</details>

## In the box

- **Shapes:** bevelled solids, sweeps, lofts, lathes, booleans, SDF, cloth, and cushions
- **Worlds:** eroded terrain, rivers, trees, rocks, grass, and tens of thousands of instances
- **Surfaces:** wood, metal, leather, stone, woven fabric, and a canvas for labels and artwork
- **Movement:** joints, keyframes, paths, bones that bend a part, exploded views, and video
- **Files:** GLB, glTF, USDZ, OBJ, STL, PLY, 3MF, and STEP (flat facets)

The core install is 68 MB. The arcade cabinet goes from script to textured GLB in about 3 seconds. <sub>(Windows laptop, Python 3.12)</sub>

## Which tool for what

| | Blender | [Sculta](https://github.com/wrong-nebula/sculta) | **Meshwork** |
| :-- | :-- | :-- | :-- |
| **Pick it for** | sculpting, organic characters, any animation | CAD-style parts, tiny installs | **finished assets and scenes made by agents** |
| **Agent writes** | `bpy` | its own language | **plain Python** |
| **Stops unfinished work** | no | geometry checks and lint | **six gates, two visual reviews** |
| **Textures** | nodes, painting, baking | plain material values | **procedural, plus drawn artwork** |
| **Final image** | Cycles, EEVEE | CPU preview | **GPU path tracer** |
| **Game LODs and collision** | by hand | by hand | **automatic** |
| **License** | GPL | GPL-3.0 | **MIT** |

Meshwork has no face shapes, muscles, cloth physics, or smooth CAD surfaces. <sub>Sculta's details come from its README; we have not benchmarked the three. [Longer comparison](docs/VS_SCULTA.md)</sub>

---

<div align="center">

[Skill](skills/meshwork/SKILL.md) · [MCP](docs/MCP_SETUP.md) · [Architecture](ARCHITECTURE.md) · [MIT](LICENSE)

Built something good? Open a pull request with its forge folder.

</div>
