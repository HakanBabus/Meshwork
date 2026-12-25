# Connecting Meshwork MCP Server (`meshwork-mcp`)

Meshwork ships a **7-tool MCP server** (`forge`, `scene_run`, `scene_inspect`, `scene_render`, `scene_edit`, `scene_export`, `scene_docs`) with persistent in-memory sessions, transactional error rollback, and instant undo/redo.

## MCP Client Configuration (Claude Code / Cursor / Antigravity / Windsurf)

Add one of these to your MCP config (`mcp_config.json` / `.mcp.json`). Both need [uv](https://docs.astral.sh/uv/getting-started/installation/).

Without a clone:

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

In Claude Code, one command does the same:

```bash
claude mcp add meshwork -- uvx --from git+https://github.com/HakanBabus/Meshwork --with mcp meshwork-mcp
```

### If it does not start

- **The first start is slow or times out.** It downloads its packages first. Run `uvx --from git+https://github.com/HakanBabus/Meshwork --with mcp meshwork doctor` once in a terminal, then restart the client.
- **`spawn uvx ENOENT`.** The app cannot see `uvx`. Put its full path in `command`. Find it with `where uvx` on Windows, or `which uvx` on macOS and Linux.
- **Images fail.** `meshwork doctor` prints which OpenGL version it found and what to install.
- **Do not `pip install meshwork`.** That name on PyPI belongs to an unrelated project.

From a clone, with your own path in place of `/path/to/meshwork`:

```json
{
  "mcpServers": {
    "meshwork": {
      "command": "uv",
      "args": [
        "run",
        "--extra",
        "mcp",
        "--directory",
        "/path/to/meshwork",
        "meshwork-mcp"
      ]
    }
  }
}
```

## Tool Footprint (about 1,000 tokens for all 7 schemas)

| Tool | Role |
| :--- | :--- |
| `forge` | Start here for a finished model. Checks one build folder and returns the single next step, until it ships. `fast=true` reviews with quick previews on slow computers. |
| `scene_run` | Run a `replace` or incremental `patch` script with scene rollback on errors and a compact audit. Prints come back in the result. Pass `strict: true` to also reject audit warnings before committing the scene. |
| `scene_inspect` | Dense spatial telemetry (`summary`, `audit`, `contacts`, `part`, `instances`, `region`, `raycast`, `sockets`, `measure`) |
| `scene_render` | Sub-second GPU PBR / `part_id` / `wireframe` / `xray` / `closeup` / `isolate` / `catalog` / `slice` / `minimap` / `hero` / `camera` / `tour` / `photo` (path traced) PNG sheets |
| `scene_edit` | Surgical 15-token tweaks (`move`, `rotate`, `attach`, `seat_on`, `material`, `delete`, `ground_all`, `undo`, `redo`) |
| `scene_export` | Export `.glb` / `.gltf` / `.obj` / `.stl` / `.ply` / `.3mf` / `.usdz` / `.step` with an optional HTML viewer for `.glb`. Pass `strict: true` to block output on audit warnings or errors. |
| `scene_docs` | Progressive on-demand API cheat sheets by topic (`overview`, `craft`, `primitives`, `curves`, `modifiers`, `materials`, `kits`, `sockets`, `terrain`, `control`, `examples`) |

## Recommended Agent Skill
Point your AI agent to [`skills/meshwork/SKILL.md`](../skills/meshwork/SKILL.md) so it follows the forge workflow.

Session history restores the scene and its Python bindings, including top-level part aliases. Python scripts run in the server process. Use trusted scripts, and treat file writes and other effects outside the scene as immediate.
