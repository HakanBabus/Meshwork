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
      "args": ["--from", "meshwork[mcp] @ git+https://github.com/HakanBabus/Meshwork", "meshwork-mcp"]
    }
  }
}
```

The first start downloads the packages, so start the server once in a terminal if your client times out.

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
| `forge` | Start here for a finished model. Checks one build folder and returns the single next step, until it ships. |
| `scene_run` | Run a `replace` or incremental `patch` script with scene rollback on errors and a compact audit. Prints come back in the result. Pass `strict: true` to also reject audit warnings before committing the scene. |
| `scene_inspect` | Dense spatial telemetry (`summary`, `audit`, `contacts`, `part`, `instances`, `region`, `raycast`, `sockets`, `measure`) |
| `scene_render` | Sub-second GPU PBR / `part_id` / `wireframe` / `xray` / `closeup` / `isolate` / `catalog` / `slice` / `minimap` / `hero` / `camera` / `tour` / `photo` (path traced) PNG sheets |
| `scene_edit` | Surgical 15-token tweaks (`move`, `rotate`, `attach`, `seat_on`, `material`, `delete`, `ground_all`, `undo`, `redo`) |
| `scene_export` | Export `.glb` / `.gltf` / `.obj` / `.stl` / `.ply` / `.3mf` / `.usdz` / `.step` with an optional HTML viewer for `.glb`. Pass `strict: true` to block output on audit warnings or errors. |
| `scene_docs` | Progressive on-demand API cheat sheets by topic (`overview`, `craft`, `primitives`, `curves`, `modifiers`, `materials`, `kits`, `sockets`, `terrain`, `control`, `examples`) |

## Recommended Agent Skill
Point your AI agent to [`skills/meshwork/SKILL.md`](../skills/meshwork/SKILL.md) so it follows the forge workflow.

Session history restores the scene and its Python bindings, including top-level part aliases. Python scripts run in the server process. Use trusted scripts, and treat file writes and other effects outside the scene as immediate.
