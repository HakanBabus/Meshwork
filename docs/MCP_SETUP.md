# Connecting Meshwork MCP Server (`meshwork-mcp`)

Meshwork ships a **6-tool token-minimal MCP server** (`scene_run`, `scene_inspect`, `scene_render`, `scene_edit`, `scene_export`, `scene_docs`) with persistent in-memory sessions, transactional error rollback, and instant undo/redo.

## MCP Client Configuration (Claude Code / Cursor / Antigravity / Windsurf)

Add this entry to your MCP config (`mcp_config.json` / `.mcp.json`), replacing `/path/to/meshwork` with your local clone path:

```json
{
  "mcpServers": {
    "meshwork": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/path/to/meshwork",
        "meshwork-mcp"
      ]
    }
  }
}
```

## Tool Footprint (~550 tokens total for all 6 schemas)

| Tool | Role |
| :--- | :--- |
| `scene_run` | Run `replace` or incremental `patch` modeling script with automatic error rollback + compact audit |
| `scene_inspect` | Dense spatial telemetry (`summary`, `audit`, `contacts`, `part`, `instances`, `region`, `raycast`, `sockets`, `measure`) |
| `scene_render` | Sub-second GPU PBR / `part_id` / `wireframe` / `xray` / `closeup` / `isolate` / `catalog` / `slice` / `minimap` / `hero` / `camera` / `tour` PNG sheets |
| `scene_edit` | Surgical 15-token tweaks (`move`, `rotate`, `attach`, `seat_on`, `material`, `delete`, `ground_all`, `undo`, `redo`) |
| `scene_export` | Export `.glb` / `.gltf` / `.obj` / `.stl` / `.ply` + optional single-file interactive Three.js `.html` viewer |
| `scene_docs` | Progressive on-demand API cheat sheets by topic (`overview`, `craft`, `primitives`, `curves`, `modifiers`, `materials`, `kits`, `sockets`, `terrain`, `control`, `examples`) |

## Recommended Agent Skill
Point your AI agent to [`skills/meshwork/SKILL.md`](../skills/meshwork/SKILL.md) so it automatically follows the 4-layer mastercraft standard and multi-scale visual verification workflow.
