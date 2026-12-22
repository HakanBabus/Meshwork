"""Talk to the MCP server the way a client does: over stdio, with several calls at once."""

from __future__ import annotations

import asyncio
import sys

import pytest

pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def test_server_survives_parallel_calls_prints_and_exits():
    async def talk() -> None:
        async with stdio_client(StdioServerParameters(command=sys.executable, args=["-m", "meshwork.mcp_server"])) as (read, write), ClientSession(read, write) as client:
            await client.initialize()

            async def call(tool: str, **args) -> str:
                result = await asyncio.wait_for(client.call_tool(tool, args), 60)
                return result.content[0].text

            code = "print('hello')\nscene.add('cube', box(1, 1, 1, bevel=0.05))"
            made = await asyncio.gather(*(call("scene_run", code=code, session=k) for k in "abcd"))
            assert all(m.startswith("OK") and "PRINTED: hello" in m for m in made)
            shots = await asyncio.gather(*(call("scene_render", session=k) for k in "abcd"))
            assert all(s.startswith("RENDERED") for s in shots), shots
            assert (await call("scene_render", session="a")).startswith("RENDERED")

            assert "Unknown part 'nope'" in await call("scene_inspect", action="part", target="nope", session="a")
            wrong = await call("scene_run", code="x = 1\nboxx(1, 1, 1)", session="a")
            assert ":2: boxx(1, 1, 1)" in wrong and "did you mean: box" in wrong
            assert "SystemExit" in await call("scene_run", code="import sys\nsys.exit(1)", session="a")
            assert "cube" in await call("scene_inspect", session="a")

    asyncio.run(asyncio.wait_for(talk(), 150))
