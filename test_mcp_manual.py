"""Manual smoke test: connect to mcp_server.py as a real MCP client over stdio."""

import asyncio
import sys
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "Which of my leads scored highest?"

    params = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).parent / "mcp_server.py")],
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Available tools:", [t.name for t in tools.tools])

            result = await session.call_tool("ask_job_leads", {"query": query})
            for block in result.content:
                if hasattr(block, "text"):
                    print("\n" + block.text)


if __name__ == "__main__":
    asyncio.run(main())
