import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.mcp_client import call_tool


async def list_tools_over_stdio() -> None:
    """Start the server as a separate process, like an external MCP client would."""
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "app.mcp_server"], env=dict(os.environ)
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("Tools:", [tool.name for tool in tools.tools])


def show(label: str, log: dict) -> None:
    status = "OK    " if log["success"] else "FAILED"
    print(f"{status} {label} ({log['duration_ms']} ms) {log['detail'][:90]}")


async def main() -> None:
    await list_tools_over_stdio()

    data, log = await call_tool("search_web", {"query": "Model Context Protocol"})
    show("search_web", log)
    if data and data["results"]:
        url = data["results"][0]["url"]
        print("      first result:", url)

        page, log = await call_tool("fetch_page", {"url": url})
        show("fetch_page", log)
        if page:
            print("      text:", page["text"][:100].replace("\n", " "), "...")

    print("\nThe next two calls MUST fail. That proves the safety checks work.")
    _, log = await call_tool("fetch_page", {"url": "http://127.0.0.1:8000"})
    show("fetch a local address", log)

    _, log = await call_tool("publish_report", {"title": "Test", "markdown": "# Test"})
    show("publish without approval", log)


if __name__ == "__main__":
    asyncio.run(main())