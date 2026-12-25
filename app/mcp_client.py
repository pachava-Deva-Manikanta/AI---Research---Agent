"""MCP client: every tool call goes through here and gets logged.

The logs are used later to measure the tool execution success rate.
"""

import asyncio
import logging
import time

from mcp.shared.memory import create_connected_server_and_client_session

from app.mcp_server import mcp

logger = logging.getLogger(__name__)

TOOL_TIMEOUT_SECONDS = 45


async def call_tool(name: str, arguments: dict) -> tuple[dict | None, dict]:
    """Call one MCP tool.

    Returns (data, log). A failed tool gives data=None instead of crashing,
    so the agent can carry on with what it already has.
    """
    start = time.perf_counter()
    data: dict | None = None
    detail = "ok"

    try:
        async with asyncio.timeout(TOOL_TIMEOUT_SECONDS):
            async with create_connected_server_and_client_session(mcp) as session:
                result = await session.call_tool(name, arguments)

        if result.isError:
            detail = " ".join(getattr(part, "text", "") for part in result.content)
        else:
            data = result.structuredContent
            if data is None:
                detail = "Tool returned no data."
    except Exception as exc:  # one bad tool call must not stop the research
        detail = f"{type(exc).__name__}: {exc}"

    log = {
        "tool": name,
        "success": data is not None,
        "detail": detail[:300],
        "duration_ms": round((time.perf_counter() - start) * 1000),
    }
    if data is None:
        logger.warning("Tool %s failed: %s", name, log["detail"])
    return data, log