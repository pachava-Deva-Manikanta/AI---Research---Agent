"""MCP server: the tools our agents are allowed to use.

The app connects to it in memory. Any other MCP client can run it over stdio:
    uv run python -m app.mcp_server
"""

import asyncio
import ipaddress
import re
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
import trafilatura
from mcp.server.fastmcp import FastMCP
from tavily import AsyncTavilyClient

from app.config import get_settings

mcp = FastMCP("research-tools", log_level="WARNING")

REPORTS_DIR = Path("reports")
MAX_PAGE_BYTES = 2_000_000
MAX_PAGE_CHARS = 6_000


@mcp.tool()
async def search_web(query: str, max_results: int = 3) -> dict[str, Any]:
    """Search the web and return the matching pages."""
    client = AsyncTavilyClient(api_key=get_settings().tavily_api_key)
    response = await client.search(query, max_results=max(1, min(max_results, 5)))
    results = [
        {
            "url": item["url"],
            "title": item.get("title", ""),
            "content": item.get("content", ""),
        }
        for item in response.get("results", [])
    ]
    return {"results": results}


async def check_public_url(url: str) -> None:
    """Block URLs that point inside our own machine or network (SSRF protection)."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Only http and https URLs are allowed.")

    loop = asyncio.get_running_loop()
    addresses = await loop.getaddrinfo(parts.hostname, None, type=socket.SOCK_STREAM)
    for address in addresses:
        ip = ipaddress.ip_address(address[4][0].split("%")[0])
        if not ip.is_global:
            raise ValueError("Private and local addresses are blocked.")


@mcp.tool()
async def fetch_page(url: str) -> dict[str, Any]:
    """Download a public web page and return its main text."""
    headers = {"User-Agent": "research-agent/0.1"}
    async with httpx.AsyncClient(timeout=15, headers=headers) as client:
        # Follow redirects ourselves so that every new address is checked.
        for _ in range(4):
            await check_public_url(url)
            async with client.stream("GET", url) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                response.raise_for_status()
                if "text" not in response.headers.get("content-type", ""):
                    raise ValueError("The URL is not a text page.")

                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_PAGE_BYTES:
                        break

            text = await asyncio.to_thread(trafilatura.extract, bytes(body))
            if not text:
                raise ValueError("No readable text found on the page.")
            return {"url": url, "text": text[:MAX_PAGE_CHARS]}

    raise ValueError("Too many redirects.")


@mcp.tool()
async def publish_report(title: str, markdown: str, approved: bool = False) -> dict[str, Any]:
    """Publish a final report. SENSITIVE: needs human approval."""
    if not approved:
        raise PermissionError("Publishing needs human approval.")

    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50] or "report"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / f"{stamp}-{slug}.md"
    path.write_text(markdown, encoding="utf-8")
    return {"path": path.as_posix()}


if __name__ == "__main__":
    mcp.run()  # stdio transport