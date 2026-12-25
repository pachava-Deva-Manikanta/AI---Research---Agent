"""Research agent: searches the web and reads the pages, using MCP tools."""

import asyncio

from app.config import get_settings
from app.mcp_client import call_tool
from app.state import ResearchState


async def researcher_node(state: ResearchState) -> dict:
    settings = get_settings()
    queries = state.get("pending_queries", [])
    sources = list(state.get("sources", []))
    round_number = state.get("research_round", 0) + 1
    logs: list[dict] = []

    # 1. Run all the searches at the same time.
    searches = await asyncio.gather(
        *(
            call_tool(
                "search_web",
                {"query": q["search_query"], "max_results": settings.results_per_query},
            )
            for q in queries
        )
    )

    # 2. Keep only pages we have not seen before.
    seen = {source["url"] for source in sources}
    new_sources: list[dict] = []
    for query, (data, log) in zip(queries, searches):
        logs.append(log)
        for item in (data or {}).get("results", []):
            if item["url"] in seen:
                continue
            seen.add(item["url"])
            new_sources.append(
                {
                    "id": len(sources) + len(new_sources) + 1,
                    "url": item["url"],
                    "title": item["title"],
                    "content": item["content"],  # search snippet
                    "sub_question": query["question"],
                    "round": round_number,
                }
            )

    # 3. Read the full pages. If a page fails, we still have its snippet.
    pages = await asyncio.gather(
        *(call_tool("fetch_page", {"url": source["url"]}) for source in new_sources)
    )
    for source, (page, log) in zip(new_sources, pages):
        logs.append(log)
        if page:
            source["content"] = f"{source['content']}\n{page['text']}"

    return {
        "sources": sources + new_sources,
        "research_round": round_number,
        "tool_calls": logs,
    }