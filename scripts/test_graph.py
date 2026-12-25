import asyncio
import sys
import uuid

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.graph import build_graph

DEFAULT_QUESTION = "How does the Model Context Protocol help AI agents use tools?"


async def run(graph, graph_input, config) -> None:
    """Run until the graph ends or pauses, printing each finished agent."""
    async for update in graph.astream(graph_input, config, stream_mode="updates"):
        for node in update:
            if node != "__interrupt__":
                print(f"  done: {node}")


async def main() -> None:
    question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    await run(graph, {"question": question}, config)

    state = await graph.aget_state(config)
    print("\n" + state.values["report_markdown"])

    if state.next == ("approval",):
        answer = input("Publish this report? (y/n): ").strip().lower()
        await run(graph, Command(resume=answer == "y"), config)
        state = await graph.aget_state(config)
        path = state.values.get("published_path")
        print(f"Published to {path}" if path else "Not published.")


if __name__ == "__main__":
    asyncio.run(main())