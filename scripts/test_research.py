import asyncio
import sys

from app.agents.planner import planner_node
from app.agents.researcher import researcher_node
from app.agents.retriever import retriever_node

DEFAULT_QUESTION = "How does the Model Context Protocol help AI agents use tools?"


async def main() -> None:
    state = {"question": " ".join(sys.argv[1:]) or DEFAULT_QUESTION}

    print("Planning...")
    state.update(await planner_node(state))
    print("Researching...")
    state.update(await researcher_node(state))
    print("Extracting evidence... (may wait for the rate limit)")
    state.update(await retriever_node(state))

    logs = state["tool_calls"]
    passed = sum(log["success"] for log in logs)
    print(f"\nSources: {len(state['sources'])}")
    print(f"Tool calls: {passed}/{len(logs)} succeeded")
    print(f"Evidence: {len(state['evidence'])} kept, {len(state['rejected'])} rejected\n")

    urls = {source["id"]: source["url"] for source in state["sources"]}
    for item in state["evidence"]:
        print(f"[{item['id']}] {item['fact']}")
        print(f"     quote:  {item['quote'][:100]}")
        print(f"     source: {urls[item['source_id']]}\n")


if __name__ == "__main__":
    asyncio.run(main())