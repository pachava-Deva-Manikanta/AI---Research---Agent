import asyncio
import sys
from pathlib import Path

from app.agents.planner import planner_node
from app.agents.researcher import researcher_node
from app.agents.retriever import retriever_node
from app.agents.verifier import verifier_node
from app.agents.writer import writer_node

DEFAULT_QUESTION = "How does the Model Context Protocol help AI agents use tools?"


def show_tools(result: dict) -> None:
    logs = result["tool_calls"]
    print(f"  tool calls: {sum(log['success'] for log in logs)}/{len(logs)} succeeded")
    for log in logs:
        if log["tool"] == "search_web" and not log["success"]:
            print(f"  SEARCH FAILED: {log['detail']}")


async def main() -> None:
    state = {"question": " ".join(sys.argv[1:]) or DEFAULT_QUESTION}

    print("Planning...")
    state.update(await planner_node(state))

    while state["pending_queries"]:
        print(f"Research round {state['research_round'] + 1}...")
        searched = await researcher_node(state)
        state.update(searched)
        show_tools(searched)

        state.update(await retriever_node(state))
        print(f"  sources: {len(state['sources'])}, evidence: {len(state['evidence'])}")

        print("Verifying... (may wait for the rate limit)")
        state.update(await verifier_node(state))
        print(f"  verified: {len(state['verified'])}, rejected: {len(state['rejected'])}")

    print("Writing the report...")
    state.update(await writer_node(state))

    for item in state["rejected"]:
        print(f"\nREJECTED: {item['fact'][:100]}")
        print(f"  quote:  {item['quote'][:100]}")
        print(f"  reason: {item['reason']}")
    print()
    print(state["report_markdown"])
    Path("report_preview.md").write_text(state["report_markdown"], encoding="utf-8")
    print("Saved to report_preview.md")


if __name__ == "__main__":
    asyncio.run(main())