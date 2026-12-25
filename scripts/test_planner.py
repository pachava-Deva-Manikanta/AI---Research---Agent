import asyncio
import sys

from app.agents.planner import planner_node

DEFAULT_QUESTION = "How does the Model Context Protocol help AI agents use tools?"


async def main() -> None:
    question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION
    result = await planner_node({"question": question})

    print(f"\nQuestion:  {result['question']}")
    print(f"Objective: {result['plan']['objective']}\n")
    for number, step in enumerate(result["pending_queries"], start=1):
        print(f"{number}. {step['question']}")
        print(f"   search: {step['search_query']}")


if __name__ == "__main__":
    asyncio.run(main())