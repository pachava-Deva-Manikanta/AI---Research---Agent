"""Proves that a paused run survives a restart.

    uv run python -m scripts.test_db                 start a run, stop at approval
    uv run python -m scripts.test_db approve <id>    continue it later
    uv run python -m scripts.test_db reject <id>
"""

import sys
import uuid

from langgraph.types import Command

from app.db import open_db, run_async, save_run
from app.graph import build_graph

QUESTION = "How does the Model Context Protocol help AI agents use tools?"


async def main() -> None:
    args = sys.argv[1:]

    async with open_db() as (pool, checkpointer):
        graph = build_graph(checkpointer)

        if len(args) == 2 and args[0] in ("approve", "reject"):
            run_id = args[1]
            config = {"configurable": {"thread_id": run_id}}
            snapshot = await graph.aget_state(config)
            if "approval" not in snapshot.next:
                print("This run is not waiting for approval.")
                return
            graph_input = Command(resume=args[0] == "approve")
        else:
            run_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": run_id}}
            graph_input = {"question": " ".join(args) or QUESTION}

        async for update in graph.astream(graph_input, config, stream_mode="updates"):
            for node in update:
                if node != "__interrupt__":
                    print(f"  done: {node}")

        status = await save_run(pool, run_id, await graph.aget_state(config))
        print(f"\nRun ID: {run_id}\nStatus: {status}")
        if status == "waiting_approval":
            print(f"\nNow approve it with:\n  uv run python -m scripts.test_db approve {run_id}")


if __name__ == "__main__":
    run_async(main())