"""Run the agent on the test questions and measure it.

    uv run python -m evals.run_evals            first 3 questions
    uv run python -m evals.run_evals --limit 8  all questions
    uv run python -m evals.run_evals --fresh    delete old results first

Finished questions are saved and skipped next time. Reports are never published.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from app.graph import build_graph
from evals.metrics import JUDGE_MODEL, judge, summarise

FOLDER = Path(__file__).parent
RESULTS = FOLDER / "results.json"
SUMMARY = FOLDER / "summary.md"


async def evaluate(graph, item: dict) -> dict:
    config = {"configurable": {"thread_id": item["id"]}}
    result = {"id": item["id"], "completed": False, "error": ""}
    start = time.perf_counter()

    try:
        await graph.ainvoke({"question": item["question"]}, config)  # stops at approval
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"[:300]

    state = (await graph.aget_state(config)).values
    result["seconds"] = round(time.perf_counter() - start)
    logs = state.get("tool_calls", [])
    result["tools_ok"] = sum(log["success"] for log in logs)
    result["tools_total"] = len(logs)

    # Completed means: no crash, and a report with at least one cited claim.
    result["completed"] = not result["error"] and bool(state.get("report", {}).get("sections"))
    if result["completed"]:
        result["report"] = state["report_markdown"]
        try:
            result.update(await judge(item["key_points"], state))
        except Exception as exc:
            result["judge_error"] = f"{type(exc).__name__}: {exc}"[:300]
    return result


def write_summary(results: list[dict]) -> str:
    graded = sum("claims_total" in r for r in results)
    lines = [
        "# Evaluation results",
        "",
        f"Questions run: {len(results)}, graded: {graded}, judge: {JUDGE_MODEL}",
        "",
        "| Metric | Result |",
        "|---|---|",
    ]
    for name, value in summarise(results).items():
        lines.append(f"| {name} | {'n/a' if value is None else f'{value:.0%}'} |")
    text = "\n".join(lines) + "\n"
    SUMMARY.write_text(text, encoding="utf-8")
    return text


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    dataset = json.loads((FOLDER / "dataset.json").read_text(encoding="utf-8"))
    done = {}
    if RESULTS.exists() and not args.fresh:
        done = {r["id"]: r for r in json.loads(RESULTS.read_text(encoding="utf-8"))}

    graph = build_graph(InMemorySaver())
    for item in dataset[: args.limit]:
        old = done.get(item["id"])
        # Run again if it crashed or was never graded.
        if old and not old["error"] and "judge_error" not in old:
            print(f"{item['id']}: already done, skipped")
            continue

        print(f"{item['id']}: running...")
        result = await evaluate(graph, item)
        done[item["id"]] = result
        RESULTS.write_text(json.dumps(list(done.values()), indent=2), encoding="utf-8")
        problem = result["error"] or result.get("judge_error", "")
        print(f"  completed={result['completed']} time={result['seconds']}s {problem}")

    print("\n" + write_summary(list(done.values())))


if __name__ == "__main__":
    asyncio.run(main())