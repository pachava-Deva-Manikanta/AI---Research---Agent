"""FastAPI app: start research, follow its progress, approve or reject.

A research run takes minutes, so it runs in the background and the web page
asks for the status every few seconds.
"""

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langgraph.types import Command
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from app.config import get_settings
from app.db import SAVE_RUN, get_run, open_db, save_run
from app.graph import build_graph

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")

INDEX_PAGE = Path(__file__).parent / "static" / "index.html"


class ResearchRequest(BaseModel):
    question: str = Field(min_length=10, max_length=300)


class ApprovalRequest(BaseModel):
    approved: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with open_db() as (pool, checkpointer):
        # Runs that were interrupted by a restart will never finish.
        async with pool.connection() as conn:
            await conn.execute(
                "UPDATE research_runs SET status = 'failed' "
                "WHERE status IN ('running', 'publishing')"
            )
        app.state.pool = pool
        app.state.graph = build_graph(checkpointer)
        app.state.progress = {}  # run id -> finished agents
        app.state.tasks = set()
        yield
        for task in app.state.tasks:
            task.cancel()
        await asyncio.gather(*app.state.tasks, return_exceptions=True)


app = FastAPI(title="Autonomous AI Research Agent", lifespan=lifespan)


async def run_graph(run_id: str, question: str, graph_input) -> None:
    """Run the graph until it ends or pauses, then save the result."""
    config = {"configurable": {"thread_id": run_id}}
    progress = app.state.progress.setdefault(run_id, [])
    try:
        async for update in app.state.graph.astream(
            graph_input, config, stream_mode="updates"
        ):
            progress.extend(node for node in update if node != "__interrupt__")
        snapshot = await app.state.graph.aget_state(config)
        await save_run(app.state.pool, run_id, snapshot)
    except Exception:
        logger.exception("Run %s failed", run_id)
        async with app.state.pool.connection() as conn:
            await conn.execute(SAVE_RUN, (run_id, question, "failed", "", Jsonb({})))


def start_background(run_id: str, question: str, graph_input) -> None:
    task = asyncio.create_task(run_graph(run_id, question, graph_input))
    app.state.tasks.add(task)  # keep a reference so the task is not lost
    task.add_done_callback(app.state.tasks.discard)


@app.get("/")
async def home():
    return FileResponse(INDEX_PAGE)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/api/research", status_code=202)
async def start_research(request: ResearchRequest):
    question = request.question.strip()
    if len(question) < 10:
        raise HTTPException(422, "The question is too short.")
    run_id = str(uuid.uuid4())

    async with app.state.pool.connection() as conn:
        async with conn.transaction():
            # The lock makes the two checks and the insert one atomic action.
            await conn.execute("SELECT pg_advisory_xact_lock(1)")
            cursor = await conn.execute(
                "SELECT count(*) AS today, "
                "count(*) FILTER (WHERE status = 'running') AS running "
                "FROM research_runs WHERE created_at > now() - interval '24 hours'"
            )
            counts = await cursor.fetchone()
            if counts["running"]:
                raise HTTPException(429, "Another research run is in progress. Try again soon.")
            if counts["today"] >= get_settings().daily_run_limit:
                raise HTTPException(429, "The daily demo limit is used up. Try tomorrow.")
            await conn.execute(SAVE_RUN, (run_id, question, "running", "", Jsonb({})))

    start_background(run_id, question, {"question": question})
    return {"id": run_id, "status": "running"}


@app.get("/api/runs/{run_id}")
async def read_run(run_id: str):
    run = await get_run(app.state.pool, run_id)
    if not run:
        raise HTTPException(404, "Run not found.")

    result = run["result"]
    tool_calls = result.get("tool_calls", [])
    return {
        "id": run["id"],
        "question": run["question"],
        "status": run["status"],
        "report_markdown": run["report_markdown"],
        "progress": app.state.progress.get(run_id, []),
        "stats": {
            "verified": len(result.get("verified", [])),
            "rejected": len(result.get("rejected", [])),
            "tools_ok": sum(call["success"] for call in tool_calls),
            "tools_total": len(tool_calls),
        },
    }


@app.post("/api/runs/{run_id}/approval", status_code=202)
async def decide(run_id: str, request: ApprovalRequest):
    # Changing the status in one statement stops a double click running twice.
    async with app.state.pool.connection() as conn:
        cursor = await conn.execute(
            "UPDATE research_runs SET status = 'publishing' "
            "WHERE id = %s AND status = 'waiting_approval' RETURNING question",
            (run_id,),
        )
        row = await cursor.fetchone()
    if not row:
        raise HTTPException(409, "This run is not waiting for approval.")

    # save_run rewrites the row when the graph finishes.
    start_background(run_id, row["question"], Command(resume=request.approved))
    return {"id": run_id, "status": "publishing"}
