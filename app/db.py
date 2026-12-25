"""PostgreSQL storage.

It holds two things:
1. LangGraph checkpoints, so a paused run survives a restart.
2. Our research_runs table, one row per question, used by the API and evals.
"""

import asyncio
import sys
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS research_runs (
    id              TEXT PRIMARY KEY,
    question        TEXT NOT NULL,
    status          TEXT NOT NULL,
    report_markdown TEXT NOT NULL DEFAULT '',
    result          JSONB NOT NULL DEFAULT '{}',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""

SAVE_RUN = """
INSERT INTO research_runs (id, question, status, report_markdown, result)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (id) DO UPDATE SET
    status = EXCLUDED.status,
    report_markdown = EXCLUDED.report_markdown,
    result = EXCLUDED.result,
    updated_at = now()
"""


def run_async(coroutine):
    """Like asyncio.run, but with the event loop psycopg needs on Windows."""
    factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    with asyncio.Runner(loop_factory=factory) as runner:
        return runner.run(coroutine)


@asynccontextmanager
async def open_db():
    """Open the connection pool and create the tables if they are missing."""
    url = get_settings().database_url
    if not url:
        raise RuntimeError("DATABASE_URL is empty. Add it to your .env file.")

    async with AsyncConnectionPool(
        url,
        min_size=1,
        max_size=5,
        open=False,
        kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": None},
        check=AsyncConnectionPool.check_connection,  # free databases drop idle links
    ) as pool:
        await pool.wait(timeout=30)  # fail early if the URL is wrong
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()
        async with pool.connection() as conn:
            await conn.execute(CREATE_TABLE)
        yield pool, checkpointer


def status_of(snapshot) -> str:
    """Work out the run status from the saved graph state."""
    values = snapshot.values
    if "approval" in snapshot.next:
        return "waiting_approval"
    if snapshot.next:
        return "unfinished"
    if values.get("published_path"):
        return "published"
    if values.get("approved") is False:
        return "rejected"
    if values.get("approved"):
        return "publish_failed"
    return "completed"  # finished with nothing to publish


async def save_run(pool, run_id: str, snapshot) -> str:
    """Copy the important parts of the graph state into our table."""
    values = snapshot.values
    status = status_of(snapshot)
    result = {
        "report": values.get("report", {}),
        "sources": [
            {"id": s["id"], "url": s["url"], "title": s["title"]}
            for s in values.get("sources", [])
        ],
        "verified": values.get("verified", []),
        "rejected": values.get("rejected", []),
        "tool_calls": values.get("tool_calls", []),
    }
    async with pool.connection() as conn:
        await conn.execute(
            SAVE_RUN,
            (run_id, values.get("question", ""), status,
             values.get("report_markdown", ""), Jsonb(result)),
        )
    return status


async def get_run(pool, run_id: str) -> dict | None:
    async with pool.connection() as conn:
        cursor = await conn.execute("SELECT * FROM research_runs WHERE id = %s", (run_id,))
        return await cursor.fetchone()


async def list_runs(pool, limit: int = 20) -> list[dict]:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT id, question, status, created_at FROM research_runs "
            "ORDER BY created_at DESC LIMIT %s",
            (limit,),
        )
        return await cursor.fetchall()