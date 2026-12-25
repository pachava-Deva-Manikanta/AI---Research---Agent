"""Checks the database connection. Uses no Groq or Tavily requests."""

from app.db import list_runs, open_db, run_async


async def main() -> None:
    async with open_db() as (pool, _):
        async with pool.connection() as conn:
            cursor = await conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' ORDER BY table_name"
            )
            tables = [row["table_name"] for row in await cursor.fetchall()]
        print("Connected to PostgreSQL.")
        print("Tables:", ", ".join(tables))

        print("\nSaved runs:")
        for run in await list_runs(pool):
            print(f"  {run['id']}  {run['status']:17} {run['question'][:50]}")


if __name__ == "__main__":
    run_async(main())