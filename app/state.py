"""The shared memory that LangGraph passes from one agent to the next.

Each agent reads what it needs and returns only the keys it changed.
Values are plain dicts and lists so they can be saved to PostgreSQL.
"""

import operator
from typing import Annotated, TypedDict


class ResearchState(TypedDict, total=False):
    # Input
    question: str

    # Planner
    plan: dict
    pending_queries: list[dict]  # [{"question": ..., "search_query": ...}]

    # Researcher and retriever
    sources: list[dict]  # [{"id", "url", "title", "content", "sub_question"}]
    evidence: list[dict]  # [{"id", "source_id", "sub_question", "fact", "quote"}]
    research_round: int

    # Verifier and writer
    verified: list[dict]
    rejected: list[dict]
    report: dict
    report_markdown: str

    # Human approval
    approved: bool
    published_path: str

    # Logs: operator.add appends new items instead of replacing the list
    tool_calls: Annotated[list[dict], operator.add]