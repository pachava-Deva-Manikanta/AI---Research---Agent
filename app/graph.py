"""LangGraph workflow: connects the agents and pauses for human approval.

planner -> researcher -> retriever -> verifier -> writer -> approval -> publish
              ^                          |
              └──── gaps in evidence ────┘
"""

from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.planner import planner_node
from app.agents.researcher import researcher_node
from app.agents.retriever import retriever_node
from app.agents.verifier import verifier_node
from app.agents.writer import writer_node
from app.mcp_client import call_tool
from app.state import ResearchState


def approval_node(state: ResearchState) -> dict:
    """Stop the graph until a human decides.

    When the graph resumes, this function runs again from the top, so nothing
    with side effects may come before interrupt().
    """
    decision = interrupt(
        {
            "action": "publish_report",
            "title": state["report"]["title"],
            "report": state["report_markdown"],
        }
    )
    return {"approved": decision is True}  # only a real True approves


async def publish_node(state: ResearchState) -> dict:
    data, log = await call_tool(
        "publish_report",
        {
            "title": state["report"]["title"],
            "markdown": state["report_markdown"],
            "approved": state["approved"],
        },
    )
    return {"published_path": data["path"] if data else "", "tool_calls": [log]}


def after_verifier(state: ResearchState) -> Literal["researcher", "writer"]:
    return "researcher" if state["pending_queries"] else "writer"


def after_writer(state: ResearchState) -> Literal["approval", "__end__"]:
    # An empty report has nothing to publish.
    return "approval" if state["report"]["sections"] else END


def after_approval(state: ResearchState) -> Literal["publish", "__end__"]:
    return "publish" if state["approved"] else END


def build_graph(checkpointer):
    """The checkpointer saves the state, so a paused run can continue later."""
    builder = StateGraph(ResearchState)

    builder.add_node("planner", planner_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("retriever", retriever_node)
    builder.add_node("verifier", verifier_node)
    builder.add_node("writer", writer_node)
    builder.add_node("approval", approval_node)
    builder.add_node("publish", publish_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "researcher")
    builder.add_edge("researcher", "retriever")
    builder.add_edge("retriever", "verifier")
    builder.add_conditional_edges("verifier", after_verifier)
    builder.add_conditional_edges("writer", after_writer)
    builder.add_conditional_edges("approval", after_approval)
    builder.add_edge("publish", END)

    return builder.compile(checkpointer=checkpointer)