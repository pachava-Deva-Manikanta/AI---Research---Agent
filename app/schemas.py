"""Data shapes shared by all agents.

The classes are what the LLM must return. Groq strict mode needs every field
to be required, so none of them has a default value.
"""

from typing import Literal

from pydantic import BaseModel, Field


# Planner
class ResearchStep(BaseModel):
    question: str = Field(description="A focused sub-question to answer")
    search_query: str = Field(description="A short web search query for it")


class ResearchPlan(BaseModel):
    objective: str = Field(description="What the final report must answer")
    steps: list[ResearchStep]


# Retriever
class ExtractedFact(BaseModel):
    source_id: int = Field(description="ID of the source containing the fact")
    fact: str = Field(description="One factual statement in your own words")
    quote: str = Field(description="Exact text copied from the source")


class Extraction(BaseModel):
    facts: list[ExtractedFact]


# Verifier
class Verdict(BaseModel):
    evidence_id: int
    verdict: Literal["supported", "unsupported"]
    reason: str


class Verification(BaseModel):
    verdicts: list[Verdict]
    follow_up_queries: list[str] = Field(
        description="New searches needed to fill gaps. Empty if evidence is enough."
    )


# Writer
class Claim(BaseModel):
    text: str
    evidence_ids: list[int] = Field(description="Evidence that supports this claim")


class Section(BaseModel):
    heading: str
    claims: list[Claim]


class Report(BaseModel):
    title: str
    summary: str
    sections: list[Section]