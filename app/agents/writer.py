"""Final agent: writes the report and adds the citations.

The LLM only says which evidence supports each claim. Python creates the
citation numbers and links, so the model cannot invent a source.
"""

import re

from app.llm import ask
from app.schemas import Report
from app.state import ResearchState

SYSTEM_PROMPT = """You write a research report from verified evidence.

Rules:
- Each claim may say only what its quotes say. Stay close to their wording.
- Never add details, reasons, examples or comparisons that are not in a quote.
- A short, plain claim is better than a rich one.
- Cite only the evidence whose quote you used.
- Use every piece of evidence that helps answer the question.
- Write 2 to 4 sections with short headings.
- The summary is 1 to 2 sentences that repeat your claims and add nothing new.
- Do not put citation numbers or links in the text."""


def clean(text: str) -> str:
    """Remove citation numbers typed by the model, and extra spaces."""
    text = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", text)
    return " ".join(text.split())


def build_markdown(report: dict, evidence: list[dict], sources: list[dict]) -> str:
    evidence_by_id = {e["id"]: e for e in evidence}
    sources_by_id = {s["id"]: s for s in sources}
    numbers: dict[int, int] = {}  # source id -> citation number

    lines = [f"# {report['title']}", "", report["summary"], ""]
    for section in report["sections"]:
        lines += [f"## {section['heading']}", ""]
        for claim in section["claims"]:
            cited = []
            for evidence_id in claim["evidence_ids"]:
                source_id = evidence_by_id[evidence_id]["source_id"]
                number = numbers.setdefault(source_id, len(numbers) + 1)
                if number not in cited:
                    cited.append(number)
            marks = "".join(f"[{n}]" for n in sorted(cited))
            lines.append(f"- {claim['text']} {marks}")
        lines.append("")

    if numbers:
        lines += ["## Sources", ""]
        for source_id, number in numbers.items():
            source = sources_by_id[source_id]
            title = re.sub(r"[\[\]\n]", " ", source["title"]).strip() or source["url"]
            lines.append(f"{number}. [{title}]({source['url']})")

    return "\n".join(lines).strip() + "\n"


async def writer_node(state: ResearchState) -> dict:
    verified = state.get("verified", [])
    if not verified:
        report = {
            "title": "Not enough evidence",
            "summary": "No verified evidence was found, so no report was written.",
            "sections": [],
        }
        return {"report": report, "report_markdown": build_markdown(report, [], [])}

    listing = "\n\n".join(
        f"evidence_id: {e['id']}\nsub_question: {e['sub_question']}\n"
        f"fact: {e['fact']}\nquote: {e['quote']}"
        for e in verified
    )
    result = await ask(
        Report,
        SYSTEM_PROMPT,
        f"Research question: {state['question']}\n\nVerified evidence:\n{listing}",
        smart=True,
    )

    # Drop any claim that does not point to real, verified evidence.
    valid_ids = {e["id"] for e in verified}
    sections = []
    for section in result.sections:
        claims = []
        for claim in section.claims:
            ids = [i for i in claim.evidence_ids if i in valid_ids]
            if ids:
                claims.append({"text": clean(claim.text), "evidence_ids": ids})
        if claims:
            sections.append({"heading": clean(section.heading), "claims": claims})

    report = {
        "title": clean(result.title),
        "summary": clean(result.summary),
        "sections": sections,
    }
    markdown = build_markdown(report, verified, state["sources"])

    # Python, not the model, states what could not be answered.
    answered = {e["sub_question"] for e in verified}
    gaps = [
        step["question"]
        for step in state["plan"]["steps"]
        if step["question"] not in answered
    ]
    if gaps:
        markdown += "\n## Not covered\n\n" + "".join(f"- {q}\n" for q in gaps)

    return {"report": report, "report_markdown": markdown}