# Autonomous AI Research Agent

A multi-agent system that takes a research question, plans the work, searches the web, checks the evidence and produces a cited report. A human must approve the report before it is published.

**Live demo:** `https://ai-research-agent-ib9c.onrender.com/ (free hosting, so the first load can take about a minute)

## &#32;Problem statement

Researching a topic by hand means searching, reading many pages, noting facts and tracking where each came from. It is slow and repetitive. Asking a language model directly is faster, but creates new problems.

| Problem | Effect |
| --- | --- |
| Hallucination | The model states things that are not true |
| Missing or invented citations | The reader cannot check the answer |
| Outdated knowledge | The model does not know recent information |
| No control over actions | An automated agent may act without permission |

The goal of this project is an agent that researches on its own, shows the evidence behind every claim, and leaves the final decision to a person.

## &#32;Objectives

- Turn one question into a research plan.
- Collect current information from the web through tools.
- Extract facts with the exact sentence that supports them.
- Reject facts that the evidence does not support.
- Produce a report with traceable citations.
- Require human approval before publishing.
- Measure quality with repeatable metrics.

## Solution overview

Five specialised agents are connected by a LangGraph state machine. Each has one job, reads the shared state and writes back only what it changed. This makes each step easier to test and lets a later step check an earlier one.

1. The user asks: *How does the Model Context Protocol help AI agents use tools?*
2. The Planner creates up to 3 sub-questions, each with a search query.
3. The Researcher searches the web and reads the pages.
4. The Retriever extracts facts and quotes.
5. The Verifier keeps only supported facts, and may request one more search round.
6. The Writer produces the cited report.
7. The user approves or rejects it.

## Solution design

### System architecture

```mermaid
flowchart TB
    User([User]) --> UI[Web page]
    UI <--> API[FastAPI server]
    API <--> Graph[LangGraph workflow]
    Graph --> LLM[Groq LLM API]
    Graph --> Client[MCP client]
    Client --> Server[MCP server]
    Server --> Tavily[Tavily search]
    Server --> Web[Public web pages]
    API <--> DB[(PostgreSQL)]
    Graph <--> DB
```

### Agent workflow

```mermaid
flowchart TD
    Start([Question]) --> Planner
    Planner --> Researcher
    Researcher --> Retriever
    Retriever --> Verifier
    Verifier -- gaps and rounds left --> Researcher
    Verifier -- enough or limit reached --> Writer
    Writer -- no verified claims --> Done([End])
    Writer -- report ready --> Approval{Human approval}
    Approval -- approved --> Publish
    Approval -- rejected --> Done
    Publish --> Done
```

### Request lifecycle

```mermaid
sequenceDiagram
    participant U as User
    participant A as FastAPI
    participant G as LangGraph
    participant D as PostgreSQL
    U->>A: POST /api/research
    A->>D: Save run as running
    A-->>U: Run ID
    A->>G: Start graph in background
    G->>D: Checkpoint after each step
    loop Every 3 seconds
        U->>A: GET /api/runs/id
        A-->>U: Status and progress
    end
    G-->>A: Pause at approval
    A->>D: Save report as waiting_approval
    U->>A: POST approval
    A->>G: Resume from checkpoint
    A->>D: Save final status
```

### Run states

| Status | Meaning |
| --- | --- |
| `running` | Agents are working |
| `waiting_approval` | The report is ready for review |
| `publishing` | The decision is being processed |
| `published` | Approved and published |
| `rejected` | Rejected by the user |
| `completed` | Finished without enough evidence to publish |
| `failed` | An error or restart stopped the run |
| `publish_failed` | Approved, but the publish tool failed |
| `unfinished` | The graph stopped before reaching the end |

## Agents

| Agent | File | Model | Input | Output |
| --- | --- | --- | --- | --- |
| Planner | `agents/planner.py` | `gpt-oss-120b` | Question | Objective and up to 3 sub-questions |
| Researcher | `agents/researcher.py` | None | Search queries | Sources with page text |
| Retriever | `agents/retriever.py` | `gpt-oss-20b` | Sources | Facts with exact quotes |
| Verifier | `agents/verifier.py` | `gpt-oss-120b` | Facts and quotes | Verified and rejected facts, follow-up queries |
| Writer | `agents/writer.py` | `gpt-oss-120b` | Verified facts | Cited Markdown report |

**Planner.** Breaks the question into focused parts. The limit on sub-questions is enforced in code as well as in the prompt.

**Researcher.** Runs searches concurrently, removes duplicate URLs and downloads each new page. If a page cannot be read, its search snippet is used.

**Retriever.** Ranks page passages by words shared with the sub-question and sends only the best to the model, to stay within token limits. Python then confirms that each quote appears in its source, ignoring case, spacing, quote marks and dashes.

**Verifier.** Judges whether each quote supports its fact. A fact with no verdict is rejected. It can request further searches, up to 2 research rounds.

**Writer.** Writes claims that each point to evidence IDs. Claims without valid evidence are dropped. Python creates citation numbers, links and the list of uncovered sub-questions.

## Tools and MCP

The tools are exposed by a Model Context Protocol (MCP) server.

| Tool | Purpose | Safety measure |
| --- | --- | --- |
| `search_web` | Search using Tavily | At most 5 results per query |
| `fetch_page` | Download and extract page text | Blocks private and local addresses, checks redirects, limits size |
| `publish_report` | Publish an approved report | Refuses unless `approved` is true |

The application connects to the server in memory, which avoids a separate process. The same server can run over stdio for other MCP clients with `uv run python -m app.mcp_server`. Every tool call is logged, and a failed tool does not stop the research.

## Reliability and safety

Three checks protect against unsupported content. The first and third are code, and the second is a language model judgement.

```mermaid
flowchart LR
    F[Extracted fact] --> C1{Quote exists in source}
    C1 -- no --> X[Rejected]
    C1 -- yes --> C2{Quote supports fact}
    C2 -- no --> X
    C2 -- yes --> C3{Claim cites verified evidence}
    C3 -- no --> Y[Claim dropped]
    C3 -- yes --> R[In report]
```

| Risk | Measure |
| --- | --- |
| Publishing without permission | LangGraph `interrupt()` pauses the graph, and the tool checks approval again |
| Server-side request forgery | Only public http and https addresses can be fetched |
| Prompt injection from web pages | Prompts mark page text as untrusted. This lowers the risk but cannot remove it |
| Script injection in the web page | Report text is inserted as text, never as HTML |
| LLM rate limits or bad output | Rate limiter, retries and fallback to a second model |
| Malformed LLM output | Strict JSON schema validated with Pydantic |
| Overuse of a public demo | One run at a time and a daily run limit |
| Double approval | The status changes in a single database statement |
| Server restart | Checkpoints are kept in PostgreSQL, and interrupted runs are marked failed |

## Data model

| Table | Created by | Contents |
| --- | --- | --- |
| `research_runs` | This project | One row per research run |
| `checkpoints` | LangGraph | Saved graph state |
| `checkpoint_blobs` | LangGraph | Large state values |
| `checkpoint_writes` | LangGraph | Pending writes |
| `checkpoint_migrations` | LangGraph | Schema version history |

| Column in `research_runs` | Type | Description |
| --- | --- | --- |
| `id` | TEXT | Run ID, also the LangGraph thread ID |
| `question` | TEXT | The user’s question |
| `status` | TEXT | See run states |
| `report_markdown` | TEXT | Final report |
| `result` | JSONB | Report, sources, verified and rejected facts, tool calls |
| `created_at` | TIMESTAMPTZ | Creation time |
| `updated_at` | TIMESTAMPTZ | Last change |

## API reference

Interactive documentation is available at `/docs`.

| Method | Path | Description | Errors |
| --- | --- | --- | --- |
| GET | `/` | Web page | None |
| GET | `/health` | Health check | None |
| POST | `/api/research` | Start a run | 422 invalid question, 429 busy or daily limit |
| GET | `/api/runs/{run_id}` | Status, report and statistics | 404 unknown run |
| POST | `/api/runs/{run_id}/approval` | Approve or reject | 409 not waiting for approval |

## &#32;Evaluation

The agent is run on fixed questions, each with expected key points. A separate model, `qwen/qwen3.8-27b`, grades the reports. On 8 questions run and 7 graded:

| Metric | Definition | Result |
| --- | --- | --- |
| Answer correctness | Expected key points found in the report | 100% |
| Citation accuracy | Claims fully supported by their cited quotes | 95% |
| Unsupported statement rate (hallucination rate) | Claims and summary sentences not supported by any verified quote | 0% |
| Tool execution success rate | Successful tool calls divided by all tool calls | 88% |
| Task completion rate | Runs that produced a report with cited claims | 100% |

**How to read these results**

- The test set is small and covers well documented technical topics.
- Grading is done by a language model, not by human reviewers.
- Unsupported is measured against collected quotes, not absolute truth.
- The judge detected planted mistakes in `evals/check_judge.py`. This shows it catches obvious errors, not subtle ones.

```powershell
uv run python -m evals.check_judge
uv run python -m evals.run_evals --limit 8
```

Finished questions are skipped on the next run. Add `--fresh` to start again.

## Tech stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.12 |
| Agent orchestration | LangGraph, LangChain |
| Language models | Groq API |
| Tool protocol | MCP |
| Web search and extraction | Tavily, HTTPX, Trafilatura |
| Backend | FastAPI, Uvicorn |
| Database | PostgreSQL (Neon), psycopg |
| Validation | Pydantic |
| Frontend | HTML, CSS, JavaScript |
| Package manager | uv |
| Hosting | Render |

## Project structure

```
research-agent/
├── app/
│   ├── agents/
│   │   ├── planner.py        # Question to research plan
│   │   ├── researcher.py     # Web search and page reading
│   │   ├── retriever.py      # Fact and quote extraction
│   │   ├── verifier.py       # Fact checking
│   │   └── writer.py         # Cited report
│   ├── static/
│   │   └── index.html        # Web interface
│   ├── config.py             # Settings from environment
│   ├── db.py                 # PostgreSQL storage and checkpoints
│   ├── graph.py              # LangGraph workflow and approval
│   ├── llm.py                # Model calls, rate limit, fallback
│   ├── main.py               # FastAPI application
│   ├── mcp_client.py         # Tool calls and logging
│   ├── mcp_server.py         # MCP tools
│   ├── schemas.py            # LLM output schemas
│   └── state.py              # Shared graph state
├── evals/
│   ├── dataset.json          # Test questions and key points
│   ├── metrics.py            # Metric calculation and judge
│   ├── run_evals.py          # Evaluation runner
│   └── check_judge.py        # Judge sanity test
├── scripts/
│   ├── check_setup.py        # API keys and configuration
│   ├── check_db.py           # Database connection
│   ├── test_planner.py       # Planner only
│   ├── test_tools.py         # MCP tools and safety checks
│   ├── test_research.py      # Planner to Retriever
│   ├── test_report.py        # Full report with diagnostics
│   ├── test_graph.py         # Workflow with approval
│   └── test_db.py            # Resume after restart
├── .env.example
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
├── render.yaml               # Render deployment
├── run.py                    # Server entry point
└── README.md
```

## Getting started

You need [uv](https://docs.astral.sh/uv/), a [Groq](https://console.groq.com) API key, a [Tavily](https://app.tavily.com) API key and a PostgreSQL database such as [Neon](https://neon.com).

```powershell
git clone https://github.com/YOUR_USERNAME/ai-research-agent.git
cd ai-research-agent
uv sync
```

Create a `.env` file:

```
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
DATABASE_URL=your_postgresql_connection_string
```

Then check the setup and start the server:

```powershell
uv run python -m scripts.check_setup
uv run python -m scripts.check_db
uv run python run.py
```

Open http://127.0.0.1:8000. Always start with `run.py`, which selects the event loop the database driver needs on Windows.

## Configuration

Defaults are in `app/config.py` and can be overridden with environment variables.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Required | Language models |
| `TAVILY_API_KEY` | Required | Web search |
| `DATABASE_URL` | Required for the web app | PostgreSQL |
| `SMART_MODEL` | `openai/gpt-oss-120b` | Planning, verifying, writing |
| `FAST_MODEL` | `openai/gpt-oss-20b` | Fact extraction |
| `REQUESTS_PER_MINUTE` | 8 | Rate limit per model |
| `MAX_SUB_QUESTIONS` | 3 | Size of the plan |
| `RESULTS_PER_QUERY` | 3 | Search results per query |
| `MAX_RESEARCH_ROUNDS` | 2 | Limit of the search loop |
| `DAILY_RUN_LIMIT` | 10 | Runs allowed in 24 hours |

## Deployment

The repository includes a Render Blueprint, `render.yaml`. The database is hosted separately.

1. Push the repository to GitHub. Never commit `.env`.
2. In Render, choose **New**, then **Blueprint**, and select the repository.
3. Enter `GROQ_API_KEY`, `TAVILY_API_KEY` and `DATABASE_URL`.
4. Deploy, then check `/health`.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `401 Invalid API Key` | Copy the key again into `.env` |
| `429` rate limit | Wait, or try again the next day |
| Not enough evidence | Run `scripts.test_report` to see which stage rejected the facts |
| `DATABASE_URL is empty` | Add it to `.env` |
| `PoolTimeout` | Check the connection string and network |
| `ProactorEventLoop` error | Start with `run.py` |
| Some pages return `403` | The site blocks automated access, so the snippet is used |

## Limitations

- There is no user authentication. Anyone with a run’s link can view it and, if it is waiting, approve it.
- Only one research run can start at a time.
- Free service tiers limit speed and daily usage, and the hosted app sleeps when idle.
- A verified quote shows that a source says something, not that the source is correct.
- The report summary has no citations of its own.
- Address checking does not fully protect against DNS rebinding.
- Reports are kept in the database. Files in `reports/` are temporary on Render.
- Live progress is held in memory and is lost on restart.

## Future work

- User accounts and private research history
- A larger evaluation set with human review
- Source quality scoring
- Semantic passage retrieval using embeddings
- A task queue for concurrent runs
- Export to PDF