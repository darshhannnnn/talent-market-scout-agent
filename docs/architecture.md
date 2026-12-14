# Talent Market Scout Architecture

## System Architecture

```mermaid
flowchart LR
    U[User / CLI] --> LG[LangGraph StateGraph]
    LG --> CP[MemorySaver Checkpointer]
    LG --> ST[InMemoryStore Preferences + .memory/preferences.json]
    LG --> GEM[Google Gemini LLM]
    LG --> ADZ[Adzuna Jobs API]
    LG --> SVC[Services: cleaning, demand, salary, skills]
    SVC --> OUT[JSON & Markdown Outputs]
```

## Workflow Diagram

```mermaid
flowchart TD
    START([START]) --> intake
    intake --> load_preferences
    load_preferences --> assess_clarity
    assess_clarity -->|clarification_questions non-empty| clarify
    assess_clarity -->|clear| save_preferences
    clarify -->|still ambiguous and round < 2| clarify
    clarify -->|clear or round >= 2| save_preferences
    save_preferences --> plan_search
    plan_search -->|approve_plan is True| approve_plan
    plan_search -->|approve_plan is False| fetch_postings
    approve_plan --> fetch_postings
    fetch_postings --> clean_dedupe
    clean_dedupe -->|relevant_count < MIN_POSTINGS and retry_count < 2| broaden_search
    clean_dedupe -->|postings > BATCH_SIZE: Send fan-out| extract_batch
    clean_dedupe -->|postings <= BATCH_SIZE| analyse
    extract_batch --> analyse
    broaden_search --> fetch_postings
    analyse --> write_brief
    write_brief --> render_outputs
    render_outputs --> END([END])
```

## Nodes and Edges

- **Nodes:** `intake`, `load_preferences`, `assess_clarity`, `clarify`, `save_preferences`, `plan_search`, `approve_plan`, `fetch_postings`, `clean_dedupe`, `broaden_search`, `extract_batch`, `analyse`, `write_brief`, `render_outputs`.
- **Sequential edges:** `START -> intake -> load_preferences -> assess_clarity`, `save_preferences -> plan_search`, `approve_plan -> fetch_postings -> clean_dedupe`, `broaden_search -> fetch_postings`, `extract_batch -> analyse -> write_brief -> render_outputs -> END`.
- **Conditional routers:**
  - `route_after_assess` (`assess_clarity -> clarify | save_preferences`)
  - `route_after_clarify` (`clarify -> clarify | save_preferences`, max 2 rounds)
  - `route_after_plan` (`plan_search -> approve_plan | fetch_postings`, enters `approve_plan` only when `approve_plan=True`)
  - `route_after_clean` (`clean_dedupe -> broaden_search | Send(extract_batch) list | analyse`, bounded to 2 retries against `MIN_POSTINGS = 30`, fanning out via `Send` only when `len(postings) > BATCH_SIZE`)

## `ScoutState` Fields

| Field | Type | Purpose |
|---|---|---|
| `request_raw` | `str` | Original raw user query string |
| `role` | `str \| None` | Parsed target job role title |
| `location` | `str \| None` | Parsed target city, region, or country |
| `seniority` | `str \| None` | Target seniority level if specified |
| `work_mode` | `str \| None` | Preferred work arrangement (remote, hybrid, onsite) |
| `currency` | `str \| None` | Target currency code for salary reporting |
| `currency_source` | `str \| None` | Provenance of `currency`: `user`, `memory`, `inferred`, or `None` |
| `default_country` | `str \| None` | Explicit or remembered Adzuna country code |
| `country_source` | `str \| None` | Provenance of `default_country`: `user`, `memory`, `inferred`, or `None` |
| `memory_enabled` | `bool` | Whether Store preference loading/saving runs for this thread |
| `user_id` | `str` | Store namespace user ID (defaults to `local`) |
| `clarification_questions` | `list[str]` | Follow-up questions when request is ambiguous |
| `clarification_answers` | `list[str]` | User responses to clarification questions |
| `clarification_round` | `int` | Number of clarification rounds completed (max 2) |
| `approve_plan` | `bool` | Optional gate (`False` default) to pause at `approve_plan` before fetching |
| `search_plan` | `dict` | Structured search parameters and broadening metadata |
| `postings` | `list[dict]` | Raw or cleaned job posting records |
| `fetched_count` | `int` | Total postings returned by `fetch_postings` |
| `unique_count` | `int` | Postings remaining after deduplication |
| `relevant_count` | `int` | Postings matching relevance filters after cleaning |
| `retry_count` | `int` | Number of search-broadening retries attempted |
| `data_limited` | `bool` | True when relevant postings stay below `MIN_POSTINGS` after retries |
| `dataset_notes` | `list[str]` | Caveats about dataset size or coverage limitations |
| `analysis` | `dict` | Aggregated salary, skill, and market metrics |
| `batch_skill_results` | `Annotated[list[dict], operator.add]` | Parallel `extract_batch` outputs merged and cleared by `analyse` |
| `final_report` | `dict` | Formatted output brief and rendered artifacts |
| `run_notes` | `Annotated[list[str], operator.add]` | Append-only execution trace notes |

## Design Decisions

1. **Human-in-the-loop pause:** The graph pauses at `clarify` (`interrupt({"kind": "clarification", ...})`) and optionally at `approve_plan` (`interrupt({"kind": "plan_approval", ...})` when `approve_plan=True`), resuming via `Command(resume=...)` on the same `thread_id` backed by a `MemorySaver` checkpointer.
2. **Optional plan approval (`approve_plan`):** Kept off by default so standard runs never stall before retrieval; when enabled, `approve_plan` does zero LLM or API work before `interrupt()`, clamps edited fields (`1-6` variants filtered through `filter_title_variants`, `max_days_old` `1-90`, `target_postings` `10-200`, non-empty `location`) via `SearchPlan`, falls back cleanly to the original plan on malformed edits, and runs at most once per run (`approve_plan -> fetch_postings`).
3. **Search retries:** Broadening retries are capped at 2 and routed by `route_after_clean`, which compares `relevant_count` against `MIN_POSTINGS`.
4. **Parallel map-reduce skill extraction (`Send` API):** Datasets larger than `BATCH_SIZE` (`200`) fan out via `route_after_clean` into `Send("extract_batch", ...)` branches instead of running sequentially inside `analyse`, because LLM structured-output calls are I/O-bound and dominate runtime on large datasets. Keeping `<= 200` postings on the direct `clean_dedupe -> analyse` edge avoids orchestration overhead on small runs, while sorting reduced `batch_skill_results` by `batch_index` and aggregating by unique posting ID guarantees order-independent results identical to single-batch execution, bounded by `max_concurrency = MAX_PARALLEL_BATCHES` (`3`) to respect free-tier LLM rate limits.
5. **Final report generation:** Analysis outputs populate a Pydantic market-brief model, which is then rendered into JSON and Markdown deliverables.
6. **Checkpointer vs. Store (short-term vs. long-term memory):** The `MemorySaver` checkpointer tracks ephemeral, per-run `ScoutState` keyed by `thread_id` so clarification and plan-approval interrupts pause and resume cleanly inside one session. By contrast, the LangGraph `InMemoryStore` (`app/memory.py`, backed by an atomic local JSON snapshot at `.memory/preferences.json`) persists only explicit user preferences (`currency` and `default_country` under `("preferences", user_id)`) across separate runs and process restarts without storing request text, answers, or location-inferred values.
7. **Hiring outlook proxy:** The rule-based `HiringOutlook` score is a **demand-side proxy** derived strictly from Adzuna posting signals (volume, employer breadth, recency share, salary dispersion, and pay disclosure rate); no candidate-supply data is available.

## Retry & Loop Bounds

Every loop and retry in `app/` is explicitly bounded:

| Component | Symbol / Location | Bound |
|---|---|---|
| Clarification HITL loop | `MAX_CLARIFICATION_ROUNDS = 2` (`app/graph/nodes.py`, `route_after_clarify` in `app/graph/edges.py`) | Max 2 rounds; assumes defaults after round 2 |
| Plan approval HITL gate | `approve_plan` (`app/graph/nodes.py`, `route_after_plan` in `app/graph/edges.py`) | Single optional pause (`approve_plan -> fetch_postings`); malformed edits keep original plan |
| Broadening refetch loop | `route_after_clean` (`app/graph/edges.py`) | Max 2 retries (`retry_count < 2`) |
| LLM tool-calling fetch loop | `MAX_TOOL_ROUNDS = 6` (`app/graph/nodes.py`) | Max 6 LLM tool rounds per fetch pass |
| Adzuna HTTP retries | `_MAX_ATTEMPTS = 3` (`app/tools/jobs_api.py`) | Max 3 attempts with exponential backoff (`1s`, `2s`) on 429/5xx/timeout |
| Gemini client retries | `max_retries = 2` (`app/llm.py`) | Max 2 client retries (`request_timeout = 30.0s`) |
| Skill extraction batch loop | `BATCH_SIZE = 200`, `MAX_PARALLEL_BATCHES = 3` (`app/config.py`, `app/graph/edges.py`) | Finite chunks of <= 200 postings; max 3 concurrent `Send` branches and 2 LLM attempts (1 retry) per batch |
| Brief narrative validation loop | `write_brief` (`app/graph/nodes.py`) | Max 3 attempts (1 initial + 2 retries) before deterministic template fallback |
| Employer suffix stripping | `normalize_employer_name` (`app/services/demand_analysis.py`) | Bounded by `len(tokens)` of the employer name |

## Web Interface

`app/web/server.py` serves a zero-build static frontend (`app/web/static/{index.html,styles.css,app.js}`) with hash routes (`#/`, `#/start`, `#/run`, `#/brief`) alongside SSE endpoints (`POST /api/runs/start`, `POST /api/runs/resume`, `POST /api/runs/stop`) backed by one shared process-level `MemorySaver`-compiled graph (serialized to one live stream at a time, sharing the `stream_graph_pass` runner with `app/main.py`) and zero-API sample replay endpoints (`GET /api/samples`, `GET /api/samples/{name}`). New graph runs also write `analysis.json` in `render_outputs`, while legacy saved samples replay demand, salary, and keyword skill services cleanly in-process.
