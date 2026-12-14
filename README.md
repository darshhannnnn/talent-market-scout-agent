

https://github.com/user-attachments/assets/b46ec2d6-463d-4a65-87be-d9318ae014a5
## 🌐 Live Website

🔗 [Visit Talent Market Scout](https://talent-market-scout-agent-636w.onrender.com/)
# Talent Market Scout

An interactive LangGraph + Gemini + Adzuna talent market intelligence agent that clarifies ambiguous hiring requests via human-in-the-loop (HITL) interrupts, retrieves live job postings, cleans and deduplicates records, computes demand/salary/skill analytics, and renders auditable JSON and Markdown market briefs.

## Table of Contents
- [Objective](#objective)
- [Features](#features)
- [Architecture](#architecture)
- [Long-term Memory](#long-term-memory)
- [Setup](#setup)
- [API Key Configuration](#api-key-configuration)
- [Running the Agent](#running-the-agent)
- [Web UI](#web-ui)
- [Hosted Demo](#hosted-demo)
- [Running Tests](#running-tests)
- [Outputs & Caching](#outputs--caching)
- [Known Limitations](#known-limitations)
- [Sample Runs](#sample-runs)

## Objective
Turn a free-form hiring query (for example, `"Data Analyst, Bangalore"` or `"Engineer, Texas"`) into a reproducible, fact-checked market brief grounded strictly in retrieved Adzuna postings, with explicit confidence ratings and full posting-level traceability.

## Features
- **Natural-language intake & HITL clarification:** Parses `role`, `location`, `seniority`, `work_mode`, and `currency`; pauses with LangGraph `interrupt()` when discipline or city is ambiguous and resumes on the same `thread_id` (capped at 2 clarification rounds).
- **Optional search-plan review (second HITL pause):** When enabled (`--approve-plan` in the CLI or the **"Review the search plan before fetching"** checkbox in the Web UI), execution pauses right after `plan_search` so you can approve or edit title variants, location, posting age window, and target postings on the same `thread_id` before any Adzuna calls run.
- **Tool-calling Adzuna retrieval:** Plans search variants (`SearchPlan`) and executes `search_jobs` across all variants with constant per-variant page sizes, exponential backoff, and optional on-disk caching.
- **Deterministic cleaning & broadening:** Normalizes postings, deduplicates by Adzuna ID and `(title, company, location)`, filters irrelevant titles, and broadens queries up to 2 rounds if relevant volume is below `MIN_POSTINGS = 30`.
- **Market analytics:** Pure-Python demand/recency/employer concentration, annual salary normalization with plausibility bounds and optional currency conversion, and hybrid (LLM + keyword/alias) skill extraction with LangGraph `Send` API map-reduce fan-out above `BATCH_SIZE = 200` (bounded by `MAX_PARALLEL_BATCHES = 3`).
- **Validated deliverables:** Generates `brief.json`, `brief.md`, and `postings.json` with number-verified narrative text, per-insight confidence levels, a rule-based hiring outlook, and full run notes.

## Architecture

```mermaid
flowchart LR
    U[User / CLI] --> LG[LangGraph StateGraph]
    LG --> GEM[Google Gemini LLM]
    LG --> ADZ[Adzuna Jobs API]
    LG --> SVC[Services: cleaning, demand, salary, skills]
    SVC --> OUT[JSON & Markdown Outputs]
```

**Graph flow (`app/graph/workflow.py`):**
- `START -> intake -> load_preferences -> assess_clarity -> (clarify loop max 2 rounds) -> save_preferences -> plan_search -> (optional approve_plan pause) -> fetch_postings -> clean_dedupe -> (broaden_search loop max 2 retries -> fetch_postings | >200 postings Send fan-out to extract_batch) -> analyse -> write_brief -> render_outputs -> END`
- **`ScoutState` (`app/graph/state.py`):** Tracks `request_raw`, parsed query fields, preference provenance (`currency_source`, `country_source`, `default_country`), clarification Q&A/round, `search_plan`, `postings`, counts (`fetched_count`, `unique_count`, `relevant_count`, `retry_count`), `data_limited`, `dataset_notes`, `batch_skill_results`, `analysis`, `final_report`, and append-only `run_notes`.

See [docs/architecture.md](docs/architecture.md) for the full Mermaid workflow diagram, design decisions, and retry/loop bounds.

## Long-term Memory

Talent Market Scout uses a LangGraph `InMemoryStore` (`app/memory.py`) to remember explicit user preferences across separate runs (`thread_id`s and process restarts):

- **What is stored (and nothing else):** Only two allowed keys under namespace `("preferences", "local")`: `currency` (ISO code such as `USD` or `INR`) and `default_country` (two-letter Adzuna code such as `us` or `in`). Location-inferred currencies or countries have source `"inferred"` and are **never** saved; request text, answers, names, employers, and credentials are never stored.
- **Where it persists:** Atomically snapshotted to `.memory/preferences.json` (git-ignored via `.memory/`), and reloaded into a fresh `InMemoryStore` on startup. Corrupt or missing snapshots start empty with a recorded run note.
- **How to inspect or forget:**
  - CLI: `python -m app.main --show-preferences`, `python -m app.main --forget-preferences`, or skip reading/writing for one run with `--no-memory`.
  - Web API / UI: `GET /api/memory`, `DELETE /api/memory`, and the **"Remembered preferences"** chip with **"Forget"** on the start screen.
- **Hosted mode off by default:** Controlled by `MEMORY_ENABLED` (`true` locally by default; defaults to `false` when `HOSTED_DEMO=true` so public visitors do not share one local preference store). In hosted mode `/api/memory` returns `enabled: false`.

## Setup
Requires **Python 3.11+** (tested on Python 3.12).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## API Key Configuration
1. **Google Gemini API key:** Create a key in Google AI Studio (`https://aistudio.google.com/`).
2. **Adzuna API credentials:** Register for an `app_id` and `app_key` at the Adzuna Developer Portal (`https://developer.adzuna.com/`).
3. Copy `.env.example` to `.env` and populate your keys:

```bash
cp .env.example .env
```

Variables in `.env.example`:
- `GOOGLE_API_KEY` — Google Gemini API key
- `ADZUNA_APP_ID` — Adzuna application ID
- `ADZUNA_APP_KEY` — Adzuna application key
- `LLM_MODEL` — Gemini model ID (default: `gemini-3.1-flash-lite`)
- `ADZUNA_DEFAULT_COUNTRY` — Default two-letter Adzuna country code (default: `in`)
- `ADZUNA_CACHE` — Enable/disable on-disk Adzuna response cache (`true` / `false`, default: `true`)
- `ADZUNA_CACHE_TTL_HOURS` — Cache TTL in hours (default: `24`)
- `MAX_PARALLEL_BATCHES` — Optional concurrency cap (`max_concurrency`, default: `3`) for parallel `Send` skill-extraction batches when `postings > 200`
- `MEMORY_ENABLED` — Enable/disable LangGraph Store preference memory (`true` locally by default; defaults to `false` when `HOSTED_DEMO=true`)

Verify connectivity before running the full pipeline:
```bash
python scripts/check_connections.py
```

## Running the Agent
**One-shot mode:**
```bash
python -m app.main "Data Analyst, Bangalore"
```

**One-shot with search-plan review (optional second pause before fetching):**
```bash
python -m app.main "Data Analyst, Bangalore" --approve-plan
```
Shows the generated `SearchPlan`, lets you press Enter to approve or type `e` to edit title variants, location, days old, and target postings (blank keeps the current value), and resumes on the same `thread_id`. Works with `--save-sample`.

**Interactive mode (supports HITL clarification pause/resume):**
```bash
python -m app.main
```
(`python scripts/run_cli.py` is also supported and delegates to `app.main`.)

## Web UI
Launch the FastAPI SSE streaming server and static web interface:
```bash
uvicorn app.web.server:app --reload --port 8000
```
Then open `http://localhost:8000` in your browser.
- **Screens:**
  - `#/` **Landing**: Bento overview populated from `clear_request` with real sample skills, postings analysed, and salary preview.
  - `#/start` **Start run**: Single-line request input, example chips, Live run vs. Replay mode cards (including the **"Review the search plan before fetching"** checkbox on the Live run card), and saved sample launcher cards.
  - `#/run` **Live progress & clarification**: Live 10-step progress bar (`Step N of 10`), collapsible inline-SVG workflow graph, streamed activity log, fetched/kept/duplicate/broadening tiles, Stop run control, the interactive human-in-the-loop question card on `clarify`, and the plan-approval review/edit card (`Approve and fetch` / `Save edits and fetch`) on `plan_search` when enabled (resuming on the same `thread_id`).
  - `#/brief` **Brief**: Hiring outlook badge and scale, KPI tiles, confidence-tagged insights, currency-formatted salary range bar, skills and top-employer charts, recommendations, collapsible run notes, and JSON/Markdown downloads.
- **Sample replay mode:** Select a saved run (`clear_request` / `ambiguous_request`) to animate the stepper offline (including the clarification pause/resume on `ambiguous_request`) with zero API calls or keys required.
- **API usage:** Live runs triggered from **Run Scout** call the configured Gemini and Adzuna APIs and use API credits/quota unless matching Adzuna responses are cached (`ADZUNA_CACHE=true`).

## Hosted Demo

When deployed on a public host (such as a single-process Render Web Service), optional environment variables enable quota and abuse protection while keeping sample exploration open to everyone:

- **Open without credentials:** Landing previews, saved sample listings (`GET /api/samples`), sample detail/replay (`GET /api/samples/{name}`), health checks (`GET /api/health`), and public runtime flags (`GET /api/config`) require no access code or API keys.
- **Gated live runs:** Setting `HOSTED_DEMO=true` requires visitors to enter an access code (available on request) sent via the `X-Access-Code` header to `POST /api/runs/start`, `POST /api/runs/resume`, and `POST /api/runs/stop` (validated in constant time against `LIVE_ACCESS_CODE`; if unset, live runs are disabled). A global in-memory daily cap (`LIVE_RUNS_PER_DAY`, default `10`, resetting at UTC midnight) and single-active-run lock protect upstream quotas.
- **Seeded Adzuna cache:** Committed read-only cache files under `demo_cache/adzuna/` (exported via `python scripts/export_demo_cache.py`) serve the saved demo queries without consuming Adzuna quota. When `ALLOW_FRESH_ADZUNA=false` (the default in hosted mode), queries not present in `.cache/adzuna/` or `demo_cache/adzuna/` return a readable message without calling Adzuna.
- **Cold starts & in-memory state:** Free/starter single-instance hosts may sleep after idle periods, causing a short cold start on the next request. Because the LangGraph `MemorySaver` checkpointer, active run lock, paused clarification state, and daily counter all reside in process memory, a server restart or worker recycle drops any paused clarification thread.

### Render Deployment Settings

- **Runtime:** Python `3.12` (pinned via `.python-version`)
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:**
  ```bash
  uvicorn app.web.server:app --host 0.0.0.0 --port $PORT --workers 1
  ```
  *(Exactly `--workers 1` is required because the checkpointer, paused runs registry, and active-run lock live in process memory.)*
- **Health Check Path:** `/api/health`
- **Environment Variable Names (set values in Render dashboard, never in git):**
  - `GOOGLE_API_KEY`
  - `LLM_MODEL`
  - `ADZUNA_DEFAULT_COUNTRY`
  - `ADZUNA_CACHE`
  - `ADZUNA_CACHE_TTL_HOURS`
  - `ADZUNA_APP_ID` *(optional if `ALLOW_FRESH_ADZUNA=false` and only using seeded queries)*
  - `ADZUNA_APP_KEY` *(optional if `ALLOW_FRESH_ADZUNA=false` and only using seeded queries)*
  - `HOSTED_DEMO`
  - `LIVE_ACCESS_CODE`
  - `LIVE_RUNS_PER_DAY`
  - `ALLOW_FRESH_ADZUNA`

## Running Tests
All unit and integration tests run completely offline using mocked HTTP and fake LLMs:
```bash
pytest -v
```

## Outputs & Caching
- **Deliverables:** Each run writes `brief.json`, `brief.md`, and `postings.json` (retaining raw Adzuna records) under `outputs/<YYYYMMDD_HHMMSS>_<slug>/` (ignored by git except `outputs/samples/`).
- **Response cache:** Successful non-empty Adzuna responses are cached under `.cache/adzuna/` (ignored by git) when `ADZUNA_CACHE=true`. Cached responses are flagged in `run_notes` with their `fetched_at` timestamp and noted in brief limitations so cached data is never presented as fresh.

## Known Limitations
- **Truncated descriptions:** Adzuna API listings return short description snippets rather than full job descriptions, so extracted skill frequencies represent a lower bound.
- **Low pay disclosure:** Many postings omit salary figures (`salary_min`/`salary_max` missing), and Adzuna-predicted salaries (`salary_is_predicted`) are excluded from disclosed pay statistics; salary confidence is marked `Low` when `n_disclosed < 10`.
- **Salaries only for disclosing postings:** Compensation bands reflect only postings that explicitly disclose pay and may carry disclosure bias.
- **Demand-side outlook proxy:** `HiringOutlook` is computed solely from job posting signals (volume, employer breadth, recency, dispersion, disclosure rate) without candidate-supply or applicant-volume data.
- **Adzuna free-tier call limits:** Account-specific per-minute, daily, and monthly quotas apply on Adzuna free keys (see your Adzuna developer dashboard).
- **Free-tier LLM quotas:** Gemini API free-tier rate/daily request limits can cause throttling (`429`) or timeouts on heavier models; deterministic fallbacks handle outages gracefully.

## Sample Runs

Two reproducible benchmark runs are stored under `samples/` (generated directly by `python -m app.main ... --save-sample <dir>` with live Gemini and Adzuna calls):

- `samples/clear_request/` — clear one-shot request (`"Data Analyst, Bangalore"`, no clarification interrupt).
- `samples/ambiguous_request/` — ambiguous request (`"Engineer, Texas"`, triggering human-in-the-loop clarification pause/resume on the same `thread_id`).

Each sample directory contains:
- `input.txt`: original request string.
- `questions.json`: clarification questions asked (`[]` when no clarification is needed).
- `answers.json`: user clarification answers (`[]` when none).
- `brief.json`: structured `MarketBrief` JSON output.
- `brief.md`: formatted Markdown market brief.
- `run_notes.md`: complete readable run notes (filter/cleaning counts, assumptions, failures, batch info).
- `postings.json`: analysed postings including raw Adzuna records for full traceability.
- `transcript.txt`: terminal interaction log (prompts, answers, and output paths).
- `graph_trace.json`: execution metadata (`node_order`, `interrupt_fired`, pause/resume `thread_id`, `retry_count`, and fetched/unique/relevant counts).

### Headline Results
| Sample | Request | Interrupt Fired | Fetched / Unique / Relevant | Pay Disclosure | Hiring Outlook |
| --- | --- | --- | --- | --- | --- |
| [`samples/clear_request`](samples/clear_request/brief.md) | `Data Analyst, Bangalore` | `False` | `122 / 103 / 63` | `6 / 63 (9.52%, Low)` | `Competitive` |
| [`samples/ambiguous_request`](samples/ambiguous_request/brief.md) | `Engineer, Texas` (resolved: `Software Engineer, Austin, Texas`) | `True` | `125 / 108 / 98` | `14 / 98 (14.29%, Medium)` | `Competitive` |
