## Architecture

Talent Market Scout is built on a 10-node LangGraph `StateGraph` (`intake`, `assess_clarity`, `clarify`, `plan_search`, `fetch_postings`, `clean_dedupe`, `broaden_search`, `analyse`, `write_brief`, `render_outputs`). The two routing decisions the assignment asks for are clarify-or-skip (route_after_assess) and enough-postings-or-broaden (route_after_clean, at most 2 retries); a third small edge, route_after_clarify, only bounds the clarification loop to 2 rounds.

`ScoutState` organizes execution data into five functional groups:
- **Intent:** `request_raw`, `role`, `location`, `seniority`, `work_mode`, `currency`.
- **Clarification:** `clarification_questions`, `asked_questions`, `clarification_answers`, `clarification_round`.
- **Retrieval & cleaning:** `search_plan`, `postings`, `fetched_count`, `unique_count`, `relevant_count`, `retry_count`.
- **Caveats & analysis:** `data_limited`, `dataset_notes`, `analysis`, `final_report`.
- **Traceability:** append-only `run_notes` using `Annotated[list[str], operator.add]`.

Plain Python performs every calculation—deduplication, title filtering, recency counts, employer normalization, annual IQR compensation, skill aggregation, confidence tiers, and demand-side outlook—while Gemini is restricted to intake parsing, `SearchPlan` generation, `search_jobs` tool selection (with fixed 25-item paging and deterministic variant top-up), per-batch skill extraction, and narrative wording validated against computed facts. Separating computation from phrasing ensures every metric traces back to real `postings.json` IDs with zero fabricated numbers.

## Human-in-the-loop

When `assess_clarity` detects a missing location, broad state/region, or generic role (such as `"Engineer, Texas"`), it routes to `clarify`, which pauses execution by calling `interrupt({"questions": ...})`. Graph persistence uses `MemorySaver` keyed by a per-run UUID `thread_id`, and `app/main.py` resumes the paused execution on that identical `thread_id` with `Command(resume=answers)`—verified in `samples/ambiguous_request/graph_trace.json`, where `pause_thread_id` and `resume_thread_id` match `thread_id`.

Because LangGraph re-executes the interrupted node from the top upon resume, everything preceding `interrupt()` in `clarify` is strictly read-only with no side effects or LLM calls. Structured extraction, state qualification (`"Austin"` -> `"Austin, Texas"`), conflict logging, and `run_notes` updates execute only after `interrupt()` returns. `route_after_clarify` enforces `MAX_CLARIFICATION_ROUNDS = 2`; if answers remain vague after round 2, `_apply_assumptions` applies explicit defaults, logs them in `run_notes`, and proceeds without endless prompting.

## Failure modes

- **Truncated descriptions:** Adzuna snippets averaged about 500 characters in both live samples, making extracted skill percentages conservative lower bounds (`SQL` at 7.81% in Bangalore; `C++` at 7.89% in Austin).
- **Low pay disclosure:** Only 6 of 64 Bangalore postings (Low confidence) and 15 of 76 Austin postings disclosed salaries, and 61 Adzuna-predicted Austin salaries were excluded, making salary bands indicative.
- **Demand-side proxy:** `HiringOutlook` uses only job-posting signals because candidate-supply and applicant-volume data are unavailable.
- **Rule-based filter edges:** Deterministic exclusions reject edge cases such as `'Systems Engineer (Angular)'`, `'Front-End Technical Lead'`, and `'Data Analytics Lead'` in the sample `run_notes.md` logs.
- **API & cache constraints:** Free-tier Gemini and Adzuna quotas can throttle runs (handled via fallbacks), and 4 of 5 searches in `samples/clear_request` were served from `.cache/adzuna/` rather than live HTTP.
- **Unverified at live scale:** Hourly/monthly salary conversion and `>200`-posting batching are verified with mocked tests and a replay of real postings with a reduced batch size (`BATCH_SIZE = 20`), but not with a live `200+` dataset.
- **Minor sample wording slips:** In `samples/ambiguous_request/brief.md`, the LLM summary calls the market `"highly competitive"` while the rating is `"Competitive"`, and recommends unexpanded `"OCI"`; both wording slips are fixed in code, though the committed samples predate the fix.

## What's next

- Add a second `interrupt()` checkpoint after `plan_search` so users can approve or edit search variants before fetching.
- Fan out `>200`-posting skill extraction batches concurrently with LangGraph's `Send` API.
- Integrate a second jobs source with full descriptions to reduce snippet bias.
- Incorporate candidate-supply metrics alongside posting demand in `HiringOutlook`.
- Expose checkpoints and saved brief artifacts behind a lightweight web UI.
- Persist user currency and default location preferences across sessions using LangGraph `Store`.
