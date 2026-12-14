## Architecture

Talent Market Scout is built on a 14-node LangGraph `StateGraph` (`intake`, `load_preferences`, `assess_clarity`, `clarify`, `save_preferences`, `plan_search`, `approve_plan`, `fetch_postings`, `clean_dedupe`, `broaden_search`, `extract_batch`, `analyse`, `write_brief`, `render_outputs`). Alongside clarify-or-skip (`route_after_assess`) and enough-postings-or-broaden (`route_after_clean`, max 2 retries), `route_after_clarify` caps clarification at 2 rounds and `route_after_plan` routes to the optional `approve_plan` pause. When relevant postings exceed `BATCH_SIZE` (`200`), `route_after_clean` fans out via LangGraph's `Send` API to `extract_batch` branches (bounded by `max_concurrency = MAX_PARALLEL_BATCHES`, default `3`), and `analyse` reduces `batch_skill_results` deterministically by `batch_index` and unique posting ID (datasets `<= 200` go straight to `analyse`). Explicit `currency` and `default_country` preferences persist across runs via LangGraph's `InMemoryStore` (`("preferences", user_id)`), snapshotted atomically to a local JSON file (`.memory/preferences.json`) while never saving location-inferred values or personal text.

`ScoutState` organizes execution data into five functional groups:
- **Intent & preferences:** `request_raw`, `role`, `location`, `seniority`, `work_mode`, `currency`, `currency_source`, `default_country`, `country_source`, `approve_plan`, `memory_enabled`, `user_id`.
- **Clarification:** `clarification_questions`, `asked_questions`, `clarification_answers`, `clarification_round`.
- **Retrieval & cleaning:** `search_plan`, `postings`, `fetched_count`, `unique_count`, `relevant_count`, `retry_count`.
- **Caveats & analysis:** `data_limited`, `dataset_notes`, `batch_skill_results`, `analysis`, `final_report`.
- **Traceability:** append-only `run_notes` using `Annotated[list[str], operator.add]`.

Plain Python performs every calculation—deduplication, title filtering, recency counts, employer normalization, annual IQR compensation, skill aggregation, confidence tiers, and demand-side outlook—while Gemini is restricted to intake parsing, `SearchPlan` generation, `search_jobs` tool selection (with fixed 25-item paging and deterministic variant top-up), per-batch skill extraction, and narrative wording validated against computed facts. Separating computation from phrasing ensures every metric traces back to real `postings.json` IDs with zero fabricated numbers.

## Human-in-the-loop

When `assess_clarity` detects a missing location, broad state/region, or generic role (such as `"Engineer, Texas"`), it routes to `clarify`, which pauses execution by calling `interrupt({"questions": ...})`. Graph persistence uses `MemorySaver` keyed by a per-run UUID `thread_id`, and `app/main.py` resumes the paused execution on that identical `thread_id` with `Command(resume=answers)`—verified in `samples/ambiguous_request/graph_trace.json`, where `pause_thread_id` and `resume_thread_id` match `thread_id`.

Because LangGraph re-executes the interrupted node from the top upon resume, everything preceding `interrupt()` in `clarify` is strictly read-only with no side effects or LLM calls. Structured extraction, state qualification (`"Austin"` -> `"Austin, Texas"`), conflict logging, and `run_notes` updates execute only after `interrupt()` returns. `route_after_clarify` enforces `MAX_CLARIFICATION_ROUNDS = 2`; if answers remain vague after round 2, `_apply_assumptions` applies explicit defaults, logs them in `run_notes`, and proceeds without endless prompting. When `approve_plan` is enabled (`--approve-plan` or the UI checkbox), `route_after_plan` pauses execution a second time after `plan_search` with `interrupt({"kind": "plan_approval", "plan": ...})` so the user can approve or edit title variants (filtered through `filter_title_variants`), location, days old, and target postings on the same `thread_id` before any Adzuna calls run.

## Failure modes

- **Truncated descriptions:** Adzuna snippets averaged about 500 characters in both live samples, making extracted skill percentages conservative lower bounds (`SQL` at 4.76% in Bangalore; `Java`/`React` at 10.2% in Austin).
- **Low pay disclosure:** Only 6 of 63 Bangalore postings (Low confidence) and 14 of 98 Austin postings disclosed salaries, and 84 Adzuna-predicted Austin salaries were excluded, making salary bands indicative.
- **Demand-side proxy:** `HiringOutlook` uses only job-posting signals because candidate-supply and applicant-volume data are unavailable.
- **Rule-based filter edges:** Deterministic exclusions reject edge cases such as `'Senior Systems Engineer – Angular / Node.js Full-Stack Developer'`, `'Architect Software Engineer'`, and `'Data Analytics Lead'` in the sample `run_notes.md` logs.
- **API & cache constraints:** Free-tier Gemini and Adzuna quotas can throttle runs (handled via fallbacks); 6 of 6 searches in `samples/clear_request` and 3 of 5 in `samples/ambiguous_request` were served from `.cache/adzuna/` rather than live HTTP.
- **Unverified at live scale:** Hourly/monthly salary conversion and the `Send` API `>200`-posting parallel extraction path are verified with mocked tests and a replay of real saved postings with a reduced batch size (`BATCH_SIZE = 20`), but NOT with a live `200+` dataset.
- **Regenerated samples:** Both sample bundles were regenerated after the summary intensity and `OCI` alias fixes, with some Adzuna responses served from cache.

## What's next

- Integrate a second jobs source with full descriptions to reduce snippet bias.
- Incorporate candidate-supply metrics alongside posting demand in `HiringOutlook`.
- Expose checkpoints and saved brief artifacts behind a lightweight web UI.
