# Talent Market Scout Architecture (Stub Skeleton)

## Workflow Diagram

```mermaid
flowchart TD
    START([START]) --> intake
    intake --> assess_clarity
    assess_clarity -->|clarification_questions non-empty| clarify
    assess_clarity -->|clear| plan_search
    clarify --> plan_search
    plan_search --> fetch_postings
    fetch_postings --> clean_dedupe
    clean_dedupe -->|relevant_count < MIN_POSTINGS and retry_count < 2| broaden_search
    clean_dedupe -->|sufficient or retry_count >= 2| analyse
    broaden_search --> fetch_postings
    analyse --> write_brief
    write_brief --> render_outputs
    render_outputs --> END([END])
```

## Nodes and Edges

- **Nodes:** `intake`, `assess_clarity`, `clarify`, `plan_search`, `fetch_postings`, `clean_dedupe`, `broaden_search`, `analyse`, `write_brief`, `render_outputs`.
- **Sequential edges:** `START -> intake -> assess_clarity`, `clarify -> plan_search`, `plan_search -> fetch_postings -> clean_dedupe`, `broaden_search -> fetch_postings`, `analyse -> write_brief -> render_outputs -> END`.
- **Conditional routers:**
  - `route_after_assess` (`assess_clarity -> clarify | plan_search`)
  - `route_after_clean` (`clean_dedupe -> broaden_search | analyse`, bounded to 2 retries against `MIN_POSTINGS = 30`)

## `ScoutState` Fields

| Field | Type | Purpose |
|---|---|---|
| `request_raw` | `str` | Original raw user query string |
| `role` | `str \| None` | Parsed target job role title |
| `location` | `str \| None` | Parsed target city, region, or country |
| `seniority` | `str \| None` | Target seniority level if specified |
| `work_mode` | `str \| None` | Preferred work arrangement (remote, hybrid, onsite) |
| `currency` | `str \| None` | Target currency code for salary reporting |
| `clarification_questions` | `list[str]` | Follow-up questions when request is ambiguous |
| `clarification_answers` | `list[str]` | User responses to clarification questions |
| `search_plan` | `dict` | Structured search parameters and broadening metadata |
| `postings` | `list[dict]` | Raw or cleaned job posting records |
| `fetched_count` | `int` | Total postings returned by `fetch_postings` |
| `unique_count` | `int` | Postings remaining after deduplication |
| `relevant_count` | `int` | Postings matching relevance filters after cleaning |
| `retry_count` | `int` | Number of search-broadening retries attempted |
| `analysis` | `dict` | Aggregated salary, skill, and market metrics |
| `final_report` | `dict` | Formatted output brief and rendered artifacts |
| `run_notes` | `Annotated[list[str], operator.add]` | Append-only execution trace notes |
