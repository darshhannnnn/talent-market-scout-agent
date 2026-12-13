"""Live end-to-end verification script for demand, salary, and batched skill analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_max_parallel_batches
from app.graph.workflow import build_graph


def main() -> None:
    graph = build_graph(checkpointer=MemorySaver())
    config = {
        "configurable": {"thread_id": "check-analysis-bangalore"},
        "max_concurrency": get_max_parallel_batches(),
    }
    result = graph.invoke({"request_raw": "Data Analyst, Bangalore"}, config=config)

    analysis = result.get("analysis") or {}
    demand = analysis.get("demand") or {}
    recency = demand.get("recency") or {}
    comp = analysis.get("compensation") or {}
    skills = analysis.get("skills") or {}

    print(f"=== Relevant Count: {demand.get('relevant_count', 0)} ===")

    print("\n=== Recency Buckets ===")
    print(
        f"within_7_days={recency.get('within_7_days')} | "
        f"within_14_days={recency.get('within_14_days')} | "
        f"within_30_days={recency.get('within_30_days')} | "
        f"median_age_days={recency.get('median_age_days')} | "
        f"missing_date_count={recency.get('missing_date_count')}"
    )

    print("\n=== Top 5 Employers ===")
    for idx, emp in enumerate(demand.get("top_employers", [])[:5], start=1):
        print(f"{idx}. {emp['employer']} ({emp['count']} postings)")

    print("\n=== Compensation ===")
    comp_display = {k: v for k, v in comp.items() if not k.endswith("_ids")}
    print(json.dumps(comp_display, indent=2))

    print("\n=== Top 10 Skills ===")
    for idx, item in enumerate(skills.get("skills", [])[:10], start=1):
        print(f"{idx}. {item['skill']}: {item['count']} ({item['pct']}%)")

    print(f"\n=== Batches: {analysis.get('batches', 0)} ===")

    print("\n=== Sample Rejected Titles ===")
    rejected_notes = [n for n in result.get("run_notes", []) if "rejected samples" in n]
    for note in rejected_notes:
        print(f"- {note}")

    print("\n=== Assumptions ===")
    for item in analysis.get("assumptions", []):
        print(f"- {item}")


if __name__ == "__main__":
    main()
