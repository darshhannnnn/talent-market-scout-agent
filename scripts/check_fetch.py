"""Live end-to-end verification script for SearchPlan + LLM tool-calling Adzuna fetch."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.graph.workflow import build_graph


def main() -> None:
    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "check-fetch-bangalore"}}
    result = graph.invoke({"request_raw": "Data Analyst, Bangalore"}, config=config)

    print("=== SearchPlan ===")
    print(json.dumps(result.get("search_plan", {}), indent=2))

    print("\n=== Tool Calls Made ===")
    tool_notes = [
        note
        for note in result.get("run_notes", [])
        if "fetch_postings" in note
    ]
    for note in tool_notes:
        print(f"- {note}")

    postings = result.get("postings", [])
    print(f"\n=== Postings Fetched: {len(postings)} ===")

    print("\n=== 3 Sample Postings ===")
    for idx, posting in enumerate(postings[:3], start=1):
        sal_min = posting.get("salary_min")
        sal_max = posting.get("salary_max")
        salary_str = f"{sal_min} - {sal_max}" if (sal_min is not None or sal_max is not None) else "Not specified"
        print(
            f"{idx}. title={posting.get('title')!r} | "
            f"company={posting.get('company')!r} | "
            f"salary={salary_str} | "
            f"redirect_url={posting.get('redirect_url')!r}"
        )


if __name__ == "__main__":
    main()
