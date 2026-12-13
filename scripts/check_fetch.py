"""Live end-to-end verification script for SearchPlan + LLM tool-calling Adzuna fetch."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_max_parallel_batches
from app.graph.workflow import build_graph

_VARIANT_STAT_RE = re.compile(
    r"^fetch_postings variant stats:\s*variant=(.+?),\s*pages=(\d+),\s*returned=(\d+),\s*total_available=(\d+)$"
)


def main() -> None:
    graph = build_graph(checkpointer=MemorySaver())
    config = {
        "configurable": {"thread_id": "check-fetch-bangalore"},
        "max_concurrency": get_max_parallel_batches(),
    }
    result = graph.invoke({"request_raw": "Data Analyst, Bangalore"}, config=config)

    print("=== SearchPlan ===")
    print(json.dumps(result.get("search_plan", {}), indent=2))

    print("\n=== Tool Calls Made ===")
    tool_notes = [
        note
        for note in result.get("run_notes", [])
        if "fetch_postings" in note and "variant stats:" not in note
    ]
    for note in tool_notes:
        print(f"- {note}")

    print("\n=== Per-Variant Summary ===")
    print(f"{'Variant':<34} | {'Pages':>5} | {'Returned':>8} | {'Total Available':>15}")
    print("-" * 71)
    for note in result.get("run_notes", []):
        match = _VARIANT_STAT_RE.match(note)
        if match:
            variant_name = ast.literal_eval(match.group(1))
            pages = int(match.group(2))
            returned = int(match.group(3))
            total_avail = int(match.group(4))
            print(f"{variant_name:<34} | {pages:>5} | {returned:>8} | {total_avail:>15}")

    postings = result.get("postings", [])
    print(f"\n=== Total Fetched: {len(postings)} ===")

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
