"""Live end-to-end check for cleaning, deduplication, and search broadening."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_max_parallel_batches
from app.graph.workflow import build_graph


def _run_query(request_raw: str, show_details: bool = True) -> None:
    print(f"================ {request_raw} ================")
    graph = build_graph(checkpointer=MemorySaver())
    config = {
        "configurable": {"thread_id": f"check-clean-{uuid.uuid4()}"},
        "max_concurrency": get_max_parallel_batches(),
    }

    round_num = 0
    final_state: dict = {"request_raw": request_raw, "run_notes": []}

    for update in graph.stream({"request_raw": request_raw}, config=config, stream_mode="updates"):
        if "__interrupt__" in update:
            print("Unexpected interrupt:", update["__interrupt__"])
            break
        for node_name, payload in update.items():
            for key, value in payload.items():
                if key == "run_notes":
                    final_state["run_notes"].extend(value)
                else:
                    final_state[key] = value

            if node_name == "plan_search" and show_details:
                plan = payload.get("search_plan", {})
                print(
                    f"Initial plan: location={plan.get('location')!r}, "
                    f"max_days_old={plan.get('max_days_old')}, "
                    f"variants={plan.get('title_variants')}"
                )
            elif node_name == "broaden_search" and show_details:
                plan = payload.get("search_plan", {})
                print(
                    f"Broadened plan (round {payload.get('retry_count')}): "
                    f"location={plan.get('location')!r}, "
                    f"max_days_old={plan.get('max_days_old')}, "
                    f"variants={plan.get('title_variants')}"
                )
            elif node_name == "clean_dedupe":
                round_num += 1
                print(
                    f"Round {round_num} counts: "
                    f"fetched={payload.get('fetched_count')}, "
                    f"unique={payload.get('unique_count')}, "
                    f"relevant={payload.get('relevant_count')}"
                )

    print(
        f"Final: retry_count={final_state.get('retry_count', 0)}, "
        f"data_limited={final_state.get('data_limited', False)}, "
        f"dataset_notes={final_state.get('dataset_notes', [])}"
    )
    if show_details:
        print("\nRun notes:")
        for note in final_state.get("run_notes", []):
            print(f"  - {note}")
    print()


def main() -> None:
    _run_query("Quantum Cryptography Engineer, Pune", show_details=True)
    _run_query("Data Analyst, Bangalore", show_details=False)


if __name__ == "__main__":
    main()
