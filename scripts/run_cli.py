"""Interactive CLI runner demonstrating HITL pause/resume with MemorySaver."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.graph.workflow import build_graph


def main() -> None:
    request_raw = input("Enter job market search request (e.g. 'Engineer, Texas'): ").strip()
    thread_id = str(uuid.uuid4())
    print(f"Thread ID: {thread_id}")

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke({"request_raw": request_raw}, config=config)

    while "__interrupt__" in result:
        interrupt_obj = result["__interrupt__"][0]
        payload = interrupt_obj.value if hasattr(interrupt_obj, "value") else interrupt_obj
        questions = payload.get("questions", []) if isinstance(payload, dict) else [str(payload)]

        print("\nClarification needed:")
        answers: list[str] = []
        for idx, question in enumerate(questions, start=1):
            print(f"  {idx}. {question}")
            answer = input(f"Answer {idx}: ").strip()
            answers.append(answer)

        result = app.invoke(Command(resume=answers), config=config)

    print(
        f"\nCompleted search for role={result.get('role')!r}, "
        f"location={result.get('location')!r}, "
        f"work_mode={result.get('work_mode')!r}, "
        f"seniority={result.get('seniority')!r}, "
        f"currency={result.get('currency')!r}, "
        f"clarification_round={result.get('clarification_round', 0)}"
    )

    final_report = result.get("final_report") or {}
    top_skills = ((result.get("analysis") or {}).get("skills") or {}).get("skills") or []
    if top_skills:
        print("\nTop 10 skills:")
        for idx, item in enumerate(top_skills[:10], start=1):
            print(f"  {idx}. {item['skill']}: {item['count']} ({item['pct']}%)")

    if final_report.get("output_dir"):
        print("\nOutput artifacts:")
        print(f"  dir:      {final_report.get('output_dir')}")
        print(f"  brief.md: {final_report.get('brief_md_path')}")
        print(f"  brief.json: {final_report.get('brief_json_path')}")
        print(f"  postings.json: {final_report.get('postings_json_path')}")

    print("\nRun notes:")
    for note in result.get("run_notes", []):
        print(f"  - {note}")


if __name__ == "__main__":
    main()
