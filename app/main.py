"""Unified CLI entry point for Talent Market Scout."""

from __future__ import annotations

import sys
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.config import ConfigError
from app.graph.workflow import build_graph


def run_scout(request_raw: str | None = None) -> int:
    """Execute one Talent Market Scout session (interactive or one-shot) and return exit code."""
    try:
        query = (
            request_raw.strip()
            if request_raw is not None
            else input("Enter job market search request (e.g. 'Engineer, Texas'): ").strip()
        )
        if not query:
            print("Error: search request must not be empty.", file=sys.stderr)
            return 1

        thread_id = str(uuid.uuid4())
        print(f"Thread ID: {thread_id}")

        app = build_graph(checkpointer=MemorySaver())
        config = {"configurable": {"thread_id": thread_id}}
        result = app.invoke({"request_raw": query}, config=config)

        while "__interrupt__" in result:
            interrupt_obj = result["__interrupt__"][0]
            payload = interrupt_obj.value if hasattr(interrupt_obj, "value") else interrupt_obj
            questions = (
                payload.get("questions", []) if isinstance(payload, dict) else [str(payload)]
            )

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

        top_skills = ((result.get("analysis") or {}).get("skills") or {}).get("skills") or []
        if top_skills:
            print("\nTop 10 skills:")
            for idx, item in enumerate(top_skills[:10], start=1):
                print(f"  {idx}. {item['skill']}: {item['count']} ({item['pct']}%)")

        final_report = result.get("final_report") or {}
        if final_report.get("output_dir"):
            print("\nOutput artifacts:")
            print(f"  dir:      {final_report.get('output_dir')}")
            print(f"  brief.md: {final_report.get('brief_md_path')}")
            print(f"  brief.json: {final_report.get('brief_json_path')}")
            print(f"  postings.json: {final_report.get('postings_json_path')}")

        print("\nRun notes:")
        for note in result.get("run_notes", []):
            print(f"  - {note}")
        return 0
    except KeyboardInterrupt:
        print("\nAborted by user.", file=sys.stderr)
        return 130
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Fatal error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run Talent Market Scout."""
    args = sys.argv[1:] if argv is None else argv
    request_raw = " ".join(args).strip() if args else None
    return run_scout(request_raw)


if __name__ == "__main__":
    raise SystemExit(main())
