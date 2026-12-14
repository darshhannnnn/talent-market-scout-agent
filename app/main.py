"""Unified CLI entry point for Talent Market Scout."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any, Iterator

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.config import ConfigError, get_max_parallel_batches, is_memory_enabled
from app.graph.workflow import build_graph
from app.memory import (
    DEFAULT_USER_ID,
    forget_preferences,
    get_store,
    load_preferences_from_store,
)


def extract_interrupt_payload(update: dict[str, Any]) -> dict[str, Any]:
    """Extract structured interrupt payload (clarification or plan_approval) from __interrupt__."""
    interrupt_obj = update["__interrupt__"][0]
    payload = interrupt_obj.value if hasattr(interrupt_obj, "value") else interrupt_obj
    if isinstance(payload, dict):
        out = dict(payload)
        if "kind" not in out:
            out["kind"] = "plan_approval" if "plan" in out else "clarification"
        return out
    return {"kind": "clarification", "questions": [str(payload)]}


def extract_interrupt_questions(update: dict[str, Any]) -> list[str]:
    """Extract ordered clarification question strings from a LangGraph __interrupt__ update."""
    payload = extract_interrupt_payload(update)
    return [str(q) for q in payload.get("questions", [])]


def stream_graph_pass(
    graph: Any,
    payload: Any,
    *,
    thread_id: str,
) -> Iterator[tuple[str, Any]]:
    """Stream one start or Command(resume=...) pass on `thread_id`, yielding node and interrupt events."""
    config = {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": get_max_parallel_batches(),
    }
    for update in graph.stream(payload, config=config, stream_mode="updates"):
        for node_name, node_payload in update.items():
            if node_name == "__interrupt__":
                continue
            yield ("node", (node_name, node_payload))
        if "__interrupt__" in update:
            yield ("interrupt", extract_interrupt_payload(update))
            return


def _write_sample_bundle(
    sample_dir: Path,
    *,
    query: str,
    asked_questions: list[str],
    typed_answers: list[str],
    final_state: dict[str, Any],
    transcript_lines: list[str],
    graph_trace: dict[str, Any],
) -> None:
    """Persist reproducible sample artifacts and graph trace to `sample_dir`."""
    if sample_dir.exists():
        for child in list(sample_dir.iterdir()):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    sample_dir.mkdir(parents=True, exist_ok=True)
    final_report = dict(final_state.get("final_report") or {})

    (sample_dir / "input.txt").write_text(f"{query}\n", encoding="utf-8")
    (sample_dir / "questions.json").write_text(
        json.dumps(asked_questions, indent=2), encoding="utf-8"
    )
    (sample_dir / "answers.json").write_text(
        json.dumps(typed_answers, indent=2), encoding="utf-8"
    )

    for key, filename in (
        ("brief_json_path", "brief.json"),
        ("brief_md_path", "brief.md"),
        ("postings_json_path", "postings.json"),
    ):
        src = final_report.get(key)
        dest = sample_dir / filename
        if src and Path(src).exists():
            shutil.copy2(src, dest)
        elif filename == "brief.json":
            dest.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
        elif filename == "postings.json":
            dest.write_text(
                json.dumps(final_state.get("postings") or [], indent=2), encoding="utf-8"
            )
        else:
            dest.write_text("", encoding="utf-8")

    run_notes_lines = ["# Run Notes", ""]
    run_notes_lines.extend(f"- {note}" for note in (final_state.get("run_notes") or []))
    (sample_dir / "run_notes.md").write_text(
        "\n".join(run_notes_lines) + "\n", encoding="utf-8"
    )
    (sample_dir / "transcript.txt").write_text(
        "\n".join(transcript_lines) + "\n", encoding="utf-8"
    )
    (sample_dir / "graph_trace.json").write_text(
        json.dumps(graph_trace, indent=2), encoding="utf-8"
    )


def _prompt_plan_decision(
    plan: dict[str, Any],
    emit: Any,
    transcript_lines: list[str],
) -> dict[str, Any]:
    """Render SearchPlan and prompt the CLI user to approve or edit fields."""
    emit("\nProposed search plan:")
    emit(f"  Country:         {plan.get('country', '')}")
    emit(f"  Location:        {plan.get('location', '')}")
    emit(f"  Title variants:  {', '.join(plan.get('title_variants') or [])}")
    emit(f"  Max days old:    {plan.get('max_days_old', 30)}")
    emit(f"  Target postings: {plan.get('target_postings', 100)}")

    choice_prompt = "Press Enter to approve, or type e to edit: "
    choice = input(choice_prompt).strip()
    transcript_lines.append(f"{choice_prompt}{choice}")
    if choice.lower() != "e":
        return {"action": "approve"}

    decision: dict[str, Any] = {"action": "edit"}

    variants_prompt = "Title variants (comma separated, blank keeps current): "
    variants_raw = input(variants_prompt).strip()
    transcript_lines.append(f"{variants_prompt}{variants_raw}")
    if variants_raw:
        decision["title_variants"] = [part.strip() for part in variants_raw.split(",")]

    loc_prompt = "Location (blank keeps current): "
    loc_raw = input(loc_prompt).strip()
    transcript_lines.append(f"{loc_prompt}{loc_raw}")
    if loc_raw:
        decision["location"] = loc_raw

    days_prompt = "Days old (1-90, blank keeps current): "
    days_raw = input(days_prompt).strip()
    transcript_lines.append(f"{days_prompt}{days_raw}")
    if days_raw:
        try:
            decision["max_days_old"] = int(days_raw)
        except ValueError:
            decision["max_days_old"] = days_raw

    target_prompt = "Target postings (10-200, blank keeps current): "
    target_raw = input(target_prompt).strip()
    transcript_lines.append(f"{target_prompt}{target_raw}")
    if target_raw:
        try:
            decision["target_postings"] = int(target_raw)
        except ValueError:
            decision["target_postings"] = target_raw

    return decision


def run_scout(
    request_raw: str | None = None,
    *,
    save_sample_dir: str | Path | None = None,
    approve_plan: bool = False,
    no_memory: bool = False,
) -> int:
    """Execute one Talent Market Scout session (interactive or one-shot) and return exit code."""
    transcript_lines: list[str] = []

    def _emit(line: str = "") -> None:
        print(line)
        transcript_lines.append(line)

    try:
        if request_raw is not None:
            query = request_raw.strip()
        else:
            prompt_text = "Enter job market search request (e.g. 'Engineer, Texas'): "
            query = input(prompt_text).strip()
            transcript_lines.append(f"{prompt_text}{query}")

        if not query:
            print("Error: search request must not be empty.", file=sys.stderr)
            return 1

        thread_id = str(uuid.uuid4())
        _emit(f"Thread ID: {thread_id}")

        app = build_graph(checkpointer=MemorySaver(), store=get_store())
        config = {
            "configurable": {"thread_id": thread_id},
            "max_concurrency": get_max_parallel_batches(),
        }
        effective_memory = False if no_memory else is_memory_enabled()

        node_order: list[str] = []
        asked_questions: list[str] = []
        typed_answers: list[str] = []
        pause_kinds: list[str] = []
        interrupt_fired = False
        pause_thread_ids: list[str] = []
        resume_thread_ids: list[str] = []
        stream_stats: dict[str, int] = {
            "retry_count": 0,
            "fetched_count": 0,
            "unique_count": 0,
            "relevant_count": 0,
        }

        pending_payload: Any = {
            "request_raw": query,
            "approve_plan": bool(approve_plan),
            "memory_enabled": effective_memory,
        }
        while pending_payload is not None:
            interrupt_payload: dict[str, Any] | None = None
            for ev_kind, ev_data in stream_graph_pass(app, pending_payload, thread_id=thread_id):
                if ev_kind == "node":
                    node_name, node_payload = ev_data
                    node_order.append(node_name)
                    if isinstance(node_payload, dict):
                        for stat_key in stream_stats:
                            if stat_key in node_payload and node_payload[stat_key] is not None:
                                stream_stats[stat_key] = int(node_payload[stat_key])
                elif ev_kind == "interrupt":
                    interrupt_fired = True
                    pause_thread_ids.append(thread_id)
                    interrupt_payload = dict(ev_data)
                    break

            if interrupt_payload is not None:
                interrupt_kind = str(interrupt_payload.get("kind") or "clarification")
                pause_kinds.append(interrupt_kind)
                if interrupt_kind == "plan_approval":
                    decision = _prompt_plan_decision(
                        dict(interrupt_payload.get("plan") or {}),
                        _emit,
                        transcript_lines,
                    )
                    resume_thread_ids.append(thread_id)
                    pending_payload = Command(resume=decision)
                else:
                    interrupted_questions = [str(q) for q in interrupt_payload.get("questions", [])]
                    _emit("\nClarification needed:")
                    round_answers: list[str] = []
                    for idx, question in enumerate(interrupted_questions, start=1):
                        _emit(f"  {idx}. {question}")
                        asked_questions.append(question)
                        ans_prompt = f"Answer {idx}: "
                        answer = input(ans_prompt).strip()
                        transcript_lines.append(f"{ans_prompt}{answer}")
                        round_answers.append(answer)
                        typed_answers.append(answer)

                    resume_thread_ids.append(thread_id)
                    pending_payload = Command(resume=round_answers)
            else:
                pending_payload = None

        snapshot = app.get_state(config)
        result: dict[str, Any] = dict(snapshot.values)

        _emit(
            f"\nCompleted search for role={result.get('role')!r}, "
            f"location={result.get('location')!r}, "
            f"work_mode={result.get('work_mode')!r}, "
            f"seniority={result.get('seniority')!r}, "
            f"currency={result.get('currency')!r}, "
            f"clarification_round={result.get('clarification_round', 0)}"
        )

        top_skills = ((result.get("analysis") or {}).get("skills") or {}).get("skills") or []
        if top_skills:
            _emit("\nTop 10 skills:")
            for idx, item in enumerate(top_skills[:10], start=1):
                _emit(f"  {idx}. {item['skill']}: {item['count']} ({item['pct']}%)")

        final_report = result.get("final_report") or {}
        if final_report.get("output_dir"):
            _emit("\nOutput artifacts:")
            _emit(f"  dir:      {final_report.get('output_dir')}")
            _emit(f"  brief.md: {final_report.get('brief_md_path')}")
            _emit(f"  brief.json: {final_report.get('brief_json_path')}")
            _emit(f"  postings.json: {final_report.get('postings_json_path')}")

        _emit("\nRun notes:")
        for note in result.get("run_notes", []):
            _emit(f"  - {note}")

        if save_sample_dir is not None:
            sample_path = Path(save_sample_dir)
            graph_trace = {
                "node_order": node_order,
                "interrupt_fired": interrupt_fired,
                "interrupt_count": len(pause_kinds),
                "pause_kinds": pause_kinds,
                "thread_id": thread_id,
                "pause_thread_id": pause_thread_ids[0] if pause_thread_ids else None,
                "resume_thread_id": resume_thread_ids[-1] if resume_thread_ids else None,
                "pause_thread_ids": pause_thread_ids,
                "resume_thread_ids": resume_thread_ids,
                "retry_count": stream_stats["retry_count"],
                "fetched_count": stream_stats["fetched_count"],
                "unique_count": stream_stats["unique_count"],
                "relevant_count": stream_stats["relevant_count"],
            }
            _write_sample_bundle(
                sample_path,
                query=query,
                asked_questions=asked_questions,
                typed_answers=typed_answers,
                final_state=result,
                transcript_lines=transcript_lines,
                graph_trace=graph_trace,
            )
            print(f"\nSample bundle saved to: {sample_path}")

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
    parser = argparse.ArgumentParser(
        prog="python -m app.main",
        description="Run the Talent Market Scout agent.",
    )
    parser.add_argument(
        "request",
        nargs="*",
        help="Optional job market search request (runs interactively when omitted).",
    )
    parser.add_argument(
        "--save-sample",
        dest="save_sample",
        default=None,
        help="Directory to save reproducible sample artifacts.",
    )
    parser.add_argument(
        "--approve-plan",
        dest="approve_plan",
        action="store_true",
        default=False,
        help="Pause after search planning so you can approve or edit the search plan.",
    )
    parser.add_argument(
        "--no-memory",
        dest="no_memory",
        action="store_true",
        default=False,
        help="Skip reading and writing remembered preferences for this run.",
    )
    parser.add_argument(
        "--forget-preferences",
        dest="forget_preferences",
        action="store_true",
        default=False,
        help="Delete all remembered preferences from the store and disk snapshot, then exit.",
    )
    parser.add_argument(
        "--show-preferences",
        dest="show_preferences",
        action="store_true",
        default=False,
        help="Print remembered currency and default_country preferences, then exit.",
    )
    parsed = parser.parse_args(argv)
    if parsed.forget_preferences:
        forget_preferences(get_store(), user_id=DEFAULT_USER_ID)
        print("Remembered preferences cleared.")
        return 0
    if parsed.show_preferences:
        prefs = load_preferences_from_store(get_store(), user_id=DEFAULT_USER_ID)
        print(f"currency: {prefs.get('currency') or 'unset'}")
        print(f"default_country: {prefs.get('default_country') or 'unset'}")
        return 0
    request_raw = " ".join(parsed.request).strip() if parsed.request else None
    return run_scout(
        request_raw,
        save_sample_dir=parsed.save_sample,
        approve_plan=parsed.approve_plan,
        no_memory=parsed.no_memory,
    )


if __name__ == "__main__":
    raise SystemExit(main())
