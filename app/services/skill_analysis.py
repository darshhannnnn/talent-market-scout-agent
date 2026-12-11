"""Batched LLM skill extraction and per-posting canonical skill aggregation."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config import BATCH_SIZE
from app.llm import get_llm
from app.services.skill_aliases import extract_skills_keywords, normalize_skill

_HTML_TAG_RE = re.compile(r"<[^>]+>")

_SKILL_SYSTEM_PROMPT = (
    "You extract technical, analytical, and domain skills from job posting titles and descriptions.\n"
    "Rules:\n"
    "- Extract ONLY skills explicitly mentioned in each posting's title or description.\n"
    "- NEVER invent, infer, or guess skills not present in the provided text.\n"
    "- Return the exact posting_id provided for each item and a list of raw skill names found.\n"
    "- If a posting mentions no clear skills, return an empty skills list for that posting_id."
)


class PostingSkills(BaseModel):
    """Extracted skills for a single job posting."""

    posting_id: str
    skills: list[str] = Field(default_factory=list)


class SkillExtractionBatch(BaseModel):
    """Structured output wrapper for a batch of posting skill extractions."""

    items: list[PostingSkills] = Field(default_factory=list)


def _strip_html(text: str | None, max_chars: int = 1200) -> str:
    if not text:
        return ""
    cleaned = _HTML_TAG_RE.sub(" ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_chars]


def _fallback_batch_skills(postings_batch: list[dict[str, Any]]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for idx, posting in enumerate(postings_batch):
        pid = str(posting.get("id") if posting.get("id") is not None else f"idx-{idx}")
        result[pid] = extract_skills_keywords(posting.get("title"), posting.get("description"))
    return result


def extract_skills_batch(
    postings_batch: list[dict[str, Any]],
) -> tuple[dict[str, set[str]], list[str]]:
    """Extract canonical skills per posting_id via LLM structured output with 1 retry + fallback."""
    if not postings_batch:
        return {}, []

    payload_items: list[dict[str, str]] = []
    valid_ids: set[str] = set()
    for idx, posting in enumerate(postings_batch):
        pid = str(posting.get("id") if posting.get("id") is not None else f"idx-{idx}")
        valid_ids.add(pid)
        payload_items.append(
            {
                "posting_id": pid,
                "title": str(posting.get("title") or ""),
                "description": _strip_html(posting.get("description")),
            }
        )

    messages = [
        SystemMessage(content=_SKILL_SYSTEM_PROMPT),
        HumanMessage(content=json.dumps(payload_items)),
    ]
    notes: list[str] = []

    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            structured_llm = get_llm().with_structured_output(SkillExtractionBatch)
            response = structured_llm.invoke(messages)
            if not isinstance(response, SkillExtractionBatch):
                response = SkillExtractionBatch.model_validate(response)

            extracted: dict[str, set[str]] = {pid: set() for pid in valid_ids}
            for item in response.items:
                if item.posting_id not in valid_ids:
                    continue
                for raw_skill in item.skills:
                    canon = normalize_skill(raw_skill)
                    if canon:
                        extracted[item.posting_id].add(canon)
            return extracted, notes
        except Exception as exc:
            last_exc = exc

    notes.append(
        f"skill_analysis: LLM batch failed after retry ({type(last_exc).__name__}); "
        "used deterministic keyword fallback"
    )
    return _fallback_batch_skills(postings_batch), notes


def analyze_skills(
    postings: list[dict[str, Any]],
    *,
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    """Batch postings (<= BATCH_SIZE) and aggregate canonical skills once per unique posting ID."""
    if not postings:
        return {
            "total_analysed": 0,
            "batches": 0,
            "skills": [],
            "by_skill": {},
            "notes": [],
        }

    eff_batch_size = max(1, int(batch_size))
    batches = [
        postings[i : i + eff_batch_size]
        for i in range(0, len(postings), eff_batch_size)
    ]

    skills_by_posting: dict[str, set[str]] = {}
    unique_posting_order: list[str] = []
    seen_ids: set[str] = set()
    all_notes: list[str] = []

    for idx, posting in enumerate(postings):
        pid = str(posting.get("id") if posting.get("id") is not None else f"idx-{idx}")
        if pid not in seen_ids:
            seen_ids.add(pid)
            unique_posting_order.append(pid)
            skills_by_posting[pid] = set()

    for batch_num, batch in enumerate(batches, start=1):
        batch_extracted, batch_notes = extract_skills_batch(batch)
        for pid, skill_set in batch_extracted.items():
            skills_by_posting.setdefault(pid, set()).update(skill_set)
        for note in batch_notes:
            all_notes.append(f"batch {batch_num}/{len(batches)}: {note}")

    total_analysed = len(unique_posting_order)
    skill_to_ids: dict[str, list[str]] = {}
    for pid in unique_posting_order:
        for skill in sorted(skills_by_posting.get(pid, set())):
            skill_to_ids.setdefault(skill, []).append(pid)

    ranked_skills: list[dict[str, Any]] = []
    by_skill: dict[str, dict[str, Any]] = {}
    for skill, pids in skill_to_ids.items():
        count = len(pids)
        pct = round((count / total_analysed) * 100.0, 2) if total_analysed > 0 else 0.0
        entry = {
            "skill": skill,
            "count": count,
            "pct": pct,
            "posting_ids": pids,
        }
        ranked_skills.append(entry)
        by_skill[skill] = {
            "count": count,
            "pct": pct,
            "posting_ids": pids,
        }

    ranked_skills.sort(key=lambda item: (-item["count"], item["skill"].lower()))
    by_skill_sorted = {item["skill"]: by_skill[item["skill"]] for item in ranked_skills}

    return {
        "total_analysed": total_analysed,
        "batches": len(batches),
        "skills": ranked_skills,
        "by_skill": by_skill_sorted,
        "notes": all_notes,
    }
