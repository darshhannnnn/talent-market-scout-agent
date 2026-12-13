"""Batched hybrid skill extraction (LLM + deterministic keyword union) and aggregation."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config import BATCH_SIZE
from app.llm import get_llm
from app.services.skill_aliases import extract_skills_keywords, is_generic_skill, normalize_skill

_HTML_TAG_RE = re.compile(r"<[^>]+>")

_SKILL_SYSTEM_PROMPT = (
    "You extract ONLY concrete, actionable candidate skills from job posting titles and truncated descriptions.\n"
    "Include:\n"
    "- Programming languages (e.g., Python, SQL, R, Java, JavaScript)\n"
    "- Tools, databases, BI platforms, and cloud platforms (e.g., Excel, Power BI, Tableau, PostgreSQL, Snowflake, AWS)\n"
    "- Libraries and frameworks (e.g., Pandas, NumPy, Scikit-learn, PyTorch, dbt, Airflow)\n"
    "- Specific technical methods or certifications (e.g., A/B Testing, ETL, Statistical Modeling, AWS Certified)\n"
    "Exclude:\n"
    "- Job functions, role titles, and generic domain umbrellas such as 'Analytics', 'Data Science', 'AI', "
    "'Reporting', 'Business Intelligence', 'Business Analysis', 'Application Development', or 'Data Quality' "
    "unless a specific named tool or method is explicitly stated.\n"
    "Rules:\n"
    "- Extract ONLY skills explicitly present in the posting title or description; NEVER invent or guess.\n"
    "- Return the exact posting_id provided for each item and a list of raw skill names found."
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





def extract_skills_batch(
    postings_batch: list[dict[str, Any]],
) -> tuple[dict[str, set[str]], list[str]]:
    """Extract canonical concrete skills per posting via union of LLM and deterministic matching."""
    if not postings_batch:
        return {}, []

    payload_items: list[dict[str, str]] = []
    valid_ids: list[str] = []
    seen_ids: set[str] = set()
    clean_rows: list[tuple[str, str, str]] = []
    for idx, posting in enumerate(postings_batch):
        pid = str(posting.get("id") if posting.get("id") is not None else f"idx-{idx}")
        if pid not in seen_ids:
            seen_ids.add(pid)
            valid_ids.append(pid)
        title = str(posting.get("title") or "")
        raw_obj = posting.get("raw") if isinstance(posting.get("raw"), dict) else {}
        desc_raw = posting.get("description") or raw_obj.get("description")
        desc_clean = _strip_html(desc_raw)
        clean_rows.append((pid, title, desc_clean))
        payload_items.append(
            {
                "posting_id": pid,
                "title": title,
                "description": desc_clean,
            }
        )

    messages = [
        SystemMessage(content=_SKILL_SYSTEM_PROMPT),
        HumanMessage(content=json.dumps(payload_items)),
    ]
    notes: list[str] = []
    valid_id_set = set(valid_ids)

    response: SkillExtractionBatch | None = None
    last_exc: Exception | None = None
    for _attempt in range(2):
        try:
            structured_llm = get_llm().with_structured_output(SkillExtractionBatch)
            raw_resp = structured_llm.invoke(messages)
            response = (
                raw_resp
                if isinstance(raw_resp, SkillExtractionBatch)
                else SkillExtractionBatch.model_validate(raw_resp)
            )
            break
        except Exception as exc:
            last_exc = exc

    keyword_matches: dict[str, set[str]] = {
        pid: set() for pid in valid_ids
    }
    for pid, title, desc_clean in clean_rows:
        keyword_matches[pid].update(extract_skills_keywords(title, desc_clean))

    if response is None:
        notes.append(
            f"skill_analysis: LLM batch failed after retry ({type(last_exc).__name__}); "
            "used deterministic keyword fallback"
        )
        return keyword_matches, notes

    extracted: dict[str, set[str]] = {
        pid: set(keyword_matches[pid]) for pid in valid_id_set
    }
    for item in response.items:
        if item.posting_id not in valid_id_set:
            continue
        for raw_skill in item.skills:
            canon = normalize_skill(raw_skill)
            if canon and not is_generic_skill(canon):
                extracted[item.posting_id].add(canon)
    return extracted, notes


def split_postings_into_batches(
    postings: list[dict[str, Any]],
    *,
    batch_size: int | None = None,
) -> list[list[dict[str, Any]]]:
    """Chunk postings into batches of at most BATCH_SIZE preserving order."""
    eff_batch_size = max(1, int(batch_size if batch_size is not None else BATCH_SIZE))
    return [postings[i : i + eff_batch_size] for i in range(0, len(postings), eff_batch_size)]


def aggregate_skill_results(
    postings: list[dict[str, Any]],
    skills_by_posting: dict[str, set[str]],
    *,
    batches_count: int,
    batch_notes: list[str] | None = None,
) -> dict[str, Any]:
    """Aggregate canonical skill sets once per unique posting ID cleanly."""
    if not postings:
        return {
            "total_analysed": 0,
            "batches": 0,
            "short_descriptions_count": 0,
            "short_descriptions_pct": 0.0,
            "avg_description_chars": 0,
            "skills": [],
            "by_skill": {},
            "notes": [],
        }

    unique_posting_order: list[str] = []
    seen_ids: set[str] = set()
    short_desc_count = 0
    total_desc_chars = 0

    for idx, posting in enumerate(postings):
        pid = str(posting.get("id") if posting.get("id") is not None else f"idx-{idx}")
        if pid not in seen_ids:
            seen_ids.add(pid)
            unique_posting_order.append(pid)
            raw_obj = posting.get("raw") if isinstance(posting.get("raw"), dict) else {}
            desc_text = _strip_html(
                posting.get("description") or raw_obj.get("description"),
                max_chars=10_000,
            )
            total_desc_chars += len(desc_text)
            if len(desc_text) < 300:
                short_desc_count += 1

    total_analysed = len(unique_posting_order)
    short_desc_pct = (
        round((short_desc_count / total_analysed) * 100.0, 1)
        if total_analysed > 0
        else 0.0
    )
    avg_desc_chars = round(total_desc_chars / total_analysed) if total_analysed > 0 else 0

    all_notes = list(batch_notes or [])
    all_notes.append(
        f"Adzuna descriptions are truncated snippets (about {avg_desc_chars} characters on average); "
        "skill frequencies are a lower bound."
    )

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
        "batches": batches_count,
        "short_descriptions_count": short_desc_count,
        "short_descriptions_pct": short_desc_pct,
        "avg_description_chars": avg_desc_chars,
        "skills": ranked_skills,
        "by_skill": by_skill_sorted,
        "notes": all_notes,
    }


def merge_batch_skill_results(
    postings: list[dict[str, Any]],
    batch_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically reduce parallel extract_batch outputs into unified skill statistics."""
    sorted_batches = sorted(batch_results, key=lambda item: int(item.get("batch_index", 0)))
    total_batches = len(sorted_batches)
    skills_by_posting: dict[str, set[str]] = {}
    all_notes: list[str] = []

    for seq_idx, batch_item in enumerate(sorted_batches, start=1):
        for row in batch_item.get("postings") or []:
            pid = str(row.get("posting_id") or "")
            if not pid:
                continue
            skill_set = skills_by_posting.setdefault(pid, set())
            for raw_skill in row.get("skills") or []:
                canon = normalize_skill(str(raw_skill))
                if canon and not is_generic_skill(canon):
                    skill_set.add(canon)
        for note in batch_item.get("notes") or []:
            all_notes.append(f"batch {seq_idx}/{total_batches}: {note}")

    return aggregate_skill_results(
        postings,
        skills_by_posting,
        batches_count=total_batches,
        batch_notes=all_notes,
    )


def analyze_skills(
    postings: list[dict[str, Any]],
    *,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Batch postings (<= BATCH_SIZE) and aggregate canonical concrete skills once per posting ID."""
    if not postings:
        return aggregate_skill_results([], {}, batches_count=0)

    batches = split_postings_into_batches(postings, batch_size=batch_size)
    skills_by_posting: dict[str, set[str]] = {}
    all_notes: list[str] = []

    for batch_num, batch in enumerate(batches, start=1):
        batch_extracted, batch_notes = extract_skills_batch(batch)
        for pid, skill_set in batch_extracted.items():
            skills_by_posting.setdefault(pid, set()).update(skill_set)
        for note in batch_notes:
            all_notes.append(f"batch {batch_num}/{len(batches)}: {note}")

    return aggregate_skill_results(
        postings,
        skills_by_posting,
        batches_count=len(batches),
        batch_notes=all_notes,
    )
