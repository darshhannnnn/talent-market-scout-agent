"""Pure-Python job posting normalization, deduplication, and relevance filtering."""

from __future__ import annotations

import re
from typing import Any

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
        "remote",
        "hybrid",
        "onsite",
        "on-site",
        "wfh",
        "full",
        "time",
        "part",
        "contract",
        "permanent",
        "job",
        "jobs",
        "role",
        "position",
    }
)


_PHRASE_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bfront[\s-]+end\b", re.IGNORECASE), "frontend"),
    (re.compile(r"\bback[\s-]+end\b", re.IGNORECASE), "backend"),
    (re.compile(r"\bfull[\s-]+stack\b", re.IGNORECASE), "fullstack"),
    (re.compile(r"\bdev[\s-]+ops\b", re.IGNORECASE), "devops"),
)

_TOKEN_SYNONYMS: dict[str, str] = {
    "engineer": "engineer",
    "engineers": "engineer",
    "developer": "engineer",
    "developers": "engineer",
    "programmer": "engineer",
    "programmers": "engineer",
    "swe": "engineer",
    "sde": "engineer",
    "analyst": "analyst",
    "analysts": "analyst",
    "scientist": "scientist",
    "scientists": "scientist",
    "manager": "manager",
    "managers": "manager",
    "director": "director",
    "directors": "director",
    "architect": "architect",
    "architects": "architect",
    "recruiter": "recruiter",
    "recruiters": "recruiter",
    "intern": "intern",
    "interns": "intern",
    "sr": "senior",
    "senior": "senior",
    "jr": "junior",
    "junior": "junior",
}

_ROLE_NOUN_CLASSES: dict[str, str] = {
    "engineer": "engineer",
    "analyst": "analyst",
    "scientist": "scientist",
    "manager": "manager",
    "director": "director",
    "architect": "architect",
    "designer": "designer",
    "recruiter": "recruiter",
    "specialist": "specialist",
    "consultant": "consultant",
    "lead": "lead",
    "administrator": "administrator",
    "coordinator": "coordinator",
    "technician": "technician",
    "executive": "executive",
}

_JOB_FAMILY_EXCLUSIONS: frozenset[str] = frozenset(
    {
        "manager",
        "director",
        "scientist",
        "recruiter",
        "sales",
        "support",
        "intern",
        "architect",
    }
)

_DISCIPLINE_EXCLUSIONS: frozenset[str] = frozenset(
    {
        "mechanical",
        "civil",
        "electrical",
        "chemical",
        "hardware",
        "network",
        "sales",
        "field",
        "manufacturing",
        "process",
        "quality",
        "qa",
    }
)

_SOFTWARE_EXCLUDED_ENG_RE = re.compile(
    r"\b(systems?|solutions?|support)\s+(engineer|developer|programmer|swe|sde)s?\b",
    re.IGNORECASE,
)

_ROLE_MODIFIER_STRIP_RE = re.compile(
    r"\b(senior|sr|junior|jr|lead|staff|principal|mid|remote|hybrid|onsite|on-site|wfh)\b",
    re.IGNORECASE,
)


def _clean_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _extract_display_name(value: Any) -> str | None:
    if isinstance(value, dict):
        return _clean_str(value.get("display_name"))
    return _clean_str(value)


def _clean_salary(value: Any) -> float | int | None:
    """Return numeric salary if present and non-empty; keep missing values as None, never 0."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    try:
        parsed = float(str(value).strip())
        return int(parsed) if parsed.is_integer() else parsed
    except ValueError:
        return None


def _normalize_key_part(value: str | None) -> str:
    if not value:
        return ""
    tokens = re.findall(r"[a-z0-9]+", value.lower())
    return " ".join(tokens)


def _tokenize(text: str) -> set[str]:
    normalized = text.lower()
    for pattern, repl in _PHRASE_REPLACEMENTS:
        normalized = pattern.sub(repl, normalized)
    tokens: set[str] = set()
    for tok in re.findall(r"[a-z0-9]+", normalized):
        if tok in _STOPWORDS:
            continue
        tokens.add(_TOKEN_SYNONYMS.get(tok, tok))
    return tokens


def _completeness_score(posting: dict[str, Any]) -> int:
    fields = (
        "title",
        "company",
        "location",
        "created",
        "salary_min",
        "salary_max",
        "description",
        "redirect_url",
    )
    return sum(1 for f in fields if posting.get(f) is not None)


def normalize_posting(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw or tool-returned posting into a consistent dict with missing-field flags."""
    orig_raw = raw.get("raw") if isinstance(raw.get("raw"), dict) else raw

    raw_id = raw.get("id") if raw.get("id") is not None else orig_raw.get("id")
    posting_id = _clean_str(raw_id)
    title = _clean_str(raw.get("title") if raw.get("title") is not None else orig_raw.get("title"))
    company = _extract_display_name(
        raw.get("company") if raw.get("company") is not None else orig_raw.get("company")
    )
    location = _extract_display_name(
        raw.get("location") if raw.get("location") is not None else orig_raw.get("location")
    )
    created = _clean_str(
        raw.get("created") if raw.get("created") is not None else orig_raw.get("created")
    )
    salary_min = _clean_salary(
        raw.get("salary_min") if "salary_min" in raw else orig_raw.get("salary_min")
    )
    salary_max = _clean_salary(
        raw.get("salary_max") if "salary_max" in raw else orig_raw.get("salary_max")
    )
    salary_is_predicted = (
        raw.get("salary_is_predicted")
        if "salary_is_predicted" in raw
        else orig_raw.get("salary_is_predicted")
    )
    description = _clean_str(
        raw.get("description") if raw.get("description") is not None else orig_raw.get("description")
    )
    redirect_url = _clean_str(
        raw.get("redirect_url") if raw.get("redirect_url") is not None else orig_raw.get("redirect_url")
    )

    missing_title = title is None
    missing_company = company is None
    missing_date = created is None
    missing_salary = salary_min is None and salary_max is None
    missing_description = description is None

    missing_flags = [
        flag
        for flag, is_missing in (
            ("missing_title", missing_title),
            ("missing_company", missing_company),
            ("missing_date", missing_date),
            ("missing_salary", missing_salary),
            ("missing_description", missing_description),
        )
        if is_missing
    ]

    return {
        "id": posting_id,
        "title": title,
        "company": company,
        "location": location,
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": salary_is_predicted,
        "created": created,
        "description": description,
        "redirect_url": redirect_url,
        "missing_title": missing_title,
        "missing_company": missing_company,
        "missing_date": missing_date,
        "missing_flags": missing_flags,
        "raw": orig_raw,
    }


def dedupe(postings: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate postings by Adzuna id and normalized (title, company, location).

    Keeps the most complete record, breaking ties by earliest created date or earliest list order.
    Returns (unique_postings, duplicates_removed).
    """
    unique: list[dict[str, Any]] = []
    by_id: dict[str, int] = {}
    by_sig: dict[tuple[str, str, str], int] = {}
    duplicates_removed = 0

    for posting in postings:
        pid = _clean_str(posting.get("id"))
        norm_title = _normalize_key_part(posting.get("title"))
        norm_company = _normalize_key_part(posting.get("company"))
        norm_location = _normalize_key_part(posting.get("location"))
        sig: tuple[str, str, str] | None = (
            (norm_title, norm_company, norm_location) if norm_title else None
        )

        match_idx: int | None = None
        if pid and pid in by_id:
            match_idx = by_id[pid]
        elif sig and sig in by_sig:
            match_idx = by_sig[sig]

        if match_idx is None:
            idx = len(unique)
            unique.append(posting)
            if pid:
                by_id[pid] = idx
            if sig:
                by_sig[sig] = idx
            continue

        duplicates_removed += 1
        existing = unique[match_idx]
        new_score = _completeness_score(posting)
        old_score = _completeness_score(existing)

        replace = False
        if new_score > old_score:
            replace = True
        elif new_score == old_score:
            new_date = posting.get("created")
            old_date = existing.get("created")
            if new_date and old_date and new_date < old_date:
                replace = True

        if replace:
            unique[match_idx] = posting
            if pid:
                by_id[pid] = match_idx
            if sig:
                by_sig[sig] = match_idx

    return unique, duplicates_removed


def _is_software_dev_role(role: str | None) -> bool:
    if not role or not role.strip():
        return False
    base = re.sub(r"\s+", " ", _ROLE_MODIFIER_STRIP_RE.sub(" ", role.lower())).strip()
    return base in {"software engineer", "software developer", "software"}


def is_relevant(
    posting: dict[str, Any],
    title_variants: list[str],
    role: str | None,
) -> bool:
    """Return True if posting title matches searched role class without excluded families/disciplines.

    Rule:
    1. Postings with a missing or empty title are always irrelevant (False).
    2. Normalize multi-word qualifiers (front-end/front end -> frontend, back-end -> backend,
       full stack/full-stack -> fullstack, dev-ops -> devops) and single-token synonyms
       (engineer/developer/programmer/swe/sde -> engineer, sr -> senior, jr -> junior).
    3. Reject titles containing an excluded non-searched engineering/functional discipline
       (mechanical, civil, electrical, chemical, hardware, network, sales, field, manufacturing,
       process, quality/qa), plus systems/solutions/support engineer or devops when searching for
       'software engineer' or 'software developer'.
    4. Extract the searched role-noun class from `role` (or `title_variants` if `role` has none).
       When a role-noun class is found:
       - Keep the posting only if its normalized title contains a role-noun in the same class, AND
       - None of its non-role tokens match the job-family exclusion list
         (manager, director, scientist, recruiter, sales, support, intern, architect),
         except when explicitly present in the searched role/variants.
       Qualifiers such as seniority, language, framework, or location never cause rejection.
    5. Fallback for custom titles without a known role-noun class: enforce exclusions above
       and require normalized token overlap against `role` or `title_variants`.
    """
    title = _clean_str(posting.get("title"))
    if not title:
        return False

    title_tokens = _tokenize(title)
    if not title_tokens:
        return False

    targets = [t.strip() for t in ([role or ""] + list(title_variants or [])) if t and t.strip()]
    if not targets:
        return False

    role_tokens = _tokenize(role) if role and role.strip() else set()
    searched_all_tokens: set[str] = set()
    for target in targets:
        searched_all_tokens.update(_tokenize(target))

    allowed_search_tokens = set(role_tokens) if role_tokens else set(searched_all_tokens)
    if "quality" in allowed_search_tokens or "qa" in allowed_search_tokens:
        allowed_search_tokens.update({"quality", "qa"})

    active_discipline_exclusions = _DISCIPLINE_EXCLUSIONS - allowed_search_tokens

    searched_role_classes = {
        _ROLE_NOUN_CLASSES[t] for t in role_tokens if t in _ROLE_NOUN_CLASSES
    }
    if not searched_role_classes:
        searched_role_classes = {
            _ROLE_NOUN_CLASSES[t] for t in searched_all_tokens if t in _ROLE_NOUN_CLASSES
        }

    active_family_exclusions = _JOB_FAMILY_EXCLUSIONS - searched_all_tokens

    if _is_software_dev_role(role):
        if "devops" in title_tokens or _SOFTWARE_EXCLUDED_ENG_RE.search(title):
            return False

    if searched_role_classes:
        matching_role_tokens = {
            tok
            for tok in title_tokens
            if _ROLE_NOUN_CLASSES.get(tok) in searched_role_classes
        }
        if not matching_role_tokens:
            return False
        non_role_tokens = title_tokens - matching_role_tokens
        if non_role_tokens & (active_family_exclusions | active_discipline_exclusions):
            return False
        return True

    if title_tokens & (active_family_exclusions | active_discipline_exclusions):
        return False

    for target in targets:
        target_tokens = _tokenize(target)
        if not target_tokens:
            continue
        common_count = len(title_tokens & target_tokens)
        n = len(target_tokens)
        if n == 1 and common_count == 1:
            return True
        if n == 2 and common_count == 2:
            return True
        if n >= 3 and common_count >= 2 and (common_count / n) >= 0.6:
            return True

    return False


def filter_title_variants(
    variants: list[str],
    role: str | None,
) -> tuple[list[str], list[str]]:
    """Filter candidate search variants against role relevance, returning (kept, dropped)."""
    kept: list[str] = []
    dropped: list[str] = []
    seen_lower: set[str] = set()
    role_variants = [role.strip()] if role and role.strip() else []

    for variant in variants:
        cleaned = (variant or "").strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen_lower:
            continue
        seen_lower.add(key)

        if not role_variants or is_relevant({"title": cleaned}, role_variants, role):
            kept.append(cleaned)
        else:
            dropped.append(cleaned)

    return kept, dropped


def clean_postings(
    raw_postings: list[dict[str, Any]],
    plan: dict[str, Any],
    role: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Normalize, deduplicate, and relevance-filter raw postings, returning (relevant, stats)."""
    normalized = [normalize_posting(rec) for rec in raw_postings]
    missing_title = sum(1 for p in normalized if p["missing_title"])
    missing_company = sum(1 for p in normalized if p["missing_company"])
    missing_date = sum(1 for p in normalized if p["missing_date"])

    unique_postings, duplicates_removed = dedupe(normalized)

    title_variants = list((plan or {}).get("title_variants") or [])
    effective_role = role if role is not None else (plan or {}).get("role")
    relevant_postings = [
        p for p in unique_postings if is_relevant(p, title_variants, effective_role)
    ]
    irrelevant_removed = len(unique_postings) - len(relevant_postings)

    stats = {
        "fetched_count": len(normalized),
        "unique_count": len(unique_postings),
        "relevant_count": len(relevant_postings),
        "duplicates_removed": duplicates_removed,
        "irrelevant_removed": irrelevant_removed,
        "missing_title": missing_title,
        "missing_company": missing_company,
        "missing_date": missing_date,
    }
    return relevant_postings, stats


def sample_rejected_titles(
    raw_postings: list[dict[str, Any]],
    plan: dict[str, Any],
    role: str | None = None,
    *,
    limit: int = 10,
    require_role_overlap: bool = False,
) -> list[str]:
    """Return up to `limit` sample titles rejected by is_relevant (for auditability)."""
    normalized = [normalize_posting(rec) for rec in raw_postings]
    unique_postings, _ = dedupe(normalized)
    title_variants = list((plan or {}).get("title_variants") or [])
    effective_role = role if role is not None else (plan or {}).get("role")
    role_tokens = _tokenize(effective_role or "")

    rejected: list[str] = []
    for posting in unique_postings:
        if not is_relevant(posting, title_variants, effective_role):
            title = posting.get("title")
            if require_role_overlap:
                if not title or not role_tokens or not (_tokenize(title) & role_tokens):
                    continue
            rejected.append(title or "[missing title]")
            if len(rejected) >= limit:
                break
    return rejected
