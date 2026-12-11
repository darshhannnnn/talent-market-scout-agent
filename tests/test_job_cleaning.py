"""Unit tests for pure-Python job normalization, deduplication, and relevance filtering."""

from __future__ import annotations

from app.services.job_cleaning import clean_postings, dedupe, is_relevant, normalize_posting


def test_normalize_posting_handles_missing_fields_and_preserves_raw():
    raw_record = {
        "id": "999",
        "title": None,
        "company": None,
        "location": {"display_name": "Pune"},
        "created": None,
        "salary_min": None,
        "salary_max": None,
        "description": None,
        "custom_extra": "preserve-me",
    }

    norm = normalize_posting(raw_record)

    assert norm["id"] == "999"
    assert norm["title"] is None
    assert norm["company"] is None
    assert norm["location"] == "Pune"
    assert norm["created"] is None
    assert norm["salary_min"] is None  # Never 0
    assert norm["salary_max"] is None
    assert norm["missing_title"] is True
    assert norm["missing_company"] is True
    assert norm["missing_date"] is True
    assert "missing_title" in norm["missing_flags"]
    assert "missing_company" in norm["missing_flags"]
    assert "missing_date" in norm["missing_flags"]
    assert "missing_salary" in norm["missing_flags"]
    assert norm["raw"] is raw_record
    assert norm["raw"]["custom_extra"] == "preserve-me"


def test_dedupe_by_id_keeps_most_complete_and_preserves_raw():
    p1 = normalize_posting(
        {
            "id": "101",
            "title": "Data Analyst",
            "company": None,
            "location": "Bangalore",
            "created": "2026-12-05T10:00:00Z",
        }
    )
    p2 = normalize_posting(
        {
            "id": "101",
            "title": "Data Analyst",
            "company": {"display_name": "Acme"},
            "location": "Bangalore",
            "created": "2026-12-06T10:00:00Z",
            "salary_min": 900000,
            "description": "SQL and Python",
        }
    )

    unique, removed = dedupe([p1, p2])

    assert removed == 1
    assert len(unique) == 1
    assert unique[0]["company"] == "Acme"
    assert unique[0]["salary_min"] == 900000


def test_dedupe_by_normalized_title_company_location():
    p1 = normalize_posting(
        {
            "id": "1",
            "title": "Data Analyst",
            "company": {"display_name": "Beta Corp"},
            "location": {"display_name": "Pune, India"},
            "created": "2026-12-01T09:00:00Z",
        }
    )
    p2 = normalize_posting(
        {
            "id": "2",
            "title": "  data   analyst ",
            "company": {"display_name": "beta  corp"},
            "location": {"display_name": "Pune India"},
            "created": "2026-12-03T09:00:00Z",
        }
    )

    unique, removed = dedupe([p1, p2])

    assert removed == 1
    assert len(unique) == 1
    assert unique[0]["id"] == "1"


def test_is_relevant_filters_irrelevant_and_missing_titles():
    variants = ["Data Analyst", "BI Analyst"]
    role = "Data Analyst"

    assert is_relevant({"title": "Senior Data Analyst (Remote)"}, variants, role) is True
    assert is_relevant({"title": "BI Analyst - SQL"}, variants, role) is True
    assert is_relevant({"title": "HR Generalist"}, variants, role) is False
    assert is_relevant({"title": "Financial Analyst"}, variants, role) is False
    assert is_relevant({"title": None}, variants, role) is False
    assert is_relevant({"title": "   "}, variants, role) is False


def test_core_noun_with_qualifier_kept_when_matching_variant_and_partial_overlaps_audited():
    """Titles with core noun ('Analyst') + qualifier matching a variant token are kept; partial overlaps audited."""
    from app.services.job_cleaning import sample_rejected_titles

    variants = ["Data Analyst", "Junior Data Analyst", "Business Data Analyst", "SQL Analyst"]
    role = "Data Analyst"

    # Core noun 'Analyst' + qualifier matching title-variant tokens -> KEPT
    assert is_relevant({"title": "Senior Business Analyst"}, variants, role) is True
    assert is_relevant({"title": "Junior SQL Analyst"}, variants, role) is True
    assert is_relevant({"title": "Data Visualization Analyst"}, variants, role) is True

    # Partial overlap ('Analyst' alone without matching qualifier) -> REJECTED & surfaced in audit
    raw_batch = [
        {"id": "1", "title": "Data Analyst", "company": "A", "location": "Bangalore"},
        {"id": "2", "title": "Senior Analyst", "company": "B", "location": "Bangalore"},
        {"id": "3", "title": "Financial Analyst", "company": "C", "location": "Bangalore"},
        {"id": "4", "title": "HR Manager", "company": "D", "location": "Bangalore"},
    ]
    partial = sample_rejected_titles(
        raw_batch,
        {"title_variants": variants},
        role=role,
        limit=15,
        require_role_overlap=True,
    )
    assert partial == ["Senior Analyst", "Financial Analyst"]
    assert "HR Manager" not in partial


def test_clean_postings_returns_exact_stats_and_relevant_records():
    raw_batch = [
        {
            "id": "1",
            "title": "Data Analyst",
            "company": {"display_name": "Alpha"},
            "location": {"display_name": "Pune"},
            "created": "2026-12-01T00:00:00Z",
            "salary_min": 700000,
        },
        # Duplicate by ID
        {
            "id": "1",
            "title": "Data Analyst",
            "company": {"display_name": "Alpha"},
            "location": {"display_name": "Pune"},
        },
        # Duplicate by title+company+location
        {
            "id": "2",
            "title": "Data Analyst",
            "company": {"display_name": "Alpha"},
            "location": {"display_name": "Pune"},
        },
        # Irrelevant posting (missing company and date too)
        {
            "id": "3",
            "title": "Sales Executive",
            "company": None,
            "location": {"display_name": "Pune"},
            "created": None,
        },
        # Missing title -> irrelevant
        {
            "id": "4",
            "title": None,
            "company": {"display_name": "Gamma"},
            "location": {"display_name": "Pune"},
            "created": "2026-12-02T00:00:00Z",
        },
    ]

    relevant, stats = clean_postings(
        raw_batch,
        {"title_variants": ["Data Analyst", "BI Analyst", "SQL Analyst"]},
        role="Data Analyst",
    )

    assert len(relevant) == 1
    assert relevant[0]["id"] == "1"
    assert relevant[0]["raw"]["id"] == "1"
    assert stats == {
        "fetched_count": 5,
        "unique_count": 3,
        "relevant_count": 1,
        "duplicates_removed": 2,
        "irrelevant_removed": 2,
        "missing_title": 1,
        "missing_company": 1,
        "missing_date": 3,
    }
