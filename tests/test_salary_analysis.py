"""Unit tests for pure-Python salary normalization, plausibility filtering, and quartiles."""

from __future__ import annotations

import statistics

from app.services.salary_analysis import analyze_salaries


def test_salary_annual_hourly_monthly_implausible_predicted_and_missing():
    postings = [
        # 1. Valid annual INR (midpoint of 800k and 1.2M = 1,000,000)
        {"id": "annual-1", "salary_min": 800_000, "salary_max": 1_200_000, "salary_is_predicted": "0"},
        # 2. Single-bound annual INR (600,000)
        {"id": "single-1", "salary_min": 600_000, "salary_max": None, "salary_is_predicted": 0},
        # 3. Hourly INR: 500/hr * 2080 = 1,040,000 (500 * 12 = 6,000 < 100k, so hourly applies)
        {"id": "hourly-1", "salary_min": 500, "salary_max": 500, "salary_is_predicted": False},
        # 4. Monthly INR: 50,000/mo * 12 = 600,000
        {"id": "monthly-1", "salary_min": 50_000, "salary_max": 50_000, "salary_is_predicted": "0"},
        # 5. Implausible tiny number (10 * 2080 = 20,800 < 100,000)
        {"id": "bad-low", "salary_min": 10, "salary_max": 10, "salary_is_predicted": "0"},
        # 6. Implausible huge number (> 50,000,000)
        {"id": "bad-high", "salary_min": 80_000_000, "salary_max": 90_000_000, "salary_is_predicted": "0"},
        # 7. Predicted salary must be excluded
        {"id": "pred-1", "salary_min": 900_000, "salary_max": 1_100_000, "salary_is_predicted": "1"},
        # 8. Missing salary must stay excluded and never become 0
        {"id": "miss-1", "salary_min": None, "salary_max": None, "salary_is_predicted": "0"},
    ]

    res = analyze_salaries(postings, country="in")

    assert res["n_disclosed"] == 4
    assert res["pct_disclosed"] == 50.0  # 4 / 8
    assert res["insufficient_data"] is True  # n_disclosed < 5
    assert res["currency"] == "INR"
    assert res["period"] == "annual"
    assert res["converted_hourly_count"] == 1
    assert res["converted_monthly_count"] == 1
    assert res["excluded_predicted_count"] == 1
    assert res["excluded_predicted_posting_ids"] == ["pred-1"]
    assert res["excluded_implausible_count"] == 2
    assert res["excluded_implausible_posting_ids"] == ["bad-low", "bad-high"]
    assert res["missing_salary_count"] == 1
    assert res["min"] == 600_000.0
    assert res["max"] == 1_040_000.0
    assert res["posting_ids"] == ["annual-1", "single-1", "hourly-1", "monthly-1"]


def test_salary_quartiles_on_known_list_and_sufficient_sample():
    known = [50_000, 60_000, 70_000, 80_000, 90_000, 100_000]
    postings = [
        {"id": f"u{i}", "salary_min": val, "salary_max": val, "salary_is_predicted": "0"}
        for i, val in enumerate(known)
    ]

    res = analyze_salaries(postings, country="us")
    expected_q = statistics.quantiles(known, n=4, method="inclusive")

    assert res["n_disclosed"] == 6
    assert res["pct_disclosed"] == 100.0
    assert res["insufficient_data"] is False
    assert res["min"] == 50_000
    assert res["max"] == 100_000
    assert res["median"] == 75_000.0
    assert res["q1"] == round(expected_q[0], 2)
    assert res["q3"] == round(expected_q[2], 2)


def test_salary_currency_conversion_and_unknown_currency_note():
    postings = [
        {"id": f"c{i}", "salary_min": 840_000, "salary_max": 840_000, "salary_is_predicted": "0"}
        for i in range(5)
    ]

    converted = analyze_salaries(postings, country="in", requested_currency="USD")
    assert converted["currency"] == "USD"
    assert any(
        "rate table" in a.lower() and "currency_rate_as_of" in a.lower() and "inr->usd" in a.lower()
        for a in converted["assumptions"]
    )

    local_only = analyze_salaries(postings, country="in")
    assert local_only["currency"] == "INR"
    assert any("reported in local currency" in a.lower() and "no conversion applied" in a.lower() for a in local_only["assumptions"])

    unknown = analyze_salaries(postings, country="in", requested_currency="XYZ")
    assert unknown["currency"] == "INR"
    assert any("no exchange rate" in a.lower() for a in unknown["assumptions"])
