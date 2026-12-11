"""Pure-Python salary normalization, plausibility filtering, and distribution statistics."""

from __future__ import annotations

import statistics
from typing import Any

from app.config import (
    COUNTRY_CURRENCY_MAP,
    CURRENCY_RATE_AS_OF,
    CURRENCY_RATES_TO_USD,
    SALARY_BOUNDS,
)


def _is_predicted_salary(value: Any) -> bool:
    """Interpret Adzuna salary_is_predicted values safely (treating '0' and 0 as False)."""
    if value is None or value is False or value == 0:
        return False
    if isinstance(value, str) and value.strip().lower() in {"", "0", "false", "no"}:
        return False
    return bool(value)


def _posting_midpoint(posting: dict[str, Any]) -> float | None:
    s_min = posting.get("salary_min")
    s_max = posting.get("salary_max")
    has_min = isinstance(s_min, (int, float)) and not isinstance(s_min, bool) and s_min > 0
    has_max = isinstance(s_max, (int, float)) and not isinstance(s_max, bool) and s_max > 0
    if has_min and has_max:
        return (float(s_min) + float(s_max)) / 2.0
    if has_min:
        return float(s_min)
    if has_max:
        return float(s_max)
    return None


def analyze_salaries(
    postings: list[dict[str, Any]],
    *,
    country: str = "in",
    requested_currency: str | None = None,
) -> dict[str, Any]:
    """Compute annual salary distribution with period normalization and currency conversion."""
    source_currency = COUNTRY_CURRENCY_MAP.get((country or "in").strip().lower(), "USD")
    low_bound, high_bound = SALARY_BOUNDS.get(source_currency, (15_000.0, 1_000_000.0))

    assumptions: list[str] = [
        f"Salaries normalized to annual figures in {source_currency} "
        f"(plausibility bounds {low_bound:,.0f}–{high_bound:,.0f})."
    ]

    annual_values: list[float] = []
    disclosed_ids: list[str] = []
    predicted_ids: list[str] = []
    implausible_ids: list[str] = []
    missing_salary_count = 0
    converted_hourly_count = 0
    converted_monthly_count = 0

    for idx, posting in enumerate(postings):
        pid = str(posting.get("id") if posting.get("id") is not None else f"idx-{idx}")
        raw_val = _posting_midpoint(posting)
        if raw_val is None:
            missing_salary_count += 1
            continue

        if _is_predicted_salary(posting.get("salary_is_predicted")):
            predicted_ids.append(pid)
            continue

        if low_bound <= raw_val <= high_bound:
            annual_values.append(raw_val)
            disclosed_ids.append(pid)
        elif raw_val < low_bound:
            monthly = raw_val * 12.0
            hourly = raw_val * 2080.0
            if low_bound <= monthly <= high_bound:
                annual_values.append(monthly)
                disclosed_ids.append(pid)
                converted_monthly_count += 1
            elif low_bound <= hourly <= high_bound:
                annual_values.append(hourly)
                disclosed_ids.append(pid)
                converted_hourly_count += 1
            else:
                implausible_ids.append(pid)
        else:
            implausible_ids.append(pid)

    if converted_hourly_count:
        assumptions.append(
            f"Converted {converted_hourly_count} below-bound salary(ies) from hourly to annual (x 2080)."
        )
    if converted_monthly_count:
        assumptions.append(
            f"Converted {converted_monthly_count} below-bound salary(ies) from monthly to annual (x 12)."
        )
    if predicted_ids:
        assumptions.append(
            f"Excluded {len(predicted_ids)} Adzuna-predicted salary posting(s) from disclosed pay."
        )
    if implausible_ids:
        assumptions.append(
            f"Excluded {len(implausible_ids)} implausible salary outlier(s) outside bounds."
        )

    output_currency = source_currency
    converted_currency = False
    if requested_currency:
        target = requested_currency.strip().upper()
        if target and target != source_currency:
            if source_currency in CURRENCY_RATES_TO_USD and target in CURRENCY_RATES_TO_USD:
                factor = CURRENCY_RATES_TO_USD[source_currency] / CURRENCY_RATES_TO_USD[target]
                annual_values = [v * factor for v in annual_values]
                output_currency = target
                converted_currency = True
                assumptions.append(
                    f"Converted salaries for {source_currency}->{target} at factor {factor:.4f} "
                    f"(rate table to USD: {CURRENCY_RATES_TO_USD}, CURRENCY_RATE_AS_OF={CURRENCY_RATE_AS_OF})."
                )
            else:
                assumptions.append(
                    f"No exchange rate configured for {target}; reported in local currency ({source_currency}), "
                    "no conversion applied."
                )

    if not converted_currency and not any("reported in local currency" in a.lower() for a in assumptions):
        assumptions.append(
            f"Reported in local currency ({source_currency}), no conversion applied."
        )

    n_disclosed = len(annual_values)
    total_relevant = len(postings)
    pct_disclosed = round((n_disclosed / total_relevant) * 100.0, 2) if total_relevant > 0 else 0.0
    insufficient_data = n_disclosed < 5

    if n_disclosed == 0:
        sal_min = sal_max = sal_median = q1 = q3 = None
    elif n_disclosed == 1:
        val = round(annual_values[0], 2)
        sal_min = sal_max = sal_median = q1 = q3 = val
    else:
        sal_min = round(min(annual_values), 2)
        sal_max = round(max(annual_values), 2)
        sal_median = round(statistics.median(annual_values), 2)
        quartiles = statistics.quantiles(annual_values, n=4, method="inclusive")
        q1 = round(quartiles[0], 2)
        q3 = round(quartiles[2], 2)

    if insufficient_data:
        assumptions.append(
            f"Insufficient disclosed salary sample (n_disclosed={n_disclosed} < 5): figures are directional only."
        )

    return {
        "n_disclosed": n_disclosed,
        "pct_disclosed": pct_disclosed,
        "min": sal_min,
        "max": sal_max,
        "median": sal_median,
        "q1": q1,
        "q3": q3,
        "currency": output_currency,
        "period": "annual",
        "insufficient_data": insufficient_data,
        "assumptions": assumptions,
        "posting_ids": disclosed_ids,
        "excluded_predicted_count": len(predicted_ids),
        "excluded_predicted_posting_ids": predicted_ids,
        "excluded_implausible_count": len(implausible_ids),
        "excluded_implausible_posting_ids": implausible_ids,
        "missing_salary_count": missing_salary_count,
        "converted_hourly_count": converted_hourly_count,
        "converted_monthly_count": converted_monthly_count,
    }
