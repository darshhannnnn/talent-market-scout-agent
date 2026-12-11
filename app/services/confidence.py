"""Pure-Python per-insight confidence scoring based on backing posting counts."""

from __future__ import annotations

from typing import Literal

ConfidenceLevel = Literal["High", "Medium", "Low"]


def compute_confidence(
    n_postings: int,
    total_analysed: int,
    *,
    data_limited: bool = False,
    consistent_evidence: bool = False,
) -> tuple[ConfidenceLevel, str]:
    """Compute High/Medium/Low confidence from the postings backing a specific insight.

    Thresholds (evaluated on the insight's own sample `n_postings`, never total dataset size alone):
    - High: `n_postings >= 30` AND (`n_postings / total_analysed >= 0.40` or `consistent_evidence`).
      Rationale: >= 30 observations provide stable summary statistics (CLT rule of thumb), and
      >= 40% coverage or consistent evidence avoids extrapolating from a narrow slice.
    - Medium: `10 <= n_postings <= 29` (or `n_postings >= 30` with < 40% coverage).
      Rationale: directional signal with moderate sampling variance.
    - Low: `n_postings < 10` (for example, salary metrics with only 6 disclosed postings).
      Rationale: small samples are sensitive to outliers and non-disclosure bias.
    - data_limited cap: when `data_limited=True` (after broadening retries remain < MIN_POSTINGS),
      confidence is capped at Medium because market coverage is incomplete.
    """
    n = max(0, int(n_postings))
    total = max(0, int(total_analysed))
    coverage = (n / total) if total > 0 else 0.0
    coverage_pct = round(coverage * 100.0, 1)

    if n < 10:
        level: ConfidenceLevel = "Low"
        reason = f"n={n} backing posting(s) (< 10 threshold; {coverage_pct}% of {total} analysed)"
    elif n >= 30 and (coverage >= 0.40 or consistent_evidence):
        level = "High"
        basis = "consistent evidence" if consistent_evidence else f"{coverage_pct}% >= 40% coverage"
        reason = f"n={n} backing postings (>= 30 with {basis})"
    else:
        level = "Medium"
        if n >= 30:
            reason = f"n={n} backing postings (>= 30, {coverage_pct}% coverage < 40%)"
        else:
            reason = f"n={n} backing postings (10-29 range; {coverage_pct}% of {total} analysed)"

    if data_limited and level == "High":
        level = "Medium"
        reason = f"{reason}; capped at Medium because data_limited=True"

    return level, reason
