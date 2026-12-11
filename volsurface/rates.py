"""Discount rates from the 13-week Treasury bill.

The Treasury publishes the bill rate as a bank discount yield d (percent, on a
360-day year). A 91-day bill priced at that yield costs 1 - d * 91/360, which
gives the continuously compounded rate below. Put-call parity alone cannot pin
the discount factor at listed-option tenors (see ``forward.parity_forward``'s
free-regression diagnostic), so the rate comes from outside the option chain.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path


def tbill_to_continuous(discount_pct: float, days: int = 91) -> float:
    d = discount_pct / 100.0
    return -math.log(1.0 - d * days / 360.0) * 365.0 / days


def load_tbill_csv(path: str | Path) -> dict[str, float]:
    """date (YYYY-MM-DD) -> 13-week bank discount yield in percent."""
    with open(path, newline="") as fh:
        return {row["date"]: float(row["discount_pct"]) for row in csv.DictReader(fh)}


def rate_on(date: str, table: dict[str, float]) -> float:
    """Continuous rate for ``date``, carrying the latest earlier print forward over holidays."""
    known = sorted(d for d in table if d <= date)
    if not known:
        raise KeyError(f"no T-bill rate on or before {date}")
    return tbill_to_continuous(table[known[-1]])
