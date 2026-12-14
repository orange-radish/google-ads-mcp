# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Summaries of Keyword Planner monthly search volumes.

Agents reading month-by-month volumes have to work out trend, seasonality and
one-off spikes themselves, which is slow and error-prone. These helpers do it
once, server side, so the planning tools can return the summary alongside the
raw months.
"""

import statistics
from typing import Any, Dict, List, Optional

_BLOCKS = "▁▂▃▄▅▆▇█"

# Year-over-year change at or beyond this many percent is labeled rising or
# declining; anything smaller is stable.
_TREND_THRESHOLD_PCT = 20

# A month at least this many times the 12-month mean marks a seasonal keyword.
_SEASONAL_PEAK_RATIO = 2

# A month at least this many times the median of the other eleven months is a
# spike: one month that would distort the 12-month average.
_SPIKE_RATIO = 5


def sparkline(values: List[int]) -> str:
    """Renders values as block characters scaled to their own range."""
    if not values:
        return ""
    low, high = min(values), max(values)
    if high == low:
        return _BLOCKS[3] * len(values)
    return "".join(
        _BLOCKS[round((value - low) / (high - low) * (len(_BLOCKS) - 1))]
        for value in values
    )


def _spike_index(values: List[int]) -> Optional[int]:
    """Returns the index of a spike month in `values`, or None."""
    if len(values) < 3:
        return None
    peak = max(range(len(values)), key=values.__getitem__)
    others = values[:peak] + values[peak + 1 :]
    baseline = statistics.median(others)
    if baseline > 0 and values[peak] >= _SPIKE_RATIO * baseline:
        return peak
    return None


def summarize_monthly_volumes(
    monthly: Dict[str, int],
) -> Optional[Dict[str, Any]]:
    """Summarizes a {"YYYY-MM": searches} series.

    Uses the last 12 months for the sparkline, median, peak, seasonality and
    spike, and the 12 months before them, when present, for the
    year-over-year change and to tell a recurring spike from a one-off. A
    one-off spike month is left out of the year-over-year change.

    Returns None when there is no monthly data.
    """
    months = sorted(monthly.items())
    if not months:
        return None
    values = [volume or 0 for _, volume in months]
    last_months = months[-12:]
    last = values[-12:]
    prior = values[-24:-12] if len(values) >= 24 else []

    summary: Dict[str, Any] = {
        "window": f"{last_months[0][0]}..{last_months[-1][0]}",
        "sparkline": sparkline(last),
        "median_monthly_searches": round(statistics.median(last)),
        "direction": None,
        "yoy_change_pct": None,
        "seasonal": False,
        "peak_month": None,
        "spike": None,
    }
    if not any(last):
        return summary

    peak = max(range(len(last)), key=last.__getitem__)
    summary["peak_month"] = last_months[peak][0]
    mean = sum(last) / len(last)
    summary["seasonal"] = last[peak] >= _SEASONAL_PEAK_RATIO * mean

    spike = _spike_index(last)
    recurring = None
    if spike is not None:
        others = last[:spike] + last[spike + 1 :]
        if prior:
            # The same calendar month a year earlier: spiking again there
            # means an annual event (a season), not a one-off.
            recurring = _spike_index(prior) == spike
        summary["spike"] = {
            "month": last_months[spike][0],
            "searches": last[spike],
            "recurring": recurring,
            "avg_without_spike": round(sum(others) / len(others)),
        }

    if prior:
        # A one-off spike would swamp the comparison, so that calendar month
        # is left out of both years.
        skip = spike if spike is not None and not recurring else None
        last_total = sum(v for i, v in enumerate(last) if i != skip)
        prior_total = sum(v for i, v in enumerate(prior) if i != skip)
        if prior_total > 0:
            change = (last_total - prior_total) / prior_total * 100
            summary["yoy_change_pct"] = round(change)
            if change >= _TREND_THRESHOLD_PCT:
                summary["direction"] = "rising"
            elif change <= -_TREND_THRESHOLD_PCT:
                summary["direction"] = "declining"
            else:
                summary["direction"] = "stable"
    return summary


def mark_same_buckets(rows: List[Dict[str, Any]]) -> None:
    """Marks rows whose monthly series exactly match an earlier row's.

    Keyword Planner often reports close variants ("flag pull", "flag pulls")
    as separate rows with identical numbers rather than folding them
    together. Such rows share one bucket of demand: adding them together
    double counts it. Matching needs at least 12 non-zero-total months, so
    coincidences between sparse keywords are not flagged.
    """
    seen: Dict[tuple, str] = {}
    for row in rows:
        monthly = row.get("monthly_search_volumes") or {}
        if len(monthly) < 12 or not any(monthly.values()):
            continue
        key = (row.get("avg_monthly_searches"), tuple(sorted(monthly.items())))
        if key in seen:
            row["same_bucket_as"] = seen[key]
        else:
            seen[key] = row["text"]
