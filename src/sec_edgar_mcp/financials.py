"""Friendly metric names over us-gaap XBRL concepts, and time-series cleanup."""

from __future__ import annotations

from datetime import date
from typing import Any

# Friendly name -> us-gaap concepts to try, in order. Companies tag the same
# idea differently (revenue especially), so several candidates are listed.
METRICS: dict[str, list[str]] = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "gross_profit": ["GrossProfit"],
    "eps_diluted": ["EarningsPerShareDiluted"],
    "eps_basic": ["EarningsPerShareBasic"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "stockholders_equity": ["StockholdersEquity"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "rd_expense": ["ResearchAndDevelopmentExpense"],
    "long_term_debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "shares_outstanding": ["CommonStockSharesOutstanding"],
}


def resolve_metric(metric: str) -> list[str]:
    key = metric.strip().lower().replace(" ", "_").replace("-", "_")
    if key in METRICS:
        return METRICS[key]
    return [metric.strip().removeprefix("us-gaap:")]


def _days(start: str | None, end: str) -> int | None:
    if not start:
        return None
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def series_from_concept(data: dict[str, Any], period: str, limit: int) -> list[dict[str, Any]]:
    """Pick one value per period end from a companyconcept response.

    Annual keeps full-year values (about 365 days, or point-in-time values)
    from 10-K filings; quarterly keeps three-month values from 10-Q/10-K.
    When a period was reported more than once (later filings repeat prior
    years, sometimes restated), the most recently filed value wins.
    """
    units = data.get("units") or {}
    if not units:
        return []
    unit = "USD" if "USD" in units else next(iter(units))
    best: dict[str, dict[str, Any]] = {}
    frames: dict[str, str] = {}
    for fact in units[unit]:
        form = fact.get("form", "")
        days = _days(fact.get("start"), fact["end"])
        if period == "annual":
            if not form.startswith("10-K"):
                continue
            if days is not None and not 350 <= days <= 380:
                continue
            if days is None and fact.get("fp") != "FY":
                continue
        else:
            if not (form.startswith("10-Q") or form.startswith("10-K")):
                continue
            if days is not None and not 80 <= days <= 100:
                continue
            if days is None and not form.startswith("10-Q"):
                continue
        if fact.get("frame"):
            frames[fact["end"]] = fact["frame"]
        prev = best.get(fact["end"])
        if prev is None or fact.get("filed", "") > prev.get("filed", ""):
            best[fact["end"]] = fact
    rows = sorted(best.values(), key=lambda f: f["end"], reverse=True)[:limit]
    return [
        {
            "period_end": f["end"],
            "period_start": f.get("start"),
            # SEC's calendar frame for this period (CY2025, CY2025Q3, CY2025Q4I).
            # Not `fy`/`fp`: those describe the filing a value came from, so a
            # prior-year comparative would carry the newer filing's year.
            "frame": frames.get(f["end"]),
            "value": f["val"],
            "unit": unit,
            "form": f.get("form"),
            "filed": f.get("filed"),
            "accession_number": f.get("accn"),
        }
        for f in rows
    ]
