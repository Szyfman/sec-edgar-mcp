"""MCP server exposing SEC EDGAR filings, sections, search and XBRL financials."""

from __future__ import annotations

import argparse
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from .edgar import Company, EdgarClient, EdgarError, Filing
from .financials import METRICS, resolve_metric, series_from_concept
from .search import SectionIndex, chunk_sections, default_embedder
from .sections import Section, html_to_text, normalize_item, split_items

INSTRUCTIONS = """\
Tools for reading US public-company filings from SEC EDGAR.
Typical flow: find_company -> list_filings -> get_filing_outline ->
get_filing_section or search_filing. Use get_financial_metric for reported
numbers (revenue, net income, ...) instead of reading them out of the text.
Every answer that uses filing text should cite the company, form, filing date
and Item, which every tool returns.
"""

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=True, idempotentHint=True)

mcp = MCPServer("sec-edgar", instructions=INSTRUCTIONS)


@dataclass
class ParsedFiling:
    filing: Filing
    company: Company
    sections: dict[str, Section]
    index: SectionIndex


class State:
    """Shared client plus a small LRU of parsed filings."""

    MAX_FILINGS = 16

    def __init__(self, client: EdgarClient | None = None, use_embeddings: bool | None = None) -> None:
        self._client = client
        if use_embeddings is None:
            use_embeddings = os.environ.get("SEC_EDGAR_EMBEDDINGS", "1") != "0"
        self._use_embeddings = use_embeddings
        self._embedder: Any = None
        self._embedder_loaded = False
        self._parsed: OrderedDict[str, ParsedFiling] = OrderedDict()

    @property
    def client(self) -> EdgarClient:
        if self._client is None:
            self._client = EdgarClient()
        return self._client

    def embedder(self) -> Any:
        if self._use_embeddings and not self._embedder_loaded:
            self._embedder = default_embedder()
            self._embedder_loaded = True
        return self._embedder

    async def parsed(self, company: Company, accession_number: str | None, form: str) -> ParsedFiling:
        if accession_number:
            filing = await self.client.get_filing(company, accession_number)
        else:
            filing = await self.client.latest_filing(company, form)
        key = filing.accession_number
        if key in self._parsed:
            self._parsed.move_to_end(key)
            return self._parsed[key]
        text = html_to_text(await self.client.filing_html(filing))
        sections = split_items(text)
        if not sections:
            sections = {"ALL": Section("ALL", "Full document", text)}
        index = SectionIndex(chunk_sections(sections), self.embedder())
        parsed = ParsedFiling(filing, company, sections, index)
        self._parsed[key] = parsed
        if len(self._parsed) > self.MAX_FILINGS:
            self._parsed.popitem(last=False)
        return parsed


state = State()


def _company_dict(c: Company) -> dict[str, Any]:
    return {"name": c.name, "ticker": c.ticker, "cik": c.cik}


def _source(p: ParsedFiling, item: str | None = None) -> dict[str, Any]:
    out = {
        "company": p.company.name,
        "form": p.filing.form,
        "filing_date": p.filing.filing_date,
        "period": p.filing.report_date,
        "accession_number": p.filing.accession_number,
        "url": p.filing.url,
    }
    if item:
        out["item"] = item
    return out


async def _company(query: str) -> Company:
    try:
        return await state.client.resolve_company(query)
    except EdgarError as e:
        raise ToolError(str(e)) from e


CompanyArg = Annotated[str, Field(description="Ticker (AAPL), CIK (320193) or company name (Apple)")]
AccessionArg = Annotated[
    str | None,
    Field(description="Accession number such as 0000320193-24-000123. Omit for the latest filing of `form`."),
]
FormArg = Annotated[str, Field(description="Form type used when no accession number is given: 10-K or 10-Q")]


@mcp.tool(annotations=READ_ONLY)
async def find_company(
    query: Annotated[str, Field(description="Ticker or part of a company name")],
    limit: Annotated[int, Field(ge=1, le=25)] = 10,
) -> list[dict[str, Any]]:
    """Find public companies by ticker or name. Returns name, ticker and CIK."""
    try:
        return [_company_dict(c) for c in await state.client.find_companies(query, limit)]
    except EdgarError as e:
        raise ToolError(str(e)) from e


@mcp.tool(annotations=READ_ONLY)
async def list_filings(
    company: CompanyArg,
    forms: Annotated[
        list[str] | None, Field(description="Form types to keep, e.g. ['10-K', '10-Q', '8-K']. Omit for all.")
    ] = None,
    limit: Annotated[int, Field(ge=1, le=100)] = 10,
) -> dict[str, Any]:
    """List a company's recent filings, newest first, with accession numbers and links."""
    c = await _company(company)
    try:
        filings = await state.client.list_filings(c, forms, limit)
    except EdgarError as e:
        raise ToolError(str(e)) from e
    return {"company": _company_dict(c), "filings": [f.to_dict() for f in filings]}


@mcp.tool(annotations=READ_ONLY)
async def get_filing_outline(
    company: CompanyArg, accession_number: AccessionArg = None, form: FormArg = "10-K"
) -> dict[str, Any]:
    """List the Items found in a 10-K or 10-Q with their titles and lengths.

    Use it before get_filing_section to see what a filing contains.
    """
    c = await _company(company)
    try:
        p = await state.parsed(c, accession_number, form)
    except EdgarError as e:
        raise ToolError(str(e)) from e
    return {
        "source": _source(p),
        "search_mode": p.index.mode,
        "items": [{"item": s.item, "title": s.title, "chars": s.n_chars} for s in p.sections.values()],
    }


@mcp.tool(annotations=READ_ONLY)
async def get_filing_section(
    company: CompanyArg,
    item: Annotated[str, Field(description="Item number or title: '1A', 'Item 7', 'risk factors'")],
    accession_number: AccessionArg = None,
    form: FormArg = "10-K",
    offset: Annotated[int, Field(ge=0, description="Character offset to continue a long section")] = 0,
    max_chars: Annotated[int, Field(ge=500, le=50_000)] = 20_000,
) -> dict[str, Any]:
    """Read one Item of a 10-K or 10-Q as plain text, paged by characters.

    Long Items (Risk Factors, MD&A) span several pages: call again with
    `next_offset` until it is null.
    """
    c = await _company(company)
    try:
        key = normalize_item(item)
        p = await state.parsed(c, accession_number, form)
    except (EdgarError, ValueError) as e:
        raise ToolError(str(e)) from e
    sec = p.sections.get(key)
    if sec is None:
        found = ", ".join(p.sections) or "none"
        raise ToolError(f"Item {key} was not found in this filing. Items found: {found}")
    chunk = sec.text[offset : offset + max_chars]
    end = offset + len(chunk)
    return {
        "source": _source(p, f"Item {key}. {sec.title}"),
        "text": chunk,
        "offset": offset,
        "total_chars": sec.n_chars,
        "next_offset": end if end < sec.n_chars else None,
    }


@mcp.tool(annotations=READ_ONLY)
async def search_filing(
    company: CompanyArg,
    query: Annotated[str, Field(description="What to look for, in plain words")],
    accession_number: AccessionArg = None,
    form: FormArg = "10-K",
    items: Annotated[list[str] | None, Field(description="Restrict to these Items, e.g. ['1A', '7']")] = None,
    k: Annotated[int, Field(ge=1, le=20)] = 5,
) -> dict[str, Any]:
    """Search inside one filing and return the best-matching passages with their Item.

    Uses BM25 keyword ranking, fused with dense embeddings when available.
    """
    c = await _company(company)
    try:
        wanted = {normalize_item(i) for i in items} if items else None
        p = await state.parsed(c, accession_number, form)
    except (EdgarError, ValueError) as e:
        raise ToolError(str(e)) from e
    hits = p.index.search(query, k=k, items=wanted)
    return {
        "source": _source(p),
        "search_mode": p.index.mode,
        "results": [
            {
                "item": f"Item {h.chunk.item}. {h.chunk.title}",
                "score": round(h.score, 4),
                "text": h.chunk.text,
            }
            for h in hits
        ],
    }


@mcp.tool(annotations=READ_ONLY)
async def get_financial_metric(
    company: CompanyArg,
    metric: Annotated[
        str,
        Field(description=f"One of {', '.join(METRICS)}, or a raw us-gaap XBRL concept name"),
    ],
    period: Annotated[
        str, Field(description="'annual' (10-K, fiscal years) or 'quarterly' (10-Q)")
    ] = "annual",
    limit: Annotated[int, Field(ge=1, le=40)] = 5,
) -> dict[str, Any]:
    """Reported values of a financial metric over time, from the company's XBRL data.

    Each value carries its fiscal period, end date, unit and the filing it came from.
    """
    if period not in ("annual", "quarterly"):
        raise ToolError("period must be 'annual' or 'quarterly'")
    c = await _company(company)
    last_error: Exception | None = None
    for concept in resolve_metric(metric):
        try:
            data = await state.client.company_concept(c, concept)
        except EdgarError as e:
            last_error = e
            continue
        values = series_from_concept(data, period, limit)
        if values:
            return {
                "company": _company_dict(c),
                "metric": metric,
                "concept": f"us-gaap:{concept}",
                "label": data.get("label"),
                "values": values,
            }
    raise ToolError(f"No {period} values of {metric!r} for {c.name}. ({last_error or 'no matching facts'})")


# ---- resources and prompts --------------------------------------------------


@mcp.resource(
    "edgar://{ticker}/{accession_number}/{item}",
    description="One Item of a filing as plain text, e.g. edgar://AAPL/0000320193-24-000123/1A",
    mime_type="text/plain",
)
async def filing_item(ticker: str, accession_number: str, item: str) -> str:
    c = await _company(ticker)
    p = await state.parsed(c, accession_number, "10-K")
    sec = p.sections.get(normalize_item(item))
    if sec is None:
        raise ValueError(f"Item {item} not found")
    return sec.text


@mcp.prompt(description="Compare a company's risk factors between its two latest 10-K filings")
def compare_risk_factors(company: str) -> str:
    return (
        f"Use the sec-edgar tools to compare the Risk Factors (Item 1A) of {company}'s two most recent "
        "10-K filings. Call list_filings with forms ['10-K'] to get both accession numbers, then read "
        "Item 1A of each with get_filing_section (follow next_offset to the end). Report: risks that are "
        "new, risks that were removed, and risks whose wording changed in a material way. Quote the "
        "changed sentences and cite the filing date of each quote."
    )


@mcp.prompt(description="Brief on a company from its latest 10-K: business, risks and key numbers")
def company_brief(company: str) -> str:
    return (
        f"Write a one-page brief on {company} from its latest 10-K. Use get_filing_outline, then "
        "get_filing_section for Items 1 and 7, search_filing for the three most material risks, and "
        "get_financial_metric for revenue, net_income and operating_cash_flow over 3 years. "
        "Cite the Item for every claim."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SEC EDGAR MCP server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.transport == "stdio":
        mcp.run("stdio")
    else:
        mcp.run("streamable-http", host=args.host, port=args.port, stateless_http=True)


if __name__ == "__main__":
    main()
