"""End-to-end tests through a real MCP client, with EDGAR mocked by respx."""

import json

import httpx
import pytest
import respx
from mcp import Client

from sec_edgar_mcp import server
from sec_edgar_mcp.edgar import EdgarClient

FILLER = "Detailed discussion of the matter at hand. " * 4
TICKERS = {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}
SUBMISSIONS = {
    "filings": {
        "recent": {
            "form": ["8-K", "10-K"],
            "accessionNumber": ["0000320193-26-000100", "0000320193-26-000026"],
            "filingDate": ["2026-12-01", "2026-11-03"],
            "reportDate": ["2026-11-30", "2026-09-26"],
            "primaryDocument": ["a8k.htm", "aapl-20260926.htm"],
            "primaryDocDescription": ["8-K", "10-K"],
        }
    }
}
TENK = f"""<html><body>
<p>Item 1. Business</p><p>The Company designs smartphones. {FILLER}</p>
<p>Item 1A. Risk Factors</p><p>Tariffs on imports from China could raise costs. {FILLER}</p>
<p>Item 7. Management's Discussion and Analysis</p><p>Net sales increased. {FILLER}</p>
</body></html>"""
CONCEPT = {
    "label": "Revenue",
    "units": {
        "USD": [
            {
                "start": "2025-09-28",
                "end": "2026-09-26",
                "val": 478,
                "form": "10-K",
                "filed": "2026-11-03",
                "accn": "0000320193-26-000026",
                "frame": "CY2026",
            }
        ]
    },
}


@pytest.fixture
def edgar():
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://www.sec.gov/files/company_tickers.json").respond(json=TICKERS)
        mock.get("https://data.sec.gov/submissions/CIK0000320193.json").respond(json=SUBMISSIONS)
        mock.get(
            "https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm"
        ).respond(text=TENK)
        mock.get(url__regex=r".*/companyconcept/CIK0000320193/us-gaap/RevenueFromContract.*").respond(
            json=CONCEPT
        )
        mock.get(url__regex=r".*/companyconcept/.*").respond(404)
        client = EdgarClient(http=httpx.AsyncClient())
        server.state = server.State(client=client, use_embeddings=False)
        yield mock


async def call(name, args):
    async with Client(server.mcp) as c:
        result = await c.call_tool(name, args)
    payload = json.loads(result.content[0].text) if not result.is_error else result.content[0].text
    return result.is_error, payload


async def test_lists_all_tools_with_read_only_hints():
    async with Client(server.mcp) as c:
        tools = (await c.list_tools()).tools
    names = {t.name for t in tools}
    assert names == {
        "find_company",
        "list_filings",
        "get_filing_outline",
        "get_filing_section",
        "search_filing",
        "get_financial_metric",
    }
    assert all(t.annotations and t.annotations.read_only_hint for t in tools)


async def test_list_filings_filters_forms(edgar):
    err, out = await call("list_filings", {"company": "apple", "forms": ["10-K"]})
    assert not err
    assert [f["form"] for f in out["filings"]] == ["10-K"]
    assert out["filings"][0]["url"].endswith("/000032019326000026/aapl-20260926.htm")


async def test_outline_and_section_cite_their_source(edgar):
    _, outline = await call("get_filing_outline", {"company": "AAPL"})
    assert [i["item"] for i in outline["items"]] == ["1", "1A", "7"]

    err, sec = await call("get_filing_section", {"company": "AAPL", "item": "risk factors", "max_chars": 500})
    assert not err
    assert sec["source"]["item"] == "Item 1A. Risk Factors"
    assert sec["source"]["filing_date"] == "2026-11-03"
    assert sec["text"].startswith("Tariffs on imports")


async def test_section_paging(edgar):
    _, first = await call("get_filing_section", {"company": "AAPL", "item": "1", "max_chars": 500})
    assert first["next_offset"] is None  # short section fits in one page
    assert first["total_chars"] == len(first["text"])


async def test_search_returns_item_of_each_hit(edgar):
    _, out = await call("search_filing", {"company": "AAPL", "query": "china tariffs", "k": 1})
    assert out["results"][0]["item"] == "Item 1A. Risk Factors"


async def test_missing_item_is_a_tool_error(edgar):
    err, msg = await call("get_filing_section", {"company": "AAPL", "item": "9A"})
    assert err
    assert "Items found: 1, 1A, 7" in msg


async def test_financial_metric(edgar):
    err, out = await call("get_financial_metric", {"company": "AAPL", "metric": "revenue"})
    assert not err
    assert out["values"][0]["value"] == 478
    assert out["values"][0]["frame"] == "CY2026"


async def test_unknown_company_is_a_tool_error(edgar):
    err, msg = await call("list_filings", {"company": "zzzz qqqq"})
    assert err and "No company matches" in msg
