import json

import httpx
import pytest
import respx

from sec_edgar_mcp.edgar import Company, EdgarClient
from sec_edgar_mcp.evaluation import Question, first_relevant_rank, is_relevant, load_questions, score
from sec_edgar_mcp.search import Chunk


def q(**kw):
    base = dict(
        id="x-01",
        ticker="X",
        accession_number="0",
        items=("1A",),
        type="lexical",
        query="q",
        must_contain=("export", "China"),
    )
    return Question(**{**base, **kw})


def test_relevance_needs_item_and_every_phrase():
    question = q()
    assert is_relevant(Chunk("1A", "Risk Factors", 0, "New EXPORT rules for china"), question)
    assert not is_relevant(Chunk("1A", "Risk Factors", 0, "export rules"), question)
    assert not is_relevant(Chunk("7", "MD&A", 0, "export rules for China"), question)
    assert is_relevant(Chunk("8", "Notes", 0, "export rules for China"), q(items=("1A", "8")))


def test_first_relevant_rank_is_one_based():
    question = q(must_contain=("hit",))
    ranked = [Chunk("1A", "", 0, "miss"), Chunk("7", "", 1, "hit"), Chunk("1A", "", 2, "hit")]
    assert first_relevant_rank(ranked, question) == 3
    assert first_relevant_rank(ranked[:2], question) is None


def test_score_aggregates():
    s = score([(1, "1A", ("1A",)), (4, "7", ("1A",)), (None, "1", ("1A", "8")), (12, "8", ("1A", "8"))])
    assert s.n == 4
    assert s.hit_at_1 == 0.25
    assert s.hit_at_5 == 0.5
    assert s.mrr_at_10 == pytest.approx((1 + 1 / 4) / 4)
    assert s.item_at_1 == 0.5


def test_shipped_questions_are_well_formed():
    qs = load_questions("eval/questions.jsonl")
    assert len(qs) == 50
    assert len({x.id for x in qs}) == 50
    assert {x.type for x in qs} == {"lexical", "paraphrase"}
    assert all(x.must_contain and x.accession_number for x in qs)


def _table(accessions):
    n = len(accessions)
    return {
        "accessionNumber": accessions,
        "form": ["424B2"] * (n - 1) + ["10-K"],
        "filingDate": ["2026-01-01"] * n,
        "reportDate": [""] * n,
        "primaryDocument": ["doc.htm"] * n,
        "primaryDocDescription": [""] * n,
    }


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "test test@example.com")
    return EdgarClient(http=httpx.AsyncClient())


async def test_get_filing_scans_past_the_first_thousand_and_older_pages(client):
    bank = Company(cik=19617, ticker="JPM", name="Bank")
    recent = [f"r-{i}" for i in range(2500)]
    older = ["o-1", "o-2"]
    with respx.mock:
        respx.get("https://data.sec.gov/submissions/CIK0000019617.json").respond(
            json={
                "filings": {
                    "recent": _table(recent),
                    "files": [{"name": "CIK0000019617-submissions-001.json"}],
                }
            }
        )
        respx.get("https://data.sec.gov/submissions/CIK0000019617-submissions-001.json").respond(
            content=json.dumps(_table(older)).encode()
        )
        assert (await client.get_filing(bank, "r-2499")).form == "10-K"
        assert (await client.get_filing(bank, "o-2")).accession_number == "o-2"
