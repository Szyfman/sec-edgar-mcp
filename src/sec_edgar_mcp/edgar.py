"""Async client for SEC EDGAR's public APIs.

Follows the SEC's fair-access policy: every request carries a declared
User-Agent with contact details, and the client never exceeds 10 requests per
second (https://www.sec.gov/os/accessing-edgar-data).
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

SEC_WWW = "https://www.sec.gov"
SEC_DATA = "https://data.sec.gov"

USER_AGENT_ENV = "SEC_EDGAR_USER_AGENT"


class EdgarError(Exception):
    """A request to EDGAR failed or returned something unusable."""


class RateLimiter:
    """Allows at most `rate` acquisitions in any one-second window."""

    def __init__(self, rate: int = 10) -> None:
        self.rate = rate
        self._stamps: list[float] = []
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                self._stamps = [t for t in self._stamps if now - t < 1.0]
                if len(self._stamps) < self.rate:
                    self._stamps.append(now)
                    return
                await asyncio.sleep(1.0 - (now - self._stamps[0]))


@dataclass(frozen=True)
class Company:
    cik: int
    ticker: str
    name: str

    @property
    def cik10(self) -> str:
        return f"{self.cik:010d}"


@dataclass(frozen=True)
class Filing:
    cik: int
    accession_number: str
    form: str
    filing_date: str
    report_date: str
    primary_document: str
    description: str

    @property
    def url(self) -> str:
        acc = self.accession_number.replace("-", "")
        return f"{SEC_WWW}/Archives/edgar/data/{self.cik}/{acc}/{self.primary_document}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cik": self.cik,
            "accession_number": self.accession_number,
            "form": self.form,
            "filing_date": self.filing_date,
            "report_date": self.report_date,
            "description": self.description,
            "url": self.url,
        }


def _user_agent() -> str:
    ua = os.environ.get(USER_AGENT_ENV, "").strip()
    if not ua or "@" not in ua:
        raise EdgarError(
            f"Set {USER_AGENT_ENV} to 'Your Name your.email@example.com'. "
            "The SEC requires a contact in the User-Agent of automated requests."
        )
    return ua


class EdgarClient:
    """Thin async wrapper over EDGAR with rate limiting and an in-memory cache."""

    def __init__(
        self,
        http: httpx.AsyncClient | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._http = http or httpx.AsyncClient(
            headers={"User-Agent": _user_agent(), "Accept-Encoding": "gzip, deflate"},
            timeout=30.0,
            follow_redirects=True,
        )
        self._limiter = rate_limiter or RateLimiter()
        self._cache: dict[str, Any] = {}
        self._tickers: dict[str, Company] | None = None

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _get(self, url: str, *, as_json: bool) -> Any:
        key = f"{'j' if as_json else 't'}:{url}"
        if key in self._cache:
            return self._cache[key]
        for attempt in range(3):
            await self._limiter.acquire()
            resp = await self._http.get(url)
            if resp.status_code == 429 or resp.status_code >= 500:
                await asyncio.sleep(2**attempt)
                continue
            if resp.status_code == 404:
                raise EdgarError(f"Not found on EDGAR: {url}")
            if resp.status_code != 200:
                raise EdgarError(f"EDGAR returned HTTP {resp.status_code} for {url}")
            value = resp.json() if as_json else resp.text
            self._cache[key] = value
            return value
        raise EdgarError(f"EDGAR kept failing for {url}; try again later")

    # ---- companies -------------------------------------------------------

    async def _load_tickers(self) -> dict[str, Company]:
        if self._tickers is None:
            data = await self._get(f"{SEC_WWW}/files/company_tickers.json", as_json=True)
            self._tickers = {
                row["ticker"].upper(): Company(int(row["cik_str"]), row["ticker"].upper(), row["title"])
                for row in data.values()
            }
        return self._tickers

    async def resolve_company(self, query: str) -> Company:
        """Resolve a ticker, a CIK or a company name to one company."""
        tickers = await self._load_tickers()
        q = query.strip()
        if q.isdigit():
            cik = int(q)
            for c in tickers.values():
                if c.cik == cik:
                    return c
            return Company(cik, "", f"CIK {cik}")
        if q.upper() in tickers:
            return tickers[q.upper()]
        matches = search_companies(tickers.values(), q, limit=1)
        if not matches:
            raise EdgarError(f"No company matches {query!r}")
        return matches[0]

    async def find_companies(self, query: str, limit: int = 10) -> list[Company]:
        tickers = await self._load_tickers()
        exact = tickers.get(query.strip().upper())
        found = search_companies(tickers.values(), query, limit=limit)
        if exact:
            found = [exact] + [c for c in found if c != exact]
        return found[:limit]

    # ---- filings ---------------------------------------------------------

    async def list_filings(
        self, company: Company, forms: list[str] | None = None, limit: int = 20
    ) -> list[Filing]:
        data = await self._submissions(company)
        wanted = {f.upper() for f in forms} if forms else None
        out: list[Filing] = []
        for f in _filings_in(company, data["filings"]["recent"]):
            if wanted and f.form.upper() not in wanted:
                continue
            out.append(f)
            if len(out) >= limit:
                break
        return out

    async def _submissions(self, company: Company) -> dict[str, Any]:
        return await self._get(f"{SEC_DATA}/submissions/CIK{company.cik10}.json", as_json=True)

    async def get_filing(self, company: Company, accession_number: str) -> Filing:
        # Prolific filers (banks issuing structured notes) file tens of thousands
        # of documents, so scan every recent row, then EDGAR's older pages.
        data = await self._submissions(company)
        for f in _filings_in(company, data["filings"]["recent"]):
            if f.accession_number == accession_number:
                return f
        for page in data["filings"].get("files", []):
            table = await self._get(f"{SEC_DATA}/submissions/{page['name']}", as_json=True)
            for f in _filings_in(company, table):
                if f.accession_number == accession_number:
                    return f
        raise EdgarError(f"Filing {accession_number} not found among the filings of {company.name}")

    async def latest_filing(self, company: Company, form: str) -> Filing:
        filings = await self.list_filings(company, forms=[form], limit=1)
        if not filings:
            raise EdgarError(f"{company.name} has no recent {form} filing")
        return filings[0]

    async def filing_html(self, filing: Filing) -> str:
        return await self._get(filing.url, as_json=False)

    # ---- XBRL ------------------------------------------------------------

    async def company_concept(
        self, company: Company, concept: str, taxonomy: str = "us-gaap"
    ) -> dict[str, Any]:
        url = f"{SEC_DATA}/api/xbrl/companyconcept/CIK{company.cik10}/{taxonomy}/{concept}.json"
        return await self._get(url, as_json=True)


_WORD = re.compile(r"[a-z0-9]+")


def search_companies(companies: Any, query: str, limit: int = 10) -> list[Company]:
    """Rank companies by how well their name covers the query words."""
    q_words = _WORD.findall(query.lower())
    if not q_words:
        return []
    scored: list[tuple[float, Company]] = []
    for c in companies:
        name = c.name.lower()
        words = set(_WORD.findall(name))
        hits = sum(1 for w in q_words if w in words or any(x.startswith(w) for x in words))
        if hits == 0:
            continue
        score = hits / len(q_words) + (0.5 if name.startswith(q_words[0]) else 0) - len(words) * 0.01
        scored.append((score, c))
    scored.sort(key=lambda s: -s[0])
    return [c for _, c in scored[:limit]]


def _filings_in(company: Company, table: dict[str, list[Any]]):
    """Rows of a submissions table (column lists) as Filing objects, newest first."""
    for i, form in enumerate(table["form"]):
        yield Filing(
            cik=company.cik,
            accession_number=table["accessionNumber"][i],
            form=form,
            filing_date=table["filingDate"][i],
            report_date=table["reportDate"][i],
            primary_document=table["primaryDocument"][i],
            description=table["primaryDocDescription"][i],
        )
