# sec-edgar-mcp

An [MCP](https://modelcontextprotocol.io) server that lets AI agents read US public-company filings from SEC EDGAR. It finds companies and lists filings. It splits 10-K and 10-Q filings into their Items (Risk Factors, MD&A, …) and searches inside a filing with hybrid BM25 + dense retrieval. It also returns reported financials from XBRL data. Every result cites the filing and the Item it came from.

It works with Claude Desktop, Claude Code, Cursor and any other MCP client, over stdio or streamable HTTP. No API key is needed: EDGAR is free and public.

## Tools

| Tool | What it does |
|---|---|
| `find_company` | Look up companies by ticker or name, and get their CIK |
| `list_filings` | List recent filings, filtered by form type (10-K, 10-Q, 8-K, …), with accession numbers and links |
| `get_filing_outline` | List the Items found in a 10-K or 10-Q, with titles and lengths |
| `get_filing_section` | Read one Item as clean text, paged for long sections |
| `search_filing` | Find the passages that best match a question inside one filing, optionally limited to some Items |
| `get_financial_metric` | Get a reported metric over time (revenue, net income, EPS, cash flow, …) from XBRL company facts |

The server also provides:

- **Resource template** `edgar://{ticker}/{accession_number}/{item}`: one Item as a document.
- **Prompts:**
  - `compare_risk_factors`: risk factors that are new, removed or changed between the two latest 10-Ks.
  - `company_brief`: a one-page brief with citations.

All tools are read-only and carry `readOnlyHint` annotations.

## Quick start

The SEC asks automated clients to identify themselves. Set `SEC_EDGAR_USER_AGENT` to your name and email.

**Claude Desktop / Claude Code** (`claude_desktop_config.json` or `.mcp.json`):

```json
{
  "mcpServers": {
    "sec-edgar": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/Szyfman/sec-edgar-mcp[vector]", "sec-edgar-mcp"],
      "env": { "SEC_EDGAR_USER_AGENT": "Your Name you@example.com" }
    }
  }
}
```

Leave out `[vector]` for a lighter install that uses BM25 search only.

**Local development**

```bash
uv sync --all-extras
export SEC_EDGAR_USER_AGENT="Your Name you@example.com"
uv run mcp dev src/sec_edgar_mcp/server.py      # MCP Inspector
uv run sec-edgar-mcp --transport streamable-http --port 8000   # HTTP on /mcp
```

Then ask your agent things like:

> What new risk factors did NVIDIA add in its latest 10-K? Quote them.
> Compare Apple's and Microsoft's revenue over the last three fiscal years.

## How it works

```
MCP client ──stdio / HTTP──▶ server.py (6 tools, 1 resource template, 2 prompts)
                                │
                ┌───────────────┼───────────────────┐
           edgar.py        sections.py          search.py           financials.py
   rate-limited client   HTML → text →     chunking → BM25 +      metric aliases →
   (≤10 req/s, retries,  Item splitter     dense embeddings,      XBRL concepts,
    cache, User-Agent)                     fused with RRF         period dedupe
```

- **Fair access.** At most 10 requests per second (the SEC's limit), a declared User-Agent, backoff on 429 and 5xx responses, and an in-memory cache. Parsed filings are kept in an LRU, so follow-up questions about the same filing cost no extra requests.
- **Item splitting.**
  - Each Item heading appears in the table of contents and at the start of its section. Some filers (Microsoft, for example) also repeat it as a running header on every page.
  - The splitter merges consecutive headings of the same Item, ends a run at the next different Item, and keeps the longest run for each Item. That drops the table of contents and stitches multi-page sections back together.
  - Page numbers and running headers are removed from the text.
- **Hybrid search.**
  - Sections are chunked at about 1,500 characters. Chunks never cross an Item boundary, and long paragraphs are cut at sentence ends.
  - BM25 always runs. With the `vector` extra, local [fastembed](https://github.com/qdrant/fastembed) embeddings (`bge-small-en-v1.5`, CPU, no API key) rank the chunks by meaning too.
  - The two rankings are merged with reciprocal rank fusion. A chunk with no keyword match gets no BM25 vote.
  - Vectors are computed on a filing's first search, not when it is opened.
- **Financials.**
  - Friendly names map to one or more us-gaap concepts; for example, revenue is tagged several different ways.
  - Annual values are kept only when they cover about a full year, and quarterly values only when they cover about three months.
  - When a period was reported more than once (later filings repeat earlier years, sometimes restated), the latest filing wins.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `SEC_EDGAR_USER_AGENT` | (required) | `Name email` sent to the SEC |
| `SEC_EDGAR_EMBEDDINGS` | `1` | `0` turns dense retrieval off (BM25 only) |
| `PORT` | `8000` | Port for `--transport streamable-http` |

## Tests

```bash
uv run pytest        # offline: EDGAR is mocked with respx
uv run ruff check .
```

The tests run every tool through a real MCP client in-process. They cover the Item splitter (table of contents, running headers), BM25 and hybrid ranking, sentence-aware chunking, and XBRL period dedupe.

## Roadmap

- [ ] Retrieval eval set: about 50 questions with known answers across sectors, measuring Recall@5 for BM25 vs hybrid, with results published here
- [ ] Publish to PyPI (`uvx sec-edgar-mcp`) and the MCP Registry
- [ ] Public demo on Cloud Run (streamable HTTP, stateless)
- [ ] Full-text search across all filings (EDGAR FTS)
- [ ] 8-K item parsing and filing-to-filing diff tool

## License

MIT
