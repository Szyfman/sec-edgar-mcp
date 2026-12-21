"""Score search_filing's retrieval on eval/questions.jsonl.

Compares three rankings over the same chunks of each pinned filing:
BM25 alone, dense embeddings alone, and the hybrid (RRF) the server uses.

    SEC_EDGAR_USER_AGENT="Your Name you@example.com" uv run --extra vector python eval/run_eval.py

Filings are downloaded once into eval/.cache, so later runs work offline.
Writes eval/results.json and prints a Markdown table.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path

from sec_edgar_mcp.edgar import EdgarClient
from sec_edgar_mcp.evaluation import Question, first_relevant_rank, is_relevant, load_questions, score
from sec_edgar_mcp.search import Chunk, SectionIndex, _cosine, chunk_sections, default_embedder
from sec_edgar_mcp.sections import html_to_text, split_items

HERE = Path(__file__).parent
K = 10


async def fetch_html(client: EdgarClient, q: Question, cache: Path) -> str:
    path = cache / f"{q.accession_number}.html"
    if not path.exists():
        company = await client.resolve_company(q.ticker)
        filing = await client.get_filing(company, q.accession_number)
        path.write_text(await client.filing_html(filing))
    return path.read_text()


def dense_ranking(index: SectionIndex, query: str, k: int) -> list[Chunk]:
    vectors = index._dense_vectors()
    assert vectors is not None and index.embedder is not None
    qv = index.embedder.embed([query])[0]
    sims = [_cosine(qv, v) for v in vectors]
    order = sorted(range(len(sims)), key=lambda i: -sims[i])
    return [index.chunks[i] for i in order[:k]]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=HERE / "questions.jsonl", type=Path)
    ap.add_argument("--out", default=HERE / "results.json", type=Path)
    args = ap.parse_args()

    questions = load_questions(args.questions)
    cache = HERE / ".cache"
    cache.mkdir(exist_ok=True)
    embedder = default_embedder()
    if embedder is None:
        raise SystemExit("Install the vector extra: uv run --extra vector python eval/run_eval.py")

    by_filing: dict[str, list[Question]] = defaultdict(list)
    for q in questions:
        by_filing[q.accession_number].append(q)

    client = EdgarClient()
    rows: dict[str, list[tuple[int | None, str | None, tuple[str, ...]]]] = defaultdict(list)
    per_question = []
    unanswerable = []
    try:
        for acc, qs in by_filing.items():
            html = await fetch_html(client, qs[0], cache)
            chunks = chunk_sections(split_items(html_to_text(html)))
            lexical = SectionIndex(chunks)
            hybrid = SectionIndex(chunks, embedder)
            for q in qs:
                n_relevant = sum(is_relevant(c, q) for c in chunks)
                if not n_relevant:
                    unanswerable.append(q.id)
                    continue
                rankings = {
                    "bm25": [h.chunk for h in lexical.search(q.query, k=K)],
                    "dense": dense_ranking(hybrid, q.query, K),
                    "hybrid": [h.chunk for h in hybrid.search(q.query, k=K)],
                }
                record = {"id": q.id, "type": q.type, "relevant_chunks": n_relevant, "of_chunks": len(chunks)}
                for mode, ranked in rankings.items():
                    r = first_relevant_rank(ranked, q)
                    top = ranked[0].item if ranked else None
                    rows[mode].append((r, top, q.items))
                    rows[f"{mode}/{q.type}"].append((r, top, q.items))
                    record[mode] = r
                per_question.append(record)
            print(f"{qs[0].ticker:5} {acc}  {len(chunks)} chunks, {len(qs)} questions", flush=True)
    finally:
        await client.aclose()

    if unanswerable:
        raise SystemExit(f"No chunk matches the label of: {', '.join(unanswerable)}")

    summary = {key: score(r).as_dict() for key, r in sorted(rows.items())}
    args.out.write_text(json.dumps({"k": K, "summary": summary, "questions": per_question}, indent=1) + "\n")

    print("\n| Ranking | Questions | Hit@1 | Hit@5 | MRR@10 | Item@1 |")
    print("|---|---|---|---|---|---|")
    for key, s in summary.items():
        cells = " | ".join(f"{s[m]:.2f}" for m in ("hit@1", "hit@5", "mrr@10", "item@1"))
        print(f"| {key} | {s['n']} | {cells} |")


if __name__ == "__main__":
    asyncio.run(main())
