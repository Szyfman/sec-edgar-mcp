from sec_edgar_mcp.financials import resolve_metric, series_from_concept
from sec_edgar_mcp.search import SectionIndex, chunk_sections
from sec_edgar_mcp.sections import Section

SECTIONS = {
    "1": Section(
        "1", "Business", "We design smartphones and wearables.\nOur services include cloud storage."
    ),
    "1A": Section(
        "1A",
        "Risk Factors",
        "Manufacturing is concentrated in China and new tariffs could raise costs.\n"
        "Cybersecurity incidents could disrupt operations.",
    ),
}


class FakeEmbedder:
    """Two-dimensional 'meaning': [about trade, about security]."""

    def embed(self, texts):
        out = []
        for t in texts:
            low = t.lower()
            out.append(
                [
                    float(any(w in low for w in ("tariff", "trade", "china", "import"))),
                    float(any(w in low for w in ("cyber", "hack", "breach"))),
                ]
            )
        return out


def test_chunks_stay_inside_sections_and_cap_size():
    chunks = chunk_sections({"1A": Section("1A", "Risk", "x" * 3200)}, max_chars=1500)
    assert [len(c.text) for c in chunks] == [1500, 1500, 200]
    assert {c.item for c in chunks} == {"1A"}


def test_long_paragraphs_split_at_sentence_ends():
    para = " ".join(f"Sentence number {i} explains one risk." for i in range(100))
    chunks = chunk_sections({"1A": Section("1A", "Risk", para)}, max_chars=300)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.text.startswith("Sentence") and c.text.endswith("risk.") for c in chunks)


def test_bm25_finds_keyword_match():
    idx = SectionIndex(chunk_sections(SECTIONS, max_chars=60))
    hits = idx.search("tariffs china", k=1)
    assert idx.mode == "BM25"
    assert hits[0].chunk.item == "1A"
    assert "tariffs" in hits[0].chunk.text


def test_hybrid_uses_dense_ranking_for_paraphrase():
    idx = SectionIndex(chunk_sections(SECTIONS, max_chars=60), embedder=FakeEmbedder())
    # No keyword overlap with "Cybersecurity incidents...", but the meaning matches.
    hits = idx.search("hack breach", k=1)
    assert idx.mode.startswith("hybrid")
    assert hits[0].chunk.text.startswith("Cybersecurity")


def test_item_filter():
    idx = SectionIndex(chunk_sections(SECTIONS, max_chars=60))
    assert all(h.chunk.item == "1" for h in idx.search("cloud services", items={"1"}))


def _fact(start, end, val, form, filed, frame=None):
    f = {
        "start": start,
        "end": end,
        "val": val,
        "form": form,
        "filed": filed,
        "accn": "x",
        "fy": 2026,
        "fp": "FY",
    }
    if frame:
        f["frame"] = frame
    return f


def test_annual_series_dedupes_and_prefers_latest_filing():
    data = {
        "units": {
            "USD": [
                _fact("2024-01-01", "2024-12-31", 100, "10-K", "2025-02-01", frame="CY2024"),
                _fact("2024-01-01", "2024-12-31", 101, "10-K", "2026-02-01"),  # restated next year
                _fact("2025-01-01", "2025-12-31", 120, "10-K", "2026-02-01", frame="CY2025"),
                _fact("2025-10-01", "2025-12-31", 30, "10-K", "2026-02-01"),  # a quarter inside a 10-K
            ]
        }
    }
    rows = series_from_concept(data, "annual", 5)
    assert [(r["period_end"], r["value"], r["frame"]) for r in rows] == [
        ("2025-12-31", 120, "CY2025"),
        ("2024-12-31", 101, "CY2024"),
    ]


def test_quarterly_series_keeps_three_month_values():
    data = {
        "units": {
            "USD": [
                _fact("2026-07-01", "2026-09-30", 15, "10-Q", "2026-11-01"),
                _fact("2026-01-01", "2026-09-30", 45, "10-Q", "2026-11-01"),  # year to date
            ]
        }
    }
    rows = series_from_concept(data, "quarterly", 5)
    assert [r["value"] for r in rows] == [15]


def test_resolve_metric_aliases_and_raw_concepts():
    assert resolve_metric("Net Income") == ["NetIncomeLoss", "ProfitLoss"]
    assert resolve_metric("us-gaap:InventoryNet") == ["InventoryNet"]
