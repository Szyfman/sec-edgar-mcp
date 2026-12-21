import pytest

from sec_edgar_mcp.sections import html_to_text, normalize_item, split_items

FILLER = "Lorem ipsum risk sentence about operations and results. " * 5

TOC_STYLE = f"""
<html><body>
<ix:header><div>hidden xbrl data</div></ix:header>
<table><tr><td>Item 1.</td><td>Business</td><td>1</td></tr>
<tr><td>Item 1A.</td><td>Risk Factors</td><td>5</td></tr>
<tr><td>Item 7.</td><td>Management's Discussion</td><td>20</td></tr></table>
<p>Item 1. Business</p><p>We make widgets. {FILLER}</p>
<p>Item 1A. Risk Factors</p><p>Supply chain concentration in one region. {FILLER}</p>
<p>{FILLER}</p>
<p>Item 7. Management's Discussion and Analysis</p><p>Revenue grew. {FILLER}</p>
</body></html>
"""

RUNNING_HEADERS = f"""
<html><body>
<div>PART I</div><div>Item 1A</div><div>ITEM 1A. RISK FACTORS</div>
<p>First page of risks. {FILLER}</p>
<div>12</div><div>PART I</div><div>Item 1A</div>
<p>Second page of risks. {FILLER}</p>
<div>PART I</div><div>Item 1B, 1C</div><div>ITEM 1B. UNRESOLVED STAFF COMMENTS</div>
<p>None. {FILLER}</p>
</body></html>
"""


def test_html_to_text_drops_hidden_xbrl_and_keeps_blocks():
    text = html_to_text(TOC_STYLE)
    assert "hidden xbrl" not in text
    assert "Item 1. Business" in text.split("\n")


def test_split_items_skips_table_of_contents():
    sections = split_items(html_to_text(TOC_STYLE))
    assert list(sections) == ["1", "1A", "7"]
    assert sections["1A"].title == "Risk Factors"
    assert sections["1A"].text.startswith("Supply chain concentration")
    assert "Revenue grew" not in sections["1A"].text


def test_split_items_merges_running_page_headers():
    sections = split_items(html_to_text(RUNNING_HEADERS))
    risk = sections["1A"]
    assert risk.title == "RISK FACTORS"
    assert "First page" in risk.text and "Second page" in risk.text
    assert "PART I" not in risk.text and "\n12\n" not in risk.text
    assert sections["1B"].title == "UNRESOLVED STAFF COMMENTS"


@pytest.mark.parametrize(
    "raw,expected",
    [("1a", "1A"), ("Item 7", "7"), ("item 7A.", "7A"), ("risk factors", "1A"), ("Cybersecurity", "1C")],
)
def test_normalize_item(raw, expected):
    assert normalize_item(raw) == expected


def test_normalize_item_rejects_unknown():
    with pytest.raises(ValueError):
        normalize_item("Item 42")
