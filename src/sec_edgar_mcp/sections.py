"""Turn a filing's HTML into clean text and split 10-K / 10-Q filings into Items."""

from __future__ import annotations

import re
from dataclasses import dataclass

from selectolax.lexbor import LexborHTMLParser as HTMLParser

# Standard 10-K items, in order, with their official titles.
TEN_K_ITEMS: dict[str, str] = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": (
        "Market for Registrant's Common Equity, Related Stockholder Matters "
        "and Issuer Purchases of Equity Securities"
    ),
    "6": "[Reserved]",
    "7": "Management's Discussion and Analysis of Financial Condition and Results of Operations",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants on Accounting and Financial Disclosure",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners and Management and Related Stockholder Matters",
    "13": "Certain Relationships and Related Transactions, and Director Independence",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibit and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}

_BLOCK_END = re.compile(r"(?i)(</(?:p|div|tr|li|h[1-6]|table|section)>|<br\s*/?>)")
_CELL_END = re.compile(r"(?i)</t[dh]>")
_HIDDEN_XBRL = re.compile(r"(?is)<ix:header>.*?</ix:header>")
_SPACES = re.compile(r"[ \t\u00a0\u2002\u2003\u2009\u200b]+")
_ITEM_HEADING = re.compile(r"^\s*ITEM\s*(\d{1,2}[A-C]?)\s*[.:\-\u2013\u2014]?\s*(.{0,160})$", re.IGNORECASE)


def html_to_text(html: str) -> str:
    """Readable plain text: one line per block, table cells joined by ' | '."""
    html = _HIDDEN_XBRL.sub("", html)
    html = _BLOCK_END.sub(lambda m: m.group(0) + "\n", html)
    html = _CELL_END.sub(lambda m: m.group(0) + " | ", html)
    tree = HTMLParser(html)
    for node in tree.css("script, style, head"):
        node.decompose()
    root = tree.body or tree.root
    raw = root.text(separator="") if root else ""
    lines = []
    for line in raw.splitlines():
        line = _SPACES.sub(" ", line).strip().strip("|").strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


@dataclass
class Section:
    item: str
    title: str
    text: str

    @property
    def n_chars(self) -> int:
        return len(self.text)


def split_items(text: str) -> dict[str, Section]:
    """Split a 10-K or 10-Q's text into Items.

    Item headings appear in the table of contents, where the section starts,
    and in some filings as a running header on every page ("PART I / Item 1A").
    Consecutive headings of the same item are merged into one run, a run ends
    at the next heading of a different item, and for each item the longest
    run wins. That drops the table of contents and keeps the real section.
    """
    lines = text.split("\n")
    heads: list[tuple[int, str, str]] = []
    for i, line in enumerate(lines):
        m = _ITEM_HEADING.match(line)
        if not m:
            continue
        item = m.group(1).upper()
        rest = m.group(2).strip(" .|")
        if item not in TEN_K_ITEMS:
            continue
        # A heading names the item; a sentence that only mentions it reads on.
        if len(rest) > 140 or rest.endswith(","):
            continue
        if rest.startswith(","):  # running header such as "Item 1B, 1C"
            rest = ""
        heads.append((i, item, rest))

    runs: list[tuple[str, int, int, str]] = []  # item, start, end, title
    k = 0
    while k < len(heads):
        start, item, title = heads[k]
        j = k + 1
        while j < len(heads) and heads[j][1] == item:
            if not title and heads[j][2]:
                title = heads[j][2]
            j += 1
        end = heads[j][0] if j < len(heads) else len(lines)
        runs.append((item, start, end, title))
        k = j

    best: dict[str, tuple[int, int, str, int]] = {}
    for item, start, end, title in runs:
        size = sum(len(x) for x in lines[start + 1 : end])
        if item not in best or size > best[item][3]:
            best[item] = (start, end, title, size)

    sections: dict[str, Section] = {}
    for item, (start, end, title, _) in best.items():
        kept = []
        for x in lines[start + 1 : end]:
            if _is_page_furniture(x):
                continue
            m = _ITEM_HEADING.match(x)
            if m and m.group(1).upper() == item:  # the same heading repeated
                continue
            kept.append(x)
        body = "\n".join(kept).strip()
        if len(body) < 40:
            continue
        if not title or title.isdigit():
            title = TEN_K_ITEMS[item]
        sections[item] = Section(item=item, title=title, text=body)
    order = list(TEN_K_ITEMS)
    return dict(sorted(sections.items(), key=lambda kv: order.index(kv[0])))


_FURNITURE = re.compile(r"(?i)^(?:part\s+[iv]+|item\s*\d{1,2}[a-c]?\.?|\d{1,3}|page\s+\d+)$")


def _is_page_furniture(line: str) -> bool:
    """Running headers and page numbers that interrupt a section's text."""
    return bool(_FURNITURE.match(line.strip()))


def normalize_item(item: str) -> str:
    """Accept 'Item 1A', '1a', 'risk factors' and return the item key ('1A')."""
    s = item.strip()
    s = re.sub(r"(?i)^item\s*", "", s).strip(" .").upper()
    if s in TEN_K_ITEMS:
        return s
    low = item.strip().lower()
    for key, title in TEN_K_ITEMS.items():
        if low and low in title.lower():
            return key
    raise ValueError(f"Unknown 10-K item {item!r}. Use a number such as '1A' or '7'.")
