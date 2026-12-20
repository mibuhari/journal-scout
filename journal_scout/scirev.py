"""SciRev (scirev.org): review experiences reported by authors.

These are *author-reported* figures: each journal page lists individual authors'
experiences (duration of first review round, total handling time, immediate-rejection
time, outcome). Journal Scout reports medians of those and how many reports they rest
on (n). Samples are small and self-selected, so they are kept apart from publishers'
own figures and labelled "author-reported".

Only journal pages are read (scirev.org/journal/<name>/); robots.txt is honoured
(the /search/ page is disallowed for programs, so it is not used).
"""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from io import StringIO
from urllib import robotparser

import pandas as pd

from .http import Http

BASE = "https://scirev.org"
UA = "journal-scout"


def slug(title: str) -> str:
    t = title.lower().replace("&", "and").replace("'", "").replace("’", "")
    t = re.sub(r"\(.*?\)", "", t)
    return re.sub(r"[^a-z0-9]+", "-", t).strip("-")


@dataclass
class SciRevStats:
    url: str
    n_reports: int = 0
    first_round_days: float | None = None      # median, author-reported
    total_handling_days: float | None = None   # median
    immediate_rejection_days: float | None = None
    n_accepted: int = 0
    n_rejected: int = 0
    n_first_round: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def source(self) -> str:
        return f"scirev (n={self.n_first_round or self.n_reports})"


def _days(v) -> float | None:
    s = str(v).strip().lower()
    m = re.search(r"(\d+(?:[.,]\d+)?)", s)
    if not m or s in ("n/a", "nan", "-"):
        return None
    x = float(m.group(1).replace(",", "."))
    if "week" in s or "wk" in s:
        x *= 7
    elif "month" in s:
        x *= 30.4
    elif "day" not in s:
        x *= 7  # SciRev's default unit is weeks
    return round(x, 1)


def _html_to_text(html: str) -> str:
    try:
        import lxml.html
        return lxml.html.fromstring(html).text_content()
    except Exception:
        return re.sub(r"<[^>]+>", " ", html)


def parse_journal_page(html: str, url: str) -> SciRevStats:
    st = SciRevStats(url=url)
    first, total, imm, outcomes = [], [], [], []
    # 1) tables with SciRev's column labels
    try:
        tables = pd.read_html(StringIO(html))
    except Exception:
        tables = []
    for t in tables:
        cols = {str(c).lower(): c for c in t.columns}
        c1 = next((cols[c] for c in cols if "1st rev" in c or "first review" in c), None)
        if c1 is None:
            continue
        ct = next((cols[c] for c in cols if "handling" in c), None)
        ci = next((cols[c] for c in cols if "rejection" in c), None)
        co = next((cols[c] for c in cols if "outcome" in c), None)
        for r in t.to_dict("records"):
            first.append(_days(r[c1]))
            total.append(_days(r[ct]) if ct is not None else None)
            imm.append(_days(r[ci]) if ci is not None else None)
            outcomes.append(str(r[co]) if co is not None else "")
    # 2) "label: value" layout
    if not first:
        text = _html_to_text(html)
        for blk in re.split(r"(?=First review round)", text, flags=re.I)[1:]:
            m = re.search(r"First review round\s*:?\s*([\d.,]+\s*(?:weeks?|days?|months?)?)", blk, re.I)
            first.append(_days(m.group(1)) if m else None)
            m = re.search(r"Total handling time\s*:?\s*([\d.,]+\s*(?:weeks?|days?|months?)?)", blk, re.I)
            total.append(_days(m.group(1)) if m else None)
            m = re.search(r"Immediate rejection(?: time)?\s*:?\s*([\d.,]+\s*(?:weeks?|days?|months?)?)", blk, re.I)
            imm.append(_days(m.group(1)) if m else None)
            m = re.search(r"Outcome\s*:?\s*(Accepted|Rejected(?: \(im\.\))?|Withdrawn|Pending|\w+)", blk, re.I)
            outcomes.append(m.group(1) if m else "")
        if "editor has not yet provided" in text.lower():
            st.notes.append("no editor-provided data")
    st.n_reports = len(first)
    f = [x for x in first if x is not None]
    t_ = [x for x in total if x is not None]
    i_ = [x for x in imm if x is not None]
    st.n_first_round = len(f)
    st.first_round_days = round(statistics.median(f), 1) if f else None
    st.total_handling_days = round(statistics.median(t_), 1) if t_ else None
    st.immediate_rejection_days = round(statistics.median(i_), 1) if i_ else None
    st.n_accepted = sum(1 for o in outcomes if o.lower().startswith("accept"))
    st.n_rejected = sum(1 for o in outcomes if o.lower().startswith("reject"))
    return st


class SciRev:
    def __init__(self, http: Http | None = None):
        self.http = http or Http()
        self._robots = None

    def allowed(self, url: str) -> bool:
        if self._robots is None:
            rp = robotparser.RobotFileParser()
            try:
                rp.parse(self.http.get_text(BASE + "/robots.txt").splitlines())
            except Exception:
                rp.parse([])  # unreachable robots.txt: treat as no rules
            self._robots = rp
        return self._robots.can_fetch(UA, url)

    def lookup(self, title: str) -> SciRevStats | None:
        url = f"{BASE}/journal/{slug(title)}/"
        if not self.allowed(url):
            return None
        try:
            html = self.http.get_text(url)
        except Exception:
            return None
        st = parse_journal_page(html, url)
        return st if st.n_reports else None
