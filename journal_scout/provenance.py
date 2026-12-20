"""Where a number came from, and how much to trust it.

Every metric value in Journal Scout carries a source key (Journal.field_sources). This
module turns that key into a readable label plus a reliability class:

  publisher-reported   the publisher's own figure (journal finder, homepage, catalogue, DOAJ entry)
  computed             calculated by Journal Scout from article dates (Crossref), with sample size
  author-reported      SciRev: experiences submitted by individual authors; small, self-selected samples
  your data            a table you supplied (e.g. JCR export, IEEE title list)
  index                citation databases (SCImago, OpenAlex, Scopus)
  heuristic            an inference (e.g. hybrid OA guessed from the share of OA papers)
"""
from __future__ import annotations

import re

RULES = [
    (r"^elsevier-jf", "Elsevier Journal Finder", "publisher-reported"),
    (r"^wiley-jf", "Wiley Journal Finder", "publisher-reported"),
    (r"^springer-jf", "Springer Nature Journal Finder", "publisher-reported"),
    (r"^ieee-jf", "IEEE Publication Recommender", "publisher-reported"),
    (r"^other-finder", "Publisher finder (imported)", "publisher-reported"),
    (r"-jf$", "Publisher journal finder", "publisher-reported"),
    (r"^homepage", "Journal homepage", "publisher-reported"),
    (r"^catalogue", "Publisher catalogue page", "publisher-reported"),
    (r"^doaj", "DOAJ entry (declared by publisher)", "publisher-reported"),
    (r"^crossref dates", "Computed from Crossref received/accepted/published dates", "computed"),
    (r"^scirev", "SciRev author reports", "author-reported"),
    (r"^store:", "Earlier finder result (saved)", "publisher-reported"),
    (r"^table:", "Your table", "your data"),
    (r"^scimago", "SCImago Journal Rank", "index"),
    (r"^scopus", "Scopus", "index"),
    (r"heuristic", "Inferred by Journal Scout", "heuristic"),
    (r"^openalex", "OpenAlex", "index"),
]


def describe(source: str | None) -> tuple[str, str]:
    s = (source or "").strip()
    if not s:
        return "", ""
    if " <- " in s:  # a value read from a file that recorded its own origin
        outer, inner = s.split(" <- ", 1)
        via = f" (via {outer.removeprefix('table:')})"
        tag = re.search(r"\s*\[([^\]]+)\]\s*$", inner)  # an exported label keeps its [reliability] tag
        if tag:
            return inner[: tag.start()] + via, tag.group(1)
        lab, rel = describe(inner)
        return (lab if rel != "unknown" else inner) + via, (rel if rel != "unknown" else "as recorded in your table")
    for pat, label, rel in RULES:
        if re.search(pat, s, re.I):
            extra = ""
            if (m := re.search(r"\(n=(\d+)\)", s)):
                extra = f" (n={m.group(1)})"
            if s.startswith("table:"):
                label = f"Your table {s[6:]}"
            if s.startswith("store:"):
                inner, _ = describe(s[6:])
                label = f"{inner} (saved {s.split('@')[-1]})" if "@" in s else inner
            return label + extra, rel
    return s, "unknown"


def label(source: str | None) -> str:
    lab, rel = describe(source)
    return f"{lab} [{rel}]" if lab else ""
