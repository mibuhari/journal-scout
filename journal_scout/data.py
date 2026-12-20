"""Build training / evaluation examples for DSPy from papers whose journal is known.

The gold label is the journal a paper was really published in. To avoid leakage
the example carries `exclude_work_ids` (the paper itself) and `before_date`
(only papers published earlier may be used as evidence).
"""
from __future__ import annotations

import random
from pathlib import Path

import dspy
import pandas as pd

from .http import Http
from .models import norm_issn

INPUTS = ("title", "abstract", "before_date", "exclude_work_ids", "exclude_dois")


def abstract_from_inverted(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = [(p, w) for w, ps in inv.items() for p in ps]
    return " ".join(w for _, w in sorted(pos))


def openalex_examples(seed_issns: list[str], per_journal: int = 8, years=(2023, 2025),
                      http: Http | None = None, seed: int = 0) -> list[dspy.Example]:
    """Sample recent articles (with abstracts) from journals you consider relevant to your
    field. Include near-miss journals too, so the judge learns to tell them apart."""
    import os
    http = http or Http()
    secret = {"api_key": os.environ["OPENALEX_API_KEY"]} if os.environ.get("OPENALEX_API_KEY") else None
    out = []
    for issn in seed_issns:
        issn = norm_issn(issn)
        data = http.get_json("https://api.openalex.org/works", {
            "filter": f"primary_location.source.issn:{issn},type:article,has_abstract:true,"
                      f"from_publication_date:{years[0]}-01-01,to_publication_date:{years[1]}-12-31",
            "per_page": 50, "sample": 50, "seed": seed,
            "select": "id,doi,title,publication_date,abstract_inverted_index,primary_location",
        }, secret_params=secret)
        works = [w for w in data.get("results", []) if w.get("title") and w.get("abstract_inverted_index")]
        random.Random(seed).shuffle(works)
        for w in works[:per_journal]:
            src = (w.get("primary_location") or {}).get("source") or {}
            out.append(dspy.Example(
                title=w["title"], abstract=abstract_from_inverted(w["abstract_inverted_index"]),
                before_date=w.get("publication_date"), exclude_work_ids=(w["id"],),
                exclude_dois=(w.get("doi") or "",),
                journal=src.get("display_name"), openalex_source_id=src.get("id"),
                issns=[x for x in (norm_issn(i) for i in (src.get("issn") or [issn])) if x],
            ).with_inputs(*INPUTS))
    random.Random(seed).shuffle(out)
    return out


def csv_examples(path: str | Path) -> list[dspy.Example]:
    """Your own labelled papers: columns title, abstract, journal, issn[, publication_date, doi]."""
    df = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_excel(path)
    out = []
    for r in df.fillna("").to_dict("records"):
        out.append(dspy.Example(
            title=r["title"], abstract=r["abstract"], before_date=r.get("publication_date") or None,
            exclude_work_ids=(), exclude_dois=(str(r.get("doi", "")).lower(),),
            journal=r.get("journal"), openalex_source_id=None,
            issns=[x for x in (norm_issn(i) for i in str(r.get("issn", "")).split(",")) if x],
        ).with_inputs(*INPUTS))
    return out
