"""Core data models shared by every finder, enricher and the DSPy program."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Literal, Optional

AccessModel = Literal["oa", "hybrid", "subscription", "unknown"]


def errmsg(ex: BaseException, limit: int = 160) -> str:
    """First line of an error's message, or its type when the message is empty (never raises)."""
    lines = str(ex).strip().splitlines()
    return (lines[0][:limit] if lines else "") or type(ex).__name__


def concat_frames(frames):
    """pd.concat without pandas' FutureWarning about empty / all-empty tables."""
    import pandas as pd
    keep = [f.dropna(axis=1, how="all") for f in frames if f is not None and not f.empty]
    if not keep:
        return pd.DataFrame()
    return keep[0].copy() if len(keep) == 1 else pd.concat(keep, ignore_index=True)


def norm_issn(issn: str | None) -> str | None:
    """'1234567x', '1234-567X ' -> '1234-567X'. Returns None if not an ISSN."""
    if not issn:
        return None
    s = re.sub(r"[^0-9Xx]", "", str(issn)).upper()
    if len(s) == 7 and s.isdigit():  # SCImago sometimes drops a leading zero
        s = "0" + s
    if len(s) != 8:
        return None
    return f"{s[:4]}-{s[4:]}"


def norm_doi(doi: str | None) -> str:
    d = (doi or "").strip().lower()
    return re.sub(r"^(https?://)?(dx\.)?doi\.org/|^doi:\s*", "", d)


def norm_title(title: str | None) -> str:
    t = (title or "").lower().replace("&", "and")
    t = re.sub(r"^the\s+", "", t)
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


@dataclass
class Manuscript:
    title: str
    abstract: str = ""
    keywords: list[str] = field(default_factory=list)
    full_text: str = ""  # optional; only an excerpt is ever sent to the LM

    def text(self, max_chars: int = 6000) -> str:
        parts = [self.title, self.abstract, "; ".join(self.keywords)]
        if self.full_text:
            parts.append(self.full_text[: max(0, max_chars - sum(map(len, parts)))])
        return "\n\n".join(p for p in parts if p)


@dataclass
class Evidence:
    """Why a finder proposed a journal."""
    finder: str                 # e.g. "openalex", "crossref:wiley", "elsevier-jf-import"
    score: float = 0.0          # finder-native relevance, normalised to 0..1 where possible
    rank: Optional[int] = None  # position in that finder's list (1 = best)
    similar_titles: list[str] = field(default_factory=list)


@dataclass
class Journal:
    title: str
    issn_l: Optional[str] = None
    issns: list[str] = field(default_factory=list)
    publisher: Optional[str] = None
    homepage: Optional[str] = None
    openalex_id: Optional[str] = None

    # access & cost
    access: AccessModel = "unknown"
    in_doaj: Optional[bool] = None
    apc_usd: Optional[float] = None

    # quality
    sjr_quartile: Optional[str] = None      # "Q1".."Q4" (SCImago best quartile)
    sjr: Optional[float] = None
    citescore: Optional[float] = None
    impact_factor: Optional[float] = None   # only if the user supplies it (JCR is licensed)
    jif_quartile: Optional[str] = None      # JCR quartile, from a publisher list / your table
    wos_index: Optional[str] = None         # SCIE / SSCI / ESCI
    two_yr_mean_citedness: Optional[float] = None
    h_index: Optional[int] = None
    indexed_in: set[str] = field(default_factory=set)  # {"scopus","wos","doaj"}

    # speed & selectivity (publisher-reported, medians in days)
    days_to_first_decision: Optional[float] = None
    days_to_acceptance: Optional[float] = None
    days_to_publication: Optional[float] = None        # acceptance -> publication
    days_submission_to_publication: Optional[float] = None  # DOAJ's measure (submission -> publication)
    acceptance_rate: Optional[float] = None  # 0..1

    # author-reported (SciRev) — kept apart from publisher figures
    scirev_first_round_days: Optional[float] = None
    scirev_total_days: Optional[float] = None
    scirev_immediate_reject_days: Optional[float] = None
    scirev_n: Optional[int] = None
    scirev_url: Optional[str] = None

    # scope
    scope: str = ""
    topics: list[str] = field(default_factory=list)

    # provenance
    evidence: list[Evidence] = field(default_factory=list)
    field_sources: dict[str, str] = field(default_factory=dict)  # field -> where the value came from
    reported: dict[str, str] = field(default_factory=dict)       # field -> value exactly as the source wrote it

    # filled by the ranker
    fit_score: Optional[float] = None       # 0..1 from the DSPy judge
    fit_rationale: str = ""
    desk_reject_risk: Optional[str] = None
    final_score: Optional[float] = None

    @property
    def key(self) -> str:
        return self.issn_l or (self.issns[0] if self.issns else None) or "t:" + norm_title(self.title)

    def set(self, name: str, value, source: str, overwrite: bool = False) -> None:
        """Set a field only if empty (or overwrite=True) and record provenance."""
        if value is None or value == "" or value == []:
            return
        cur = getattr(self, name)
        if overwrite or cur is None or cur == "" or cur == [] or cur == "unknown":
            setattr(self, name, value)
            self.field_sources[name] = source

    SOURCED = ("acceptance_rate", "days_to_first_decision", "days_to_acceptance", "days_to_publication",
               "days_submission_to_publication",
               "apc_usd", "access", "sjr_quartile", "jif_quartile", "impact_factor", "citescore", "scirev_first_round_days")

    def to_row(self) -> dict:
        from .provenance import label
        d = asdict(self)
        for f in self.SOURCED:
            d[f"{f}_source"] = label(self.field_sources.get(f)) if getattr(self, f) not in (None, "unknown") else ""
            if f in self.reported and getattr(self, f) is not None:
                d[f"{f}_as_published"] = self.reported[f]
        d.pop("reported", None)
        d["indexed_in"] = ",".join(sorted(self.indexed_in))
        d["issns"] = ",".join(self.issns)
        d["topics"] = "; ".join(self.topics[:8])
        d["finders"] = ",".join(sorted({e.finder for e in self.evidence}))
        d["n_finders"] = len({e.finder.split(":")[0] for e in self.evidence})
        d.pop("evidence")
        d.pop("field_sources")
        d.pop("scope")
        return d


@dataclass
class Filters:
    access: set[AccessModel] = field(default_factory=lambda: {"oa", "hybrid", "subscription", "unknown"})
    quartiles: set[str] = field(default_factory=lambda: {"Q1", "Q2", "Q3", "Q4", None})
    quartile_basis: str = "sjr"  # "sjr" (SCImago), "jif" (JCR), or "best" (better of the two)
    max_apc_usd: Optional[float] = None
    max_days_first_decision: Optional[float] = None
    max_days_acceptance: Optional[float] = None
    min_acceptance_rate: Optional[float] = None
    publishers: set[str] = field(default_factory=set)       # empty = any (case-insensitive substring)
    exclude_publishers: set[str] = field(default_factory=set)
    require_indexing: set[str] = field(default_factory=set)  # e.g. {"scopus"}
    keep_unknown: bool = True  # keep journals whose value for a filtered metric is missing

    def quartile_of(self, j: Journal) -> str | None:
        if self.quartile_basis == "jif":
            return j.jif_quartile
        if self.quartile_basis == "best":
            qs = [q for q in (j.sjr_quartile, j.jif_quartile) if q]
            return min(qs) if qs else None
        return j.sjr_quartile

    def passes(self, j: Journal) -> tuple[bool, str]:
        def unknown_ok(v):
            return v is None and self.keep_unknown

        if j.access not in self.access:
            return False, f"access is {j.access}, not one you selected"
        q = self.quartile_of(j)
        if q not in self.quartiles and not (q is None and self.keep_unknown):
            return False, ("quartile unknown (missing data not kept)" if q is None else f"quartile {q} not selected")
        if self.max_apc_usd is not None and j.access == "oa" and not unknown_ok(j.apc_usd):
            if j.apc_usd is None or j.apc_usd > self.max_apc_usd:
                return False, ("APC unknown" if j.apc_usd is None else f"APC ${j.apc_usd:,.0f} above limit")
        for attr, lim, op in [
            ("days_to_first_decision", self.max_days_first_decision, "max"),
            ("days_to_acceptance", self.max_days_acceptance, "max"),
            ("acceptance_rate", self.min_acceptance_rate, "min"),
        ]:
            if lim is None:
                continue
            v = getattr(j, attr)
            if unknown_ok(v):
                continue
            if v is None or (op == "max" and v > lim) or (op == "min" and v < lim):
                return False, (f"{attr.replace('_', ' ')} unknown" if v is None else f"{attr.replace('_', ' ')} = {v:g} outside limit")
        pub = (j.publisher or "").lower()
        if self.publishers and not any(p.lower() in pub for p in self.publishers):
            return False, f"publisher {j.publisher} not selected"
        if any(p.lower() in pub for p in self.exclude_publishers):
            return False, f"publisher {j.publisher} excluded"
        if self.require_indexing and not self.require_indexing <= j.indexed_in:
            return False, f"not indexed in {sorted(self.require_indexing - j.indexed_in)}"
        return True, ""
