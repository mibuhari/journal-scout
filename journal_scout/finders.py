"""Finders: anything that turns a manuscript (or search queries derived from it)
into a ranked list of candidate journals.

Two families:

* Live finders that query open or keyed APIs for *similar published papers*
  and vote for the journals those papers appeared in. Restricting the search
  to one publisher (Crossref member filter) reproduces what each publisher's
  own "journal finder" does, but in a way that can be called from code.
* Import finders that read the results you got from a publisher's own finder
  website (Springer Nature's CSV export, or a table / list copied from
  Elsevier, Wiley, Taylor & Francis, ...). Those websites have no public API,
  so the toolkit ingests their output instead of scraping them.
"""
from __future__ import annotations

import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

import pandas as pd

from .http import Http
from .models import Evidence, Journal, Manuscript, norm_doi, norm_issn, norm_title

# Crossref member ids; these let one query stand in for a publisher's own finder.
CROSSREF_MEMBERS = {
    "elsevier": 78, "springer-nature": 297, "wiley": 311, "taylor-francis": 301,
    "sage": 179, "emerald": 140, "mdpi": 1968, "ieee": 263, "oup": 286, "cup": 56,
    "frontiers": 1965, "plos": 340, "de-gruyter": 374,
}


@dataclass
class SearchContext:
    queries: list[str]
    manuscript: Manuscript
    from_year: int | None = 2018
    before_date: str | None = None          # "YYYY-MM-DD": only use papers published before this (evaluation)
    exclude_work_ids: frozenset[str] = frozenset()  # e.g. the paper itself during evaluation
    exclude_dois: frozenset[str] = frozenset()


class Finder(Protocol):
    name: str

    def find(self, ctx: SearchContext, k: int = 30) -> list[Journal]: ...


def _rank_weight(rank: int) -> float:
    return 1.0 / math.log2(rank + 1)


def _vote(journals: dict[str, Journal], votes: dict[str, float], titles: dict[str, list[str]],
          finder: str, k: int) -> list[Journal]:
    if not votes:
        return []
    top = max(votes.values())
    ranked = sorted(votes, key=votes.get, reverse=True)[:k]
    out = []
    for i, key in enumerate(ranked, 1):
        j = journals[key]
        j.evidence.append(Evidence(finder=finder, score=votes[key] / top, rank=i, similar_titles=titles[key][:5]))
        out.append(j)
    return out


# --------------------------------------------------------------------------- OpenAlex
class OpenAlexFinder:
    """Searches ~250M works across all publishers; free. Set OPENALEX_API_KEY if you have one."""
    name = "openalex"
    BASE = "https://api.openalex.org"

    def __init__(self, http: Http | None = None, per_query: int = 50):
        self.http = http or Http()
        self.per_query = per_query
        self.key = os.environ.get("OPENALEX_API_KEY")

    def _secret(self):
        return {"api_key": self.key} if self.key else None

    def find(self, ctx: SearchContext, k: int = 30) -> list[Journal]:
        flt = ["type:article", "primary_location.source.type:journal"]
        if ctx.from_year:
            flt.append(f"from_publication_date:{ctx.from_year}-01-01")
        if ctx.before_date:
            flt.append(f"to_publication_date:{ctx.before_date}")
        votes: dict[str, float] = defaultdict(float)
        titles: dict[str, list[str]] = defaultdict(list)
        names: dict[str, str] = {}
        for q in ctx.queries:
            data = self.http.get_json(f"{self.BASE}/works", {
                "search": q, "filter": ",".join(flt), "per_page": self.per_query,
                "select": "id,doi,title,primary_location",
            }, secret_params=self._secret())
            rank = 0
            for w in data.get("results", []):
                if w.get("id") in ctx.exclude_work_ids or norm_doi(w.get("doi")) in ctx.exclude_dois:
                    continue
                src = ((w.get("primary_location") or {}).get("source") or {})
                sid = src.get("id")
                if not sid:
                    continue
                rank += 1
                votes[sid] += _rank_weight(rank)
                names[sid] = src.get("display_name", "")
                if w.get("title"):
                    titles[sid].append(w["title"])
        if not votes:
            return []
        top_ids = sorted(votes, key=votes.get, reverse=True)[:k]
        journals = {sid: j for sid, j in zip(top_ids, self.fetch_sources(top_ids))}
        for sid in top_ids:
            journals.setdefault(sid, Journal(title=names[sid], openalex_id=sid))
        return _vote(journals, {s: votes[s] for s in top_ids}, titles, self.name, k)

    def fetch_sources(self, ids: list[str]) -> list[Journal]:
        out: list[Journal] = []
        short = [i.rsplit("/", 1)[-1] for i in ids]
        for chunk in (short[i:i + 50] for i in range(0, len(short), 50)):
            data = self.http.get_json(f"{self.BASE}/sources", {
                "filter": "openalex:" + "|".join(chunk), "per_page": 50,
                "select": "id,display_name,issn_l,issn,host_organization_name,is_oa,is_in_doaj,apc_usd,"
                          "summary_stats,homepage_url,topics,works_count,oa_works_count",
            }, secret_params=self._secret())
            by_id = {s["id"]: s for s in data.get("results", [])}
            for sid in chunk:
                s = by_id.get(f"https://openalex.org/{sid}")
                out.append(source_to_journal(s) if s else Journal(title="", openalex_id=f"https://openalex.org/{sid}"))
        return out


def source_to_journal(s: dict) -> Journal:
    j = Journal(title=s.get("display_name") or "", openalex_id=s.get("id"))
    src = "openalex"
    j.set("issn_l", norm_issn(s.get("issn_l")), src)
    j.issns = [x for x in (norm_issn(i) for i in (s.get("issn") or [])) if x]
    j.set("publisher", s.get("host_organization_name"), src)
    j.set("homepage", s.get("homepage_url"), src)
    j.set("in_doaj", s.get("is_in_doaj"), src)
    j.set("apc_usd", s.get("apc_usd"), src)
    if s.get("is_in_doaj"):
        j.indexed_in.add("doaj")
    if s.get("is_oa"):
        j.set("access", "oa", src)
    else:
        wc, oc = s.get("works_count") or 0, s.get("oa_works_count") or 0
        # Heuristic: a subscription journal with a real share of OA papers offers a hybrid option.
        j.set("access", "hybrid" if wc and oc / wc >= 0.10 else "subscription", src + "(heuristic)")
    st = s.get("summary_stats") or {}
    j.set("two_yr_mean_citedness", st.get("2yr_mean_citedness"), src)
    j.set("h_index", st.get("h_index"), src)
    j.topics = [t.get("display_name") for t in (s.get("topics") or [])[:10] if t.get("display_name")]
    return j


# --------------------------------------------------------------------------- Crossref
class CrossrefFinder:
    """Similar-paper search on Crossref, optionally restricted to one publisher.

    CrossrefFinder("wiley") behaves like a Wiley journal finder; CrossrefFinder()
    searches all publishers.
    """
    BASE = "https://api.crossref.org/works"

    def __init__(self, publisher: str | None = None, http: Http | None = None, rows: int = 50):
        if publisher and publisher not in CROSSREF_MEMBERS:
            raise ValueError(f"unknown publisher {publisher!r}; choose from {sorted(CROSSREF_MEMBERS)}")
        self.publisher = publisher
        self.name = f"crossref:{publisher}" if publisher else "crossref"
        self.http = http or Http()
        self.rows = rows

    def find(self, ctx: SearchContext, k: int = 30) -> list[Journal]:
        flt = ["type:journal-article"]
        if self.publisher:
            flt.append(f"member:{CROSSREF_MEMBERS[self.publisher]}")
        if ctx.from_year:
            flt.append(f"from-pub-date:{ctx.from_year}")
        if ctx.before_date:
            flt.append(f"until-pub-date:{ctx.before_date}")
        votes: dict[str, float] = defaultdict(float)
        titles: dict[str, list[str]] = defaultdict(list)
        journals: dict[str, Journal] = {}
        for q in ctx.queries:
            data = self.http.get_json(self.BASE, {
                "query.bibliographic": q, "filter": ",".join(flt), "rows": self.rows,
                "select": "DOI,title,container-title,ISSN,publisher",
            })
            rank = 0
            for it in (data.get("message") or {}).get("items", []):
                if norm_doi(it.get("DOI")) in ctx.exclude_dois:
                    continue
                issns = [x for x in (norm_issn(i) for i in it.get("ISSN") or []) if x]
                ct = (it.get("container-title") or [""])[0]
                if not ct:
                    continue
                key = issns[0] if issns else "t:" + norm_title(ct)
                rank += 1
                votes[key] += _rank_weight(rank)
                if key not in journals:
                    journals[key] = Journal(title=ct, issns=issns, issn_l=issns[0] if issns else None,
                                            publisher=it.get("publisher"))
                if it.get("title"):
                    titles[key].append(it["title"][0])
        return _vote(journals, votes, titles, self.name, k)


# --------------------------------------------------------------------------- Springer Nature (keyed)
class SpringerMetaFinder:
    """Springer Nature Meta API (free key from dev.springernature.com). Springer/Nature/BMC/Palgrave only."""
    name = "springer-meta"
    BASE = "https://api.springernature.com/meta/v2/json"

    def __init__(self, api_key: str | None = None, http: Http | None = None):
        self.key = api_key or os.environ.get("SPRINGER_API_KEY")
        if not self.key:
            raise RuntimeError("set SPRINGER_API_KEY")
        self.http = http or Http()

    def find(self, ctx: SearchContext, k: int = 30) -> list[Journal]:
        votes, titles, journals = defaultdict(float), defaultdict(list), {}
        for q in ctx.queries:
            query = f'"{q}" type:Journal' + (f" onlinedatefrom:{ctx.from_year}-01-01" if ctx.from_year else "")
            data = self.http.get_json(self.BASE, {"q": query, "p": 50}, secret_params={"api_key": self.key})
            for rank, r in enumerate(data.get("records", []), 1):
                if norm_doi(r.get("doi")) in ctx.exclude_dois:
                    continue
                issn = norm_issn(r.get("eIssn") or r.get("issn"))
                key = issn or "t:" + norm_title(r.get("publicationName"))
                votes[key] += _rank_weight(rank)
                if key not in journals:
                    j = Journal(title=r.get("publicationName", ""), issn_l=issn, publisher=r.get("publisher"),
                                issns=[x for x in {norm_issn(r.get("issn")), norm_issn(r.get("eIssn"))} if x])
                    journals[key] = j
                titles[key].append(r.get("title", ""))
        return _vote(journals, votes, titles, self.name, k)


# --------------------------------------------------------------------------- Elsevier / Scopus (keyed)
class ScopusFinder:
    """Scopus Search API (key from dev.elsevier.com; full results need an institutional network/insttoken)."""
    name = "scopus"
    BASE = "https://api.elsevier.com/content/search/scopus"

    def __init__(self, api_key: str | None = None, http: Http | None = None, elsevier_only: bool = False):
        self.key = api_key or os.environ.get("ELSEVIER_API_KEY")
        if not self.key:
            raise RuntimeError("set ELSEVIER_API_KEY")
        self.http = http or Http()
        self.elsevier_only = elsevier_only
        if elsevier_only:
            self.name = "scopus:elsevier"

    def find(self, ctx: SearchContext, k: int = 30) -> list[Journal]:
        votes, titles, journals = defaultdict(float), defaultdict(list), {}
        headers = {"Accept": "application/json"}
        if os.environ.get("ELSEVIER_INSTTOKEN"):
            headers["X-ELS-Insttoken"] = os.environ["ELSEVIER_INSTTOKEN"]
        for q in ctx.queries:
            terms = " AND ".join(f'"{t}"' if " " in t else t for t in re.findall(r'"[^"]+"|\S+', q)[:8])
            query = f"TITLE-ABS-KEY({terms}) AND SRCTYPE(j) AND DOCTYPE(ar)"
            if ctx.from_year:
                query += f" AND PUBYEAR > {ctx.from_year - 1}"
            if self.elsevier_only:
                query += ' AND PUBLISHER("Elsevier")'
            data = self.http.get_json(self.BASE, {"query": query, "count": 25, "sort": "relevancy"},
                                      headers=headers, secret_params={"apiKey": self.key})
            for rank, e in enumerate((data.get("search-results") or {}).get("entry", []), 1):
                if norm_doi(e.get("prism:doi")) in ctx.exclude_dois or "prism:publicationName" not in e:
                    continue
                issns = [x for x in (norm_issn(e.get("prism:issn")), norm_issn(e.get("prism:eIssn"))) if x]
                key = issns[0] if issns else "t:" + norm_title(e["prism:publicationName"])
                votes[key] += _rank_weight(rank)
                if key not in journals:
                    journals[key] = Journal(title=e["prism:publicationName"], issns=issns,
                                            issn_l=issns[0] if issns else None)
                    journals[key].indexed_in.add("scopus")
                titles[key].append(e.get("dc:title", ""))
        return _vote(journals, votes, titles, self.name, k)


# --------------------------------------------------------------------------- Imports from finder websites
ALIASES = {
    "title": ["journal", "journal title", "journal name", "title", "name", "publication title", "source title"],
    "issn": ["issn", "print issn", "issn print", "p-issn"],
    "eissn": ["eissn", "e-issn", "online issn", "electronic issn", "issn online"],
    "publisher": ["publisher"],
    "impact_factor": ["impact factor", "journal impact factor", "jif", "if", "2-year impact factor"],
    "citescore": ["citescore", "cite score"],
    "days_to_first_decision": ["submission to first decision", "time to first decision", "first decision",
                               "days to first decision", "submission to first decision (median)",
                               "review time", "time to first decision (days)"],
    "days_to_acceptance": ["submission to acceptance", "time to acceptance", "days to acceptance",
                           "submission to acceptance (median)", "time to acceptance (days)"],
    "days_to_publication": ["acceptance to publication", "time to publication", "submission to publication",
                            "days to publication"],
    "acceptance_rate": ["acceptance rate", "accept rate"],
    "apc_usd": ["apc", "apc (usd)", "apc usd", "article publishing charge", "article processing charge",
                "open access fee", "apc price"],
    "access": ["open access", "publishing model", "access type", "access", "oa model", "open access model"],
    "match": ["match", "match score", "score", "relevance", "similarity", "% match"],
    "jif_quartile": ["quartile (jif)", "jif quartile", "jcr quartile", "quartile jif"],
    "quartile": ["quartile", "sjr best quartile", "best quartile", "sjr quartile"],
    "wos_index": ["index", "wos index", "web of science index", "citation index"],
}
EXACT_ONLY = {"wos_index", "match"}  # "index" would grab "H index"; "score" would grab "Article Influence Score"


def parse_days(v) -> float | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    s = str(v).lower().replace(",", "")
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if not m:
        return None
    x = float(m.group(1))
    if "week" in s or re.search(r"\d\s*w\b", s):
        x *= 7
    elif "month" in s:
        x *= 30.4
    return x


def parse_rate(v) -> float | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", str(v))
    if not m:
        return None
    x = float(m.group(1))
    return x / 100 if x > 1 else x


# Rough conversions only used when a finder reports an APC in another currency.
FX_TO_USD = {"usd": 1.0, "$": 1.0, "eur": 1.08, "€": 1.08, "gbp": 1.27, "£": 1.27, "chf": 1.13, "jpy": 0.0067}


def parse_money(v) -> float | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    s = str(v).lower().replace(",", "")
    if any(w in s for w in ("no apc", "free", "none", "waived")) or s.strip() in ("0", "0.0"):
        return 0.0
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if not m:
        return None
    rate = next((r for c, r in FX_TO_USD.items() if c in s), 1.0)
    return round(float(m.group(1)) * rate)


def parse_access(v) -> str:
    s = str(v or "").lower()
    if "hybrid" in s or "option" in s or "transformative" in s:
        return "hybrid"
    if "subscription" in s or s in ("no", "false", "closed"):
        return "subscription"
    if "open" in s or "gold" in s or "diamond" in s or s in ("yes", "true", "oa"):
        return "oa"
    return "unknown"


def _map_columns(cols: Iterable[str]) -> dict[str, str]:
    norm = {c: re.sub(r"\s+", " ", str(c).strip().lower()) for c in cols}
    out = {}
    for field_, names in ALIASES.items():
        for c, n in norm.items():
            if n in names and c not in out.values():
                out[field_] = c
                break
        else:  # loose substring match as a fallback
            if field_ in EXACT_ONLY:
                continue
            for c, n in norm.items():
                if any(a in n for a in names if len(a) > 3) and c not in out.values():
                    out[field_] = c
                    break
    return out


def read_finder_export(path_or_text: str | Path, finder: str) -> list[Journal]:
    """Read results exported or copied from a publisher's journal-finder website.

    Accepts .csv/.tsv/.xlsx/.html files, pasted tab-separated text, or a plain
    list of journal names one per line (order = finder's ranking).
    """
    raw = str(path_or_text)
    p = None
    if "\n" not in raw and "\t" not in raw and len(raw) < 400:  # pasted text is never a path
        try:
            p = Path(raw) if Path(raw).exists() else None
        except (OSError, ValueError):  # "file name too long" etc.
            p = None
    if p is not None:
        suf = p.suffix.lower()
        if suf in (".xlsx", ".xls"):
            df = pd.read_excel(p)
            if len(_map_columns(df.columns)) < 2:  # e.g. the IEEE list has a banner row first
                raw = pd.read_excel(p, header=None, nrows=15)
                for i, row in raw.iterrows():
                    m = _map_columns([str(v) for v in row.values if pd.notna(v)])
                    if "title" in m and len(m) >= 2:
                        df = pd.read_excel(p, header=i)
                        break
        elif suf in (".html", ".htm"):
            df = max(pd.read_html(p), key=len)
        else:
            text = p.read_text(encoding="utf-8-sig", errors="replace")
            df = _read_text_table(text)
    else:
        df = _read_text_table(str(path_or_text))
    return _rows_to_journals(df, finder)


def _read_text_table(text: str) -> pd.DataFrame:
    from io import StringIO
    lines = [l for l in text.strip().splitlines() if l.strip()]
    first = lines[0] if lines else ""
    for sep in ("\t", ";", ","):
        if sep in first:
            df = pd.read_csv(StringIO("\n".join(lines)), sep=sep, engine="python")
            if len(df.columns) > 1 and _map_columns(df.columns).get("title"):
                return df
    return pd.DataFrame({"title": [re.sub(r"^\s*\d+[.)]\s*", "", l).strip() for l in lines]})


def _rows_to_journals(df: pd.DataFrame, finder: str) -> list[Journal]:
    src_cols = [c for c in df.columns if re.search(r"\s(source|url|checked|as published)$", str(c), re.I)]
    cm = _map_columns([c for c in df.columns if c not in src_cols])
    # "<metric> source" columns (from harvest-metrics / store exports) keep each value's origin
    per_src = {}
    for c in src_cols:
        if str(c).lower().endswith(" source"):
            f = _map_columns([str(c)[:-7]]).get("title") is None and next(iter(_map_columns([str(c)[:-7]])), None)
            if f:
                per_src[f] = c
    if "title" not in cm:
        raise ValueError(f"could not find a journal-title column in {list(df.columns)}")
    out = []
    n = len(df)
    for i, row in enumerate(df.to_dict("records"), 1):
        g = lambda f: row.get(cm[f]) if f in cm else None  # noqa: E731
        title = str(g("title") or "").strip()
        if not title or title.lower() == "nan":
            continue
        issns = [x for x in (norm_issn(g("issn")), norm_issn(g("eissn"))) if x]
        j = Journal(title=title, issns=issns, issn_l=issns[0] if issns else None)
        src = finder
        row_src = {f: f"{finder} <- {row[c]}" for f, c in per_src.items() if str(row.get(c) or "").strip()}
        j.set("publisher", g("publisher"), src)
        j.set("impact_factor", _num(g("impact_factor")), src)
        j.set("citescore", _num(g("citescore")), src)
        for f in ("days_to_first_decision", "days_to_acceptance", "days_to_publication"):
            raw = g(f)
            dv = parse_days(raw)
            if f == "days_to_acceptance" and dv is not None and dv < 14:
                dv = None  # implausible (peer review can't be this fast): skip rather than mislead
            j.set(f, dv, row_src.get(f, src))
            if j.__dict__.get(f) is not None:
                ap = next((row[c] for c in src_cols if str(c).lower().endswith("as published")
                           and _map_columns([str(c)[:-13]]).get(f)), None)
                j.reported[f] = str(ap if ap not in (None, "") and str(ap) != "nan" else raw).strip()
        ar = g("acceptance_rate")
        if "acceptance_rate" in cm and "%" in str(cm["acceptance_rate"]) and _num(ar) is not None:
            ar = f"{_num(ar)}%"  # a "(%)" column: 0.8 means 0.8%, not 80%
        j.set("acceptance_rate", parse_rate(ar), row_src.get("acceptance_rate", src))
        if j.acceptance_rate is not None:
            j.reported["acceptance_rate"] = str(g("acceptance_rate")).strip()
        j.set("apc_usd", parse_money(g("apc_usd")), src)
        if "access" in cm:
            j.set("access", parse_access(g("access")), src)
        q = str(g("quartile") or "").upper()
        if re.fullmatch(r"Q[1-4]", q):
            j.set("sjr_quartile", q, src)
        jq = str(g("jif_quartile") or "").upper()
        if re.fullmatch(r"Q[1-4]", jq):
            j.set("jif_quartile", jq, src)
        idx = str(g("wos_index") or "").upper()
        if any(x in idx for x in ("SCIE", "SSCI", "AHCI", "ESCI")):
            j.indexed_in.add("wos")
            j.set("wos_index", idx.strip(), src)
        sk = next((k for k in ("SciRev first review round (days)", "SciRev first review round") if k in row), None)
        if sk and str(row.get(sk) or "").strip() and str(row.get(sk)) != "nan":
            ssrc = f"{finder} <- {row.get('SciRev source') or 'scirev'}"
            gv = lambda *ks: next((row[k] for k in ks if k in row), None)  # noqa: E731
            j.set("scirev_first_round_days", parse_days(row.get(sk)), ssrc)
            j.set("scirev_total_days", parse_days(gv("SciRev total handling time (days)", "SciRev total handling time")), ssrc)
            j.set("scirev_immediate_reject_days", parse_days(gv("SciRev immediate rejection (days)", "SciRev immediate rejection")), ssrc)
            j.scirev_n = int(_num(row.get("SciRev reports (n)")) or 0) or None
            j.scirev_url = row.get("SciRev URL") or None
        match = parse_rate(g("match")) if "match" in cm else None
        j.evidence.append(Evidence(finder=finder, rank=i, score=match if match is not None else 1 - (i - 1) / max(n, 1)))
        out.append(j)
    return out


def _num(v) -> float | None:
    try:
        x = float(str(v).replace(",", "").strip())
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


class ImportFinder:
    """Wraps a saved/pasted export so it plugs into the same pipeline as live finders."""

    def __init__(self, source: str | Path, finder: str):
        self.name = finder
        self.journals = read_finder_export(source, finder)

    def find(self, ctx: SearchContext, k: int = 30) -> list[Journal]:
        return self.journals[:k]


FINDER_WEBSITES = {
    "Elsevier Journal Finder": "https://journalfinder.elsevier.com/",
    "Springer Nature Journal Finder (CSV export)": "https://www.springer.com/gp/authors-editors/selecting-a-journal/1258",
    "Wiley Journal Finder": "https://journalfinder.wiley.com/search?type=match",
    "IEEE Publication Recommender": "https://publication-recommender.ieee.org/",
    "JANE (biomedical, all publishers)": "https://jane.biosemantics.org/",
}
