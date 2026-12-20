"""Merge candidates from all finders, then fill in metrics from several sources.

Every field remembers where its value came from (Journal.field_sources), so the
user can see that e.g. a quartile came from SCImago and a time-to-first-decision
came from an Elsevier Journal Finder import.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

from .finders import OpenAlexFinder, source_to_journal, parse_days, parse_rate, parse_money, _num
from .http import Http
from .models import Journal, norm_issn, norm_title

MERGE_FIELDS = [
    "issn_l", "publisher", "homepage", "openalex_id", "access", "in_doaj", "apc_usd", "sjr_quartile", "sjr",
    "citescore", "impact_factor", "jif_quartile", "wos_index", "two_yr_mean_citedness",
    "scirev_first_round_days", "scirev_total_days", "scirev_immediate_reject_days", "scirev_n", "scirev_url", "h_index", "days_to_first_decision",
    "days_to_acceptance", "days_to_publication", "days_submission_to_publication", "acceptance_rate", "scope",
]


# --------------------------------------------------------------------------- merge
def merge(lists: list[list[Journal]], fuzzy_threshold: int = 95) -> list[Journal]:
    """Union candidates from many finders. Matches on any shared ISSN, then exact
    normalised title, then a very strict fuzzy title match."""
    merged: list[Journal] = []
    by_issn: dict[str, Journal] = {}
    by_title: dict[str, Journal] = {}

    def absorb(dst: Journal, src: Journal):
        for f in MERGE_FIELDS:
            v = getattr(src, f)
            if v not in (None, "", "unknown"):
                dst.set(f, v, src.field_sources.get(f, "merge"))
        dst.issns = sorted(set(dst.issns) | set(src.issns))
        dst.indexed_in |= src.indexed_in
        dst.topics = dst.topics or src.topics
        dst.evidence.extend(src.evidence)
        for k, v in src.reported.items():
            if dst.field_sources.get(k) == src.field_sources.get(k):
                dst.reported.setdefault(k, v)
        if not dst.title:
            dst.title = src.title

    for lst in lists:
        for j in lst:
            ids = {x for x in [j.issn_l, *j.issns] if x}
            t = norm_title(j.title)
            hit = next((by_issn[i] for i in ids if i in by_issn), None) or by_title.get(t)
            if hit is None and t and by_title:
                m = process.extractOne(t, list(by_title), scorer=fuzz.ratio)
                if m and m[1] >= fuzzy_threshold:
                    hit = by_title[m[0]]
            if hit is None:
                hit = Journal(title=j.title)
                merged.append(hit)
            absorb(hit, j)
            for i in [hit.issn_l, *hit.issns]:
                if i:
                    by_issn[i] = hit
            if t:
                by_title[t] = hit
    return merged


# --------------------------------------------------------------------------- local tables
SCIMAGO_NAME = re.compile(r"scimago", re.I)


def find_scimago(folders: list[str | Path] | None = None) -> Path | None:
    """The SCImago file to use when none is named: JSCOUT_SCIMAGO, else a file named like
    'scimagojr 2024.csv' / 'scimagojr_2025.csv' / 'SCImagoJR 2023 - Economics.csv' in the current
    folder (then ~/.journal_scout). Prefers the latest year, then the worldwide list over a
    single-country export ('..._US.csv' or one whose Country column has one value), then the newest file."""
    env = os.environ.get("JSCOUT_SCIMAGO")
    if env and Path(env).expanduser().exists():
        return Path(env).expanduser()
    folders = folders or [Path.cwd(), Path.home() / ".journal_scout"]
    cands = []
    for d in folders:
        d = Path(d)
        if d.is_dir():
            cands += [p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".csv" and SCIMAGO_NAME.search(p.name)]
    if not cands:
        return None

    def key(p: Path):
        years = [int(y) for y in re.findall(r"(?<!\d)(19\d\d|20\d\d)(?!\d)", p.stem)]
        return (max(years) if years else 0, 0 if scimago_country(p) is None else -1, p.stat().st_mtime)
    return max(cands, key=key)


def scimago_country(path: Path) -> str | None:
    """The single country a SCImago export was filtered to, if any (from the file name or its Country column)."""
    m = re.search(r"[_\- ]([A-Z]{2,3})$", Path(path).stem)
    if m and m.group(1) not in ("JR",):
        return m.group(1)
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as fh:
            head = fh.readline()
        sep = ";" if head.count(";") > head.count(",") else ","
        cols = [c.strip().strip('"') for c in head.split(sep)]
        if "Country" in cols:
            df = pd.read_csv(path, sep=sep, usecols=["Country"], dtype=str, encoding="utf-8-sig", on_bad_lines="skip")
            vals = df.Country.dropna().unique()
            if len(vals) == 1:
                return str(vals[0])
    except Exception:
        pass
    return None


class ScimagoTable:
    """Quartile table. Accepts either
      * the official SCImago download ('scimagojr 2025.csv' from scimagojr.com/journalrank.php:
        semicolon-separated, columns Title, Issn, SJR, SJR Best Quartile, Publisher, Categories), or
      * a simpler comma-separated table such as name, sjr_quartile, open_access,
        open_access_diamond, areas, categories (ISSN column optional).
    Matching is by ISSN when the table has one, then by normalised title, then a strict fuzzy title match.
    """
    COLS = {
        "title": ["title", "name", "journal", "journal title", "source title"],
        "issn": ["issn", "issns"],
        "quartile": ["sjr best quartile", "sjr_quartile", "quartile", "best quartile"],
        "sjr": ["sjr"],
        "publisher": ["publisher"],
        "categories": ["categories", "category"],
        "areas": ["areas", "area"],
        "oa": ["open access", "open_access", "oa"],
        "diamond": ["open access diamond", "open_access_diamond", "diamond"],
    }

    def __init__(self, path: str | Path, fuzzy: int = 96):
        with open(path, encoding="utf-8-sig", errors="replace") as fh:
            head = fh.readline()
        sep = ";" if head.count(";") > head.count(",") else ","
        df = pd.read_csv(path, sep=sep, dtype=str, encoding="utf-8-sig", on_bad_lines="skip").fillna("")
        lower = {c.strip().lower(): c for c in df.columns}
        self.col = {k: next((lower[a] for a in names if a in lower), None) for k, names in self.COLS.items()}
        if not self.col["title"] or not self.col["quartile"]:
            raise ValueError(f"quartile table needs a title and a quartile column; found {list(df.columns)}")
        self.fuzzy = fuzzy
        self.by_issn: dict[str, dict] = {}
        self.by_title: dict[str, dict] = {}
        for r in df.to_dict("records"):
            if self.col["issn"]:
                for raw in str(r[self.col["issn"]]).split(","):
                    if (i := norm_issn(raw)):
                        self.by_issn[i] = r
            t = norm_title(re.sub(r"\(discontinued\)", "", r[self.col["title"]], flags=re.I))
            # keep the row with a real quartile if a title appears twice
            if t and (t not in self.by_title or self._q(self.by_title[t]) is None):
                self.by_title[t] = r
        self._titles = list(self.by_title)
        self.stats = {"rows": len(df), "with_issn": bool(self.col["issn"]), "matched": 0, "unmatched": []}

    def _q(self, r):
        q = str(r.get(self.col["quartile"], "")).strip().upper()
        return q if q in ("Q1", "Q2", "Q3", "Q4") else None

    def lookup(self, j: Journal) -> dict | None:
        r = next((self.by_issn[i] for i in [j.issn_l, *j.issns] if i and i in self.by_issn), None)
        t = norm_title(j.title)
        if r is None:
            r = self.by_title.get(t)
        if r is None and t:
            m = process.extractOne(t, self._titles, scorer=fuzz.ratio, score_cutoff=self.fuzzy)
            if m and abs(len(m[0]) - len(t)) <= 3:
                r = self.by_title[m[0]]
        return r

    def enrich(self, j: Journal) -> None:
        r = self.lookup(j)
        if r is None:
            self.stats["unmatched"].append(j.title)
            return
        self.stats["matched"] += 1
        c = self.col
        j.set("sjr_quartile", self._q(r), "scimago", overwrite=True)
        if c["sjr"]:
            j.set("sjr", _num(str(r[c["sjr"]]).replace(",", ".")), "scimago", overwrite=True)
        if c["publisher"]:
            j.set("publisher", r[c["publisher"]], "scimago")
        if c["oa"] and str(r[c["oa"]]).strip().lower() in ("yes", "true", "1"):
            j.set("access", "oa", "scimago", overwrite=j.access in ("unknown", "subscription"))
            if c["diamond"] and str(r[c["diamond"]]).strip().lower() in ("yes", "true", "1"):
                j.set("apc_usd", 0.0, "scimago(diamond)", overwrite=True)
        j.indexed_in.add("scopus")  # SCImago covers Scopus titles
        if c["categories"] and r[c["categories"]] and not j.topics:
            j.topics = [x.strip() for x in str(r[c["categories"]]).split(";")][:8]


class MetricsTable:
    """Your own CSV/XLSX of journal metrics: JCR impact factors you are licensed to use,
    speed and acceptance figures copied from journal homepages, lab notes, etc.
    Any column names from finders.ALIASES are recognised; match is by ISSN, then title.
    """

    def __init__(self, path: str | Path):
        from .finders import read_finder_export
        self.rows = read_finder_export(path, finder=f"table:{Path(path).name}")
        self.by_issn = {i: r for r in self.rows for i in [r.issn_l, *r.issns] if i}
        self.by_title = {norm_title(r.title): r for r in self.rows}

    def enrich(self, j: Journal) -> None:
        r = next((self.by_issn[i] for i in [j.issn_l, *j.issns] if i and i in self.by_issn), None) \
            or self.by_title.get(norm_title(j.title))
        if r is None:
            return
        for f in MERGE_FIELDS:
            v = getattr(r, f)
            if v not in (None, "", "unknown"):
                j.set(f, v, r.field_sources.get(f, "table"), overwrite=True)  # user data wins
                if f in r.reported:
                    j.reported[f] = r.reported[f]
        j.indexed_in |= r.indexed_in


# --------------------------------------------------------------------------- remote enrichers
class OpenAlexEnricher:
    """Fills openalex fields for journals that came from imports / Crossref (ISSN lookup)."""

    def __init__(self, http: Http | None = None):
        self.oa = OpenAlexFinder(http=http)

    def enrich_many(self, js: list[Journal]) -> None:
        need = [j for j in js if not j.openalex_id and (j.issn_l or j.issns)]
        for chunk in (need[i:i + 40] for i in range(0, len(need), 40)):
            issns = sorted({i for j in chunk for i in [j.issn_l, *j.issns] if i})
            data = self.oa.http.get_json(f"{self.oa.BASE}/sources", {
                "filter": "issn:" + "|".join(issns[:100]), "per_page": 100,
                "select": "id,display_name,issn_l,issn,host_organization_name,is_oa,is_in_doaj,apc_usd,"
                          "summary_stats,homepage_url,topics,works_count,oa_works_count",
            }, secret_params=self.oa._secret())
            found = [source_to_journal(s) for s in data.get("results", [])]
            idx = {i: f for f in found for i in [f.issn_l, *f.issns] if i}
            for j in chunk:
                f = next((idx[i] for i in [j.issn_l, *j.issns] if i in idx), None)
                if f:
                    for fld in MERGE_FIELDS:
                        j.set(fld, getattr(f, fld), f.field_sources.get(fld, "openalex"))
                    j.issns = sorted(set(j.issns) | set(f.issns))
                    j.topics = j.topics or f.topics
                    j.indexed_in |= f.indexed_in


class DoajEnricher:
    """DOAJ: APC, licence, and 'average weeks from submission to publication' for OA journals."""
    BASE = "https://doaj.org/api/search/journals/"

    def __init__(self, http: Http | None = None):
        self.http = http or Http()

    def enrich(self, j: Journal) -> None:
        if j.in_doaj is False or not (j.issn_l or j.issns):
            return
        issn = j.issn_l or j.issns[0]
        data = self.http.get_json(self.BASE + f"issn:{issn}", {"pageSize": 1})
        res = data.get("results") or []
        if not res:
            j.set("in_doaj", False, "doaj")
            return
        b = res[0].get("bibjson", {})
        j.set("in_doaj", True, "doaj", overwrite=True)
        j.indexed_in.add("doaj")
        j.set("access", "oa", "doaj", overwrite=True)
        apc = b.get("apc") or {}
        if apc.get("has_apc") is False:
            j.set("apc_usd", 0.0, "doaj", overwrite=True)
        elif apc.get("max"):
            m = apc["max"][0]
            j.set("apc_usd", parse_money(f'{m.get("price")} {m.get("currency", "usd")}'), "doaj")
        w = b.get("publication_time_weeks")
        if w:  # DOAJ: average weeks from *submission* to publication
            j.set("days_submission_to_publication", float(w) * 7, "doaj")
            j.reported.setdefault("days_submission_to_publication", f"{w} weeks (submission to publication)")


class ElsevierSerialEnricher:
    """Scopus Serial Title API: CiteScore, SJR, SNIP, subject areas (needs ELSEVIER_API_KEY)."""
    BASE = "https://api.elsevier.com/content/serial/title/issn/"

    def __init__(self, api_key: str | None = None, http: Http | None = None):
        self.key = api_key or os.environ.get("ELSEVIER_API_KEY")
        if not self.key:
            raise RuntimeError("set ELSEVIER_API_KEY")
        self.http = http or Http()

    def enrich(self, j: Journal) -> None:
        issn = j.issn_l or (j.issns[0] if j.issns else None)
        if not issn:
            return
        try:
            data = self.http.get_json(self.BASE + issn, {"view": "ENHANCED"}, headers={"Accept": "application/json"},
                                      secret_params={"apiKey": self.key})
        except Exception:
            return
        ents = (data.get("serial-metadata-response") or {}).get("entry") or []
        if not ents:
            return
        e = ents[0]
        j.indexed_in.add("scopus")
        cs = ((e.get("citeScoreYearInfoList") or {}).get("citeScoreCurrentMetric"))
        j.set("citescore", _num(cs), "scopus-serial", overwrite=True)
        sjr = (e.get("SJRList") or {}).get("SJR") or []
        if sjr:
            j.set("sjr", _num(sjr[0].get("$")), "scopus-serial")
        j.set("publisher", e.get("dc:publisher"), "scopus-serial")
        if str(e.get("openaccess")) == "1":
            j.set("access", "oa", "scopus-serial")


class SciRevEnricher:
    """Author-reported review times from SciRev journal pages (robots.txt honoured)."""

    def __init__(self, http: Http | None = None):
        from .scirev import SciRev
        self.sr = SciRev(http)

    def enrich(self, j: Journal) -> None:
        st = self.sr.lookup(j.title)
        if not st:
            return
        src = st.source
        j.set("scirev_first_round_days", st.first_round_days, src, overwrite=True)
        j.set("scirev_total_days", st.total_handling_days, src, overwrite=True)
        j.set("scirev_immediate_reject_days", st.immediate_rejection_days, src, overwrite=True)
        j.scirev_n, j.scirev_url = st.n_reports, st.url


# --------------------------------------------------------------------------- saved finder metrics
STORE_FIELDS = ("acceptance_rate", "days_to_first_decision", "days_to_acceptance", "days_to_publication",
                "impact_factor", "citescore", "apc_usd", "jif_quartile")
STORE_SOURCES = re.compile(r"-jf$|^homepage|^catalogue|^other-finder", re.I)


def store_path() -> Path:
    return Path(os.environ.get("JSCOUT_METRICS_STORE", Path.home() / ".journal_scout" / "metrics_store.csv"))


class MetricsStore:
    """Every publisher-reported figure a finder showed you, kept for later searches.

    Long format: Journal, ISSN, Metric, Value, Source, Checked. Newest value per
    (journal, metric, source) wins. Loaded with *lower* priority than fresh results
    and your own tables; values keep their original source label ("saved <date>")."""

    COLS = ["Journal", "ISSN", "Metric", "Value", "Source", "Checked"]

    def __init__(self, path: Path | None = None):
        self.path = Path(path or store_path())
        self.df = pd.read_csv(self.path, dtype=str).fillna("") if self.path.exists() else pd.DataFrame(columns=self.COLS)

    def record(self, js: list[Journal]) -> int:
        from datetime import date
        rows, today = [], date.today().isoformat()
        for j in js:
            for f in STORE_FIELDS:
                src = j.field_sources.get(f, "")
                v = getattr(j, f)
                if v is None or not STORE_SOURCES.search(src):
                    continue
                rows.append({"Journal": j.title, "ISSN": j.issn_l or (j.issns[0] if j.issns else ""), "Metric": f,
                             "Value": str(v), "Source": src, "Checked": today})
        if not rows:
            return 0
        from .models import concat_frames
        self.df = concat_frames([self.df, pd.DataFrame(rows)]).reindex(columns=self.COLS).fillna("")
        self.df = self.df.drop_duplicates(["Journal", "Metric", "Source"], keep="last")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(self.path, index=False, encoding="utf-8-sig")
        return len(rows)

    def enrich(self, j: Journal) -> None:
        if self.df.empty:
            return
        ids = {x for x in [j.issn_l, *j.issns] if x}
        t = norm_title(j.title)
        hit = self.df[self.df.ISSN.isin(ids) | (self.df.Journal.map(norm_title) == t)] if ids else \
            self.df[self.df.Journal.map(norm_title) == t]
        for r in hit.sort_values("Checked").to_dict("records"):
            f, v = r["Metric"], r["Value"]
            val = v if f == "jif_quartile" else _num(v)
            j.set(f, val, f"store:{r['Source']}@{r['Checked']}")  # never overwrites a fresh value

    def wide(self) -> pd.DataFrame:
        """One row per journal, a value + source + checked column per metric (for export)."""
        from .provenance import label
        out: dict[str, dict] = {}
        for r in self.df.sort_values("Checked").to_dict("records"):
            k = r["ISSN"] or norm_title(r["Journal"])
            row = out.setdefault(k, {"Journal": r["Journal"], "ISSN": r["ISSN"]})
            name = WIDE_NAMES.get(r["Metric"], r["Metric"])
            row[name] = _fmt(r["Metric"], r["Value"])
            row[f"{name} source"] = label(r["Source"])
            row[f"{name} checked"] = r["Checked"]
        return pd.DataFrame(out.values())


WIDE_NAMES = {"acceptance_rate": "Acceptance rate", "days_to_first_decision": "Time to first decision",
              "days_to_acceptance": "Time to acceptance", "days_to_publication": "Time to publication",
              "impact_factor": "Impact factor", "citescore": "CiteScore", "apc_usd": "APC", "jif_quartile": "Quartile (JIF)"}


def _fmt(metric: str, v: str) -> str:
    x = _num(v)
    if x is None:
        return v
    if metric == "acceptance_rate":
        return f"{x * 100:.1f}%"
    if metric.startswith("days_"):
        return f"{x:g} days"
    return f"{x:g}"


def enrich_all(js: list[Journal], *, http: Http | None = None, scimago: ScimagoTable | None = None,
               tables: list[MetricsTable] = (), use_openalex=True, use_doaj=True, use_elsevier=None,
               use_scirev=False, store: MetricsStore | None = None, on_error=print) -> list[Journal]:
    http = http or Http()
    steps = []
    if use_openalex:
        try:
            OpenAlexEnricher(http).enrich_many(js)
        except Exception as ex:  # network problems must not kill a search
            on_error(f"openalex enrichment skipped: {ex}")
    if use_doaj:
        steps.append(DoajEnricher(http))
    if use_elsevier or (use_elsevier is None and os.environ.get("ELSEVIER_API_KEY")):
        steps.append(ElsevierSerialEnricher(http=http))
    if use_scirev:
        steps.append(SciRevEnricher(http))
    for j in js:
        for s in steps:
            try:
                s.enrich(j)
            except Exception as ex:
                on_error(f"{type(s).__name__} failed for {j.title}: {ex}")
        if scimago:
            scimago.enrich(j)
        for t in tables:
            t.enrich(j)
        if store is not None:
            store.enrich(j)  # last, and only fills gaps
    return js
