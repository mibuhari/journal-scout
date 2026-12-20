"""Build a journal-metrics CSV (acceptance rate, time to first decision, time to acceptance,
time to publication) for any list of journals, from three sources:

  1. Crossref (no browser, any publisher): median days received→accepted and
     accepted→published, computed from the article "publication history" dates that
     many publishers deposit (Springer Nature, Taylor & Francis, MDPI, Frontiers, ... ).
  2. Journal homepages (your own browser, any publisher): each journal's homepage, plus
     up to two of its "metrics / insights / about" pages, is opened in a visible Chrome
     window and the figures publishers post there are read (Elsevier Journal Insights,
     Springer, Wiley, T&F, Emerald, CUP, IOP, MDPI ...). If a site shows a "verify you
     are human" check or a cookie banner, you answer it; the program waits.
  3. Catalogue pages (your own browser): list pages that show figures for many journals at
     once, e.g. Emerald's "find a journal" pages.

Run at human pace (there is a delay between pages) and within each site's terms of use.
Results are checkpointed, so you can stop with Ctrl+C and resume later.

Output columns (readable by Journal Scout as a metrics table):
  Journal, ISSN, Publisher, Acceptance rate, Time to first decision, Time to acceptance,
  Time to publication, Impact factor, CiteScore, Source, Source URL, Checked
"""
from __future__ import annotations

import json
import random
import re
import statistics
import time
from dataclasses import dataclass, field, asdict
from datetime import date
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urljoin, urlparse

import pandas as pd

from .finders import parse_days, parse_rate, read_finder_export
from .http import Http
from .models import errmsg, norm_issn, norm_title

# All durations are written as whole DAYS (weeks x 7, months x 30.4); "... as published" keeps the original wording.
METRIC_COLS = [("acceptance_rate", "Acceptance rate (%)"), ("days_first_decision", "Time to first decision (days)"),
               ("days_acceptance", "Time to acceptance (days)"), ("days_publication", "Time to publication (days)"),
               ("impact_factor", "Impact factor"), ("citescore", "CiteScore")]


def _base(n: str) -> str:
    return n.rsplit(" (", 1)[0]


OUT_COLS = (["Journal", "ISSN", "Publisher"]
            + [c for _, n in METRIC_COLS for c in (n, f"{_base(n)} as published", f"{_base(n)} source", f"{_base(n)} URL")]
            + ["SciRev first review round (days)", "SciRev total handling time (days)",
               "SciRev immediate rejection (days)", "SciRev reports (n)", "SciRev source", "SciRev URL", "Checked"])


@dataclass
class Metrics:
    acceptance_rate: float | None = None      # 0..1
    days_first_decision: float | None = None
    days_acceptance: float | None = None
    days_publication: float | None = None
    impact_factor: float | None = None
    citescore: float | None = None
    source: str = ""
    url: str = ""
    sources: dict = field(default_factory=dict)  # metric -> source key
    reported: dict = field(default_factory=dict)  # metric -> text exactly as the source wrote it
    urls: dict = field(default_factory=dict)     # metric -> page it was read from
    scirev: dict | None = None                   # author-reported, kept separate

    def any(self) -> bool:
        return any(v is not None for v in (self.acceptance_rate, self.days_first_decision,
                                           self.days_acceptance, self.days_publication))

    def fill_from(self, other: "Metrics") -> None:
        for f in ("acceptance_rate", "days_first_decision", "days_acceptance", "days_publication",
                  "impact_factor", "citescore"):
            if getattr(self, f) is None and getattr(other, f) is not None:
                setattr(self, f, getattr(other, f))
                self.sources[f] = other.sources.get(f) or other.source
                if f in other.reported:
                    self.reported[f] = other.reported[f]
                self.urls[f] = other.urls.get(f) or other.url
                self.source = "; ".join(x for x in (self.source, f"{f}<-{self.sources[f]}") if x)
                self.url = self.url or other.url
        if other.scirev and not self.scirev:
            self.scirev = other.scirev


# --------------------------------------------------------------------------- text extraction
NUM = r"(\d{1,4}(?:[.,]\d+)?)"
UNIT = r"\s*(days?|d\b|weeks?|wks?|months?)?"
# label ... value: up to 80 chars (may cross one line break), no digits and no other metric label in between
SEP = r"(?:(?!decision|acceptance|publication|accepted|rate\b|factor|citescore)[^\d%]){0,80}?"

PATTERNS = {
    # order matters inside each list: the more specific / overall phrasing first
    "days_first_decision": [
        rf"submission to first decision(?: overall)?(?: \(median\))?{SEP}{NUM}{UNIT}",
        rf"(?:median )?time to first decision{SEP}{NUM}{UNIT}",
        rf"days to first decision{SEP}{NUM}{UNIT}",
        rf"first decision{SEP}{NUM}{UNIT}",
    ],
    "days_acceptance": [
        rf"submission to (?:final )?acceptance(?: \(median\))?{SEP}{NUM}{UNIT}",
        rf"time to acceptance{SEP}{NUM}{UNIT}",
        rf"days to accept(?:ance)?{SEP}{NUM}{UNIT}",
        rf"submission to accept(?:ed)?{SEP}{NUM}{UNIT}",
    ],
    "days_publication": [
        rf"acceptance to (?:online |first online )?publication(?: \(median\))?{SEP}{NUM}{UNIT}",
        rf"accept(?:ed)? to publi(?:cation|shed){SEP}{NUM}{UNIT}",
        rf"time to publication{SEP}{NUM}{UNIT}",
    ],
    "acceptance_rate": [rf"acceptance rate{SEP}{NUM}\s*%"],
    "impact_factor": [rf"(?<!5[- ]year )(?<!five[- ]year )impact factor{SEP}{NUM}"],
    "citescore": [rf"citescore{SEP}{NUM}"],
}
SKIP_LABEL = re.compile(r"after (peer )?review|post-review|without review|before (peer )?review|desk", re.I)


def _to_days(num: str, unit: str | None, label_text: str) -> float:
    v = float(num.replace(",", "."))
    u = (unit or "").lower()
    if u.startswith("w") or (not u and "week" in label_text.lower()):
        v *= 7
    elif u.startswith("m"):
        v *= 30.4
    return round(v, 1)


def extract_metrics(text: str, source: str = "page", url: str = "") -> Metrics:
    """Regex extraction of publisher-posted metrics from visible page text."""
    m = Metrics(source=source, url=url)
    t = re.sub(r"[ \t\u00a0\u200e\u2028]+", " ", text)
    for fld, pats in PATTERNS.items():
        for pat in pats:
            for hit in re.finditer(pat, t, flags=re.I):
                label = hit.group(0)
                if fld.startswith("days_first") and SKIP_LABEL.search(label) and "overall" not in label.lower():
                    continue
                if fld == "acceptance_rate":
                    val = float(hit.group(1).replace(",", ".")) / 100
                    if not 0 < val <= 1:
                        continue
                elif fld in ("impact_factor", "citescore"):
                    val = float(hit.group(1).replace(",", "."))
                    if val > 300:
                        continue
                else:
                    val = _to_days(hit.group(1), hit.group(2), hit.group(0))
                    if not 0 < val < 1500:
                        continue
                    if fld == "days_acceptance" and val < MIN_PLAUSIBLE_ACCEPT_DAYS:
                        continue  # "submission to acceptance 1 ..." is a different number (a count, a footnote)
                setattr(m, fld, val)
                m.sources[fld], m.urls[fld] = source, url
                m.reported[fld] = re.sub(r"\s+", " ", hit.group(0)).strip()[:120]
                break
            if getattr(m, fld) is not None:
                break
    return m


def extract_metrics_llm(text: str, source: str, url: str, lm=None) -> Metrics:
    """DSPy fallback for pages whose wording the regexes miss."""
    import dspy

    class JournalPageMetrics(dspy.Signature):
        """From the visible text of ONE journal's web page, copy the journal-level editorial
        metrics exactly as written (with units). Leave a field empty if the page does not state
        it. Do not guess and do not use figures for other journals."""
        page_text: str = dspy.InputField()
        acceptance_rate: str = dspy.OutputField(desc="e.g. '22%' or empty")
        time_to_first_decision: str = dspy.OutputField(desc="overall submission to first decision, e.g. '35 days'")
        time_to_acceptance: str = dspy.OutputField(desc="submission to acceptance, e.g. '120 days'")
        time_to_publication: str = dspy.OutputField(desc="acceptance to publication, e.g. '7 days'")

    with dspy.context(lm=lm) if lm else _Null():
        p = dspy.Predict(JournalPageMetrics)(page_text=text[:20000])
    m = Metrics(acceptance_rate=parse_rate(p.acceptance_rate) if p.acceptance_rate else None,
                days_first_decision=parse_days(p.time_to_first_decision) if p.time_to_first_decision else None,
                days_acceptance=parse_days(p.time_to_acceptance) if p.time_to_acceptance else None,
                days_publication=parse_days(p.time_to_publication) if p.time_to_publication else None,
                source=source + " (read by LLM)", url=url)
    for f in ("acceptance_rate", "days_first_decision", "days_acceptance", "days_publication"):
        if getattr(m, f) is not None:
            m.sources[f], m.urls[f] = m.source, url
    return m


class _Null:
    def __enter__(self): return self
    def __exit__(self, *a): return False


BLOCK_TITLE = re.compile(r"^(?!- )(?!.*(acceptance rate|first decision|impact factor|citescore)).{6,160}$", re.I)


def extract_catalog(text: str, source: str, url: str) -> list[tuple[str, Metrics]]:
    """Pages listing many journals, each title followed by its figures, e.g.
        Journal of Service Management
        - Acceptance rate: 7.5%
        - Time to first decision: 26 days
        - Impact factor: 7.9
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    out, i = [], 0
    while i < len(lines):
        if BLOCK_TITLE.match(lines[i]) and i + 1 < len(lines) and re.search(
                r"acceptance rate|first decision", lines[i + 1], re.I):
            title, j = lines[i], i + 1
            while j < len(lines) and re.search(r"acceptance rate|decision|impact factor|citescore|publication|accept",
                                               lines[j], re.I) and j - i <= 8:
                j += 1
            m = extract_metrics("\n".join(lines[i + 1:j]), source, url)
            if m.any():
                out.append((title, m))
            i = j
        else:
            i += 1
    return out


# --------------------------------------------------------------------------- Crossref dates
def _d(v: str | None) -> date | None:
    try:
        return date.fromisoformat(str(v)[:10])
    except Exception:
        return None


MIN_PLAUSIBLE_ACCEPT_DAYS = 14  # peer review cannot take less; smaller medians mean the dates mean something else


def _full(v) -> date | None:
    """Only complete YYYY-MM-DD dates; partial dates ('2025-03') would invent day 1."""
    s = str(v or "").strip()
    return _d(s) if re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", s) else None


def crossref_speed(issn: str | list[str], http: Http, years: int = 2, rows: int = 200, min_n: int = 5) -> Metrics | None:
    """Median received→accepted and accepted→published days over recent articles.

    Uses /works?filter=issn:A,issn:B (articles matching ANY of the journal's ISSNs) rather than
    /journals/{issn}/works, which 404s when Crossref files the journal under its other ISSN."""
    issns = [issn] if isinstance(issn, str) else [i for i in issn if i]
    since = date.today().year - years
    flt = ",".join([f"issn:{i}" for i in issns[:4]] + ["type:journal-article", f"from-pub-date:{since}-01-01"])
    params = {"filter": flt, "rows": rows, "sort": "published", "order": "desc", "select": "DOI,assertion,published"}
    try:
        data = http.get_json("https://api.crossref.org/works", params)
    except Exception as ex:
        if "400" not in str(ex):
            raise
        params.pop("select")  # if Crossref ever refuses the field list, ask for full records
        data = http.get_json("https://api.crossref.org/works", params)
    acc, pub = [], []
    for it in (data.get("message") or {}).get("items", []):
        hist = {a.get("name", "").lower(): a.get("value") for a in it.get("assertion") or []
                if (a.get("group") or {}).get("name") == "publication_history" or a.get("name") in ("received", "accepted")}
        r, a = _full(hist.get("received")), _full(hist.get("accepted"))
        p = _d(hist.get("published")) or _d(hist.get("published_online"))
        if p is None and it.get("published"):
            parts = (it["published"].get("date-parts") or [[None]])[0]
            if len(parts) == 3:
                p = date(*parts)
        if r and a and 1 <= (a - r).days < 1500:  # same-day pairs = "received" is really the final revision
            acc.append((a - r).days)
        if a and p and 0 <= (p - a).days < 700:
            pub.append((p - a).days)
    if len(acc) < min_n and len(pub) < min_n:
        return None
    url = "https://api.crossref.org/works?filter=" + ",".join(f"issn:{i}" for i in issns[:4])
    med_acc = float(statistics.median(acc)) if len(acc) >= min_n else None
    if med_acc is not None and med_acc < MIN_PLAUSIBLE_ACCEPT_DAYS:
        # e.g. the publisher deposits the date the *revised* version arrived as "received"
        med_acc = None
    m = Metrics(days_acceptance=med_acc,
                days_publication=float(statistics.median(pub)) if len(pub) >= min_n else None,
                source=f"crossref dates (n={len(acc)})", url=url)
    if m.days_acceptance is not None:
        m.sources["days_acceptance"], m.urls["days_acceptance"] = f"crossref dates (n={len(acc)})", url
        m.reported["days_acceptance"] = f"median received→accepted of {len(acc)} articles"
    if m.days_publication is not None:
        m.sources["days_publication"], m.urls["days_publication"] = f"crossref dates (n={len(pub)})", url
        m.reported["days_publication"] = f"median accepted→published of {len(pub)} articles"
    return m if m.any() else None


# --------------------------------------------------------------------------- journal list
@dataclass
class JournalRef:
    title: str
    issn: str | None = None
    issns: list[str] = field(default_factory=list)
    publisher: str | None = None
    homepage: str | None = None


def load_journal_list(path: str, area: str | None = None, category: str | None = None,
                      publisher: str | None = None, quartiles: set[str] | None = None,
                      limit: int | None = None) -> list[JournalRef]:
    """Accepts a SCImago CSV, a Journal Scout results .xlsx/.csv, or any table with a title (+ISSN) column."""
    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(p, sheet_name=0)
    else:
        with open(p, encoding="utf-8-sig", errors="replace") as fh:
            head = fh.readline()
        df = pd.read_csv(p, sep=";" if head.count(";") > head.count(",") else ",", dtype=str,
                         encoding="utf-8-sig", on_bad_lines="skip")
    df = df.fillna("")
    low = {c.lower().strip(): c for c in df.columns}
    col = lambda *names: next((low[n] for n in names if n in low), None)  # noqa: E731
    c_title = col("title", "journal", "journal title", "name", "publication title", "source title")
    c_issn = col("issn", "issn_l", "issns", "eissn")
    c_issns = col("issns")
    c_pub = col("publisher")
    c_home = col("homepage", "homepage_url", "url", "journal url")
    c_area, c_cat = col("areas", "area"), col("categories", "category")
    c_q = col("sjr best quartile", "sjr_quartile", "quartile")
    c_type = col("type")
    if not c_title:
        raise ValueError(f"no journal title column in {list(df.columns)}")
    if c_type:
        df = df[df[c_type].str.lower().isin(["journal", ""])]
    if area and c_area:
        df = df[df[c_area].str.contains(area, case=False, regex=False)]
    if category and c_cat:
        df = df[df[c_cat].str.contains(category, case=False, regex=False)]
    if publisher and c_pub:
        df = df[df[c_pub].str.contains(publisher, case=False, regex=False)]
    if quartiles and c_q:
        df = df[df[c_q].isin(quartiles)]
    out = []
    for r in df.to_dict("records"):
        raw = ",".join(str(r[c]) for c in {c_issn, c_issns} if c)
        issns = [x for x in dict.fromkeys(norm_issn(i) for i in re.split(r"[,;\s]+", raw)) if x]
        out.append(JournalRef(title=str(r[c_title]).strip(), issn=issns[0] if issns else None, issns=issns,
                              publisher=str(r[c_pub]).strip() if c_pub else None,
                              homepage=str(r[c_home]).strip() if c_home and str(r[c_home]).startswith("http") else None))
        if limit and len(out) >= limit:
            break
    return out


def resolve_homepages(refs: list[JournalRef], http: Http, log=print, progress=None) -> None:
    """Fill missing homepages from OpenAlex (by ISSN)."""
    import os
    need = [r for r in refs if not r.homepage and r.issns]
    if need:
        log(f"Looking up homepages for {len(need)} journals (OpenAlex)…")
    secret = {"api_key": os.environ["OPENALEX_API_KEY"]} if os.environ.get("OPENALEX_API_KEY") else None
    for ci, chunk in enumerate(need[i:i + 40] for i in range(0, len(need), 40)):
        if progress:
            progress({"phase": "homepages", "i": min(ci * 40, len(need)), "total": len(need)})
        issns = sorted({i for r in chunk for i in r.issns})[:100]
        try:
            data = http.get_json("https://api.openalex.org/sources", {
                "filter": "issn:" + "|".join(issns), "per_page": 100, "select": "issn,homepage_url,host_organization_name"},
                secret_params=secret)
        except Exception as ex:
            log(f"OpenAlex homepage lookup failed: {ex}")
            continue
        idx = {i: s for s in data.get("results", []) for i in (s.get("issn") or [])}
        for r in chunk:
            s = next((idx[i] for i in r.issns if i in idx), None)
            if s:
                r.homepage = r.homepage or s.get("homepage_url")
                r.publisher = r.publisher or s.get("host_organization_name")


# --------------------------------------------------------------------------- browser
LINK_PAT = re.compile(r"metric|insight|statistic|about|journal[- ]?information|overview|key facts|editorial ?process", re.I)


class Blocked(Exception):
    """The site kept showing its bot check; we don't try to get around that."""


class Browser:
    """One visible Chrome window reused for all pages, with the same profile as the finders."""

    def __init__(self, notify=print, executable_path: str | None = None, headless: bool = False,
                 delay: tuple[float, float] = (4.0, 9.0)):
        from playwright.sync_api import sync_playwright, Error
        from .browser_finders import PROFILE_DIR
        self.PWError = Error
        self.notify, self.delay = notify, delay
        self._pw = sync_playwright().start()
        from .browser_finders import _launch
        kw = dict(headless=headless, viewport=None, chromium_sandbox=True)
        if executable_path:
            kw["executable_path"] = executable_path
        else:
            kw["channel"] = "chrome"
        PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        self.ctx = _launch(self._pw, kw)
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()

    def get(self, url: str, wait_human_s: int = 75) -> tuple[str, list[tuple[str, str]], str]:
        """Visible text and links of a page, waiting while you complete any check / cookie banner."""
        from .browser_finders import CHALLENGE_PAT, _cookie_banner_visible, _handle_cookie_banner, _wait
        time.sleep(random.uniform(*self.delay))
        if self.page.is_closed():
            self.page = self.ctx.new_page()
        self.page.goto(url, wait_until="domcontentloaded", timeout=60000)
        _wait(self.page, 2500)
        end, warned, passed = time.time() + wait_human_s, False, False
        while time.time() < end:
            try:
                text = self.page.inner_text("body", timeout=10000)
                title = self.page.title()
            except self.PWError:
                text, title = "", ""
            if not CHALLENGE_PAT.search(title + " " + text[:1500]):
                passed = True
                break
            if not warned:
                self.notify(f"Please complete the security check for {urlparse(url).netloc} in the browser window "
                            f"(skipping it in {wait_human_s}s if it keeps looping).")
                warned = True
            _wait(self.page, 1500)
        if not passed:
            raise Blocked(urlparse(url).netloc)
        if _cookie_banner_visible(self.page):
            _handle_cookie_banner(self.page, self.notify, urlparse(url).netloc, ask=False)  # reading text needs no answer
        try:  # some metric widgets load lazily
            self.page.mouse.wheel(0, 4000)
            _wait(self.page, 1200)
            text = self.page.inner_text("body", timeout=10000)
            links = self.page.eval_on_selector_all(
                "a[href]", "els => els.map(e => [e.innerText.trim().slice(0,80), e.href])")
        except self.PWError:
            links = []
        return text, links, self.page.url  # final URL after redirects (journals.elsevier.com -> sciencedirect.com)

    def close(self):
        try:
            self.ctx.close()
            self._pw.stop()
        except Exception:
            pass


def homepage_metrics(ref: JournalRef, br: Browser, follow: int = 2, lm=None, log=print) -> Metrics | None:
    """Read the homepage, then up to `follow` same-site metrics/insights/about pages."""
    best = Metrics()
    queue, seen = [ref.homepage], set()
    host = urlparse(ref.homepage).netloc
    texts = []
    while queue and len(seen) <= follow:
        url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        try:
            text, links, final = br.get(url)
        except Blocked:
            raise
        except Exception as ex:
            log(f"  {ref.title}: {url} failed ({errmsg(ex, 120)})")
            continue
        if len(seen) == 1:
            host = urlparse(final).netloc or host
        texts.append(text)
        best.fill_from(extract_metrics(text, "homepage", final))
        if best.days_first_decision is not None and best.acceptance_rate is not None:
            break
        if len(seen) == 1:  # only follow links found on the first page
            cand = [h for t, h in links if h and urlparse(h).netloc.endswith(host.split(".", 1)[-1])
                    and (LINK_PAT.search(t or "") or LINK_PAT.search(urlparse(h).path))
                    and not re.search(r"login|signin|cart|subscribe|\.pdf$", h, re.I)]
            # prefer explicit metrics/insights pages
            cand.sort(key=lambda h: (0 if re.search(r"metric|insight|statistic", h, re.I) else 1, len(h)))
            queue.extend(list(dict.fromkeys(cand))[:follow])
    if not best.any() and lm is not None and texts:
        best.fill_from(extract_metrics_llm("\n\n".join(texts)[:20000], "homepage", ref.homepage, lm))
    return best if best.any() else None


# --------------------------------------------------------------------------- orchestration
def harvest(refs: list[JournalRef], out_csv: str, *, use_crossref=True, use_homepages=True,
            catalog_urls: Iterable[str] = (), lm=None, http: Http | None = None, notify: Callable = print,
            use_scirev: bool = True,
            browser_kw: dict | None = None, skip_domains: set[str] = frozenset(),
            progress: Callable[[dict], None] | None = None) -> pd.DataFrame:
    """progress(event) is called on every step: {"phase", "i", "total", "title", "step", "counts", "found"}."""
    http = http or Http()
    counts = {"with_metrics": 0, "nothing_found": 0, "blocked": 0, "done": 0}

    def report(**ev):
        if progress:
            try:
                progress({**ev, "counts": dict(counts)})
            except Exception:
                pass  # a display problem must never stop the collection
    ckpt = Path(out_csv).with_suffix(".checkpoint.jsonl")
    done: dict[str, dict] = {}
    if ckpt.exists():
        cleaned = 0
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            md = d.get("metrics")
            if md and md.get("days_acceptance") is not None and md["days_acceptance"] < MIN_PLAUSIBLE_ACCEPT_DAYS:
                md["days_acceptance"] = None  # left over from before the plausibility check
                for k in ("sources", "urls", "reported"):
                    (md.get(k) or {}).pop("days_acceptance", None)
                cleaned += 1
            done[d["key"]] = d
        if cleaned:
            notify(f"Removed implausible time-to-acceptance values (< {MIN_PLAUSIBLE_ACCEPT_DAYS} days) "
                   f"from {cleaned} earlier records.")
        notify(f"Resuming: {len(done)} journals already processed ({ckpt.name}).")

    def key(r: JournalRef):
        return r.issn or "t:" + norm_title(r.title)

    def save(r: JournalRef, m: Metrics | None, stage: str):
        rec = done.get(key(r), {"key": key(r), "title": r.title, "issn": r.issn, "publisher": r.publisher,
                                "stages": [], "metrics": None})
        if m:
            cur = Metrics(**rec["metrics"]) if rec["metrics"] else Metrics()
            if not rec["metrics"]:
                cur = m
            else:
                # first-found wins per metric: publisher pages are visited before Crossref is computed
                cur.fill_from(m)
            rec["metrics"] = asdict(cur)
        rec["stages"] = sorted(set(rec["stages"]) | {stage})
        done[key(r)] = rec
        with ckpt.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by_title = {norm_title(r.title): r for r in refs}
    br = None
    blocked_count: dict[str, int] = {d: 2 for d in skip_domains}  # treated as already blocked
    blocked_rows: list[dict] = []

    def dom(u: str) -> str:
        h = urlparse(u or "").netloc.lower()
        return h[4:] if h.startswith("www.") else h
    try:
        # 3) catalogue pages first (cheap: many journals per page)
        if catalog_urls:
            for url in catalog_urls:
                if f"catalog:{url}" in done:
                    continue
                br = br or Browser(notify=notify, **(browser_kw or {}))
                try:
                    text, _, _ = br.get(url)
                except Exception as ex:
                    notify(f"catalogue page failed: {url} ({ex})")
                    continue
                rows = extract_catalog(text, "catalogue", url)
                notify(f"{url}: {len(rows)} journals")
                for title, m in rows:
                    r = by_title.get(norm_title(title)) or JournalRef(title=title)
                    if norm_title(title) not in by_title:
                        refs.append(r)
                        by_title[norm_title(title)] = r
                    save(r, m, "catalog")
                done[f"catalog:{url}"] = {"key": f"catalog:{url}", "stages": ["catalog"]}
                with ckpt.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(done[f"catalog:{url}"]) + "\n")

        # 2) journal homepages, 1) Crossref
        if use_homepages:
            resolve_homepages(refs, http, notify, progress=lambda e: report(**e))
        total = len(refs)
        for n, r in enumerate(refs, 1):
            rec = done.get(key(r), {})
            stages = set(rec.get("stages", []))
            have = Metrics(**rec["metrics"]) if rec.get("metrics") else Metrics()
            wanted = {"homepage"} if use_homepages and r.homepage else set()
            wanted |= {"scirev"} if use_scirev else set()
            wanted |= {"crossref"} if use_crossref and r.issns else set()
            if wanted <= stages:  # finished in an earlier run
                _tally(done.get(key(r)), counts)
                report(phase="journals", i=n, total=total, title=r.title, step="already done")
                continue
            if use_homepages and "homepage" not in stages and r.homepage and \
                    (have.days_first_decision is None or have.acceptance_rate is None):
                d = dom(r.homepage)
                report(phase="journals", i=n, total=total, title=r.title, step=f"homepage ({d})")
                if blocked_count.get(d, 0) >= 2:
                    counts["blocked"] += 1
                    blocked_rows.append({"Journal": r.title, "ISSN": r.issn or "", "URL": r.homepage,
                                         "Reason": f"{d} blocks automated browsers"})
                else:
                    br = br or Browser(notify=notify, **(browser_kw or {}))
                    notify(f"[{n}/{total}] {r.title}: {r.homepage}")
                    try:
                        save(r, homepage_metrics(r, br, lm=lm, log=notify), "homepage")
                    except Blocked as b:
                        counts["blocked"] += 1
                        blocked_count[d] = blocked_count.get(d, 0) + 1
                        blocked_rows.append({"Journal": r.title, "ISSN": r.issn or "", "URL": r.homepage,
                                             "Reason": f"{b} kept showing its bot check"})
                        if blocked_count[d] == 2:
                            notify(f"{d} keeps blocking the automated browser; skipping its other journals "
                                   f"(Crossref dates are still collected). They're listed in the .blocked.csv file.")
            if use_scirev and "scirev" not in stages:
                from .scirev import SciRev
                report(phase="journals", i=n, total=total, title=r.title, step="SciRev")
                sr = SciRev(http)
                try:
                    stt = sr.lookup(r.title)
                except Exception as ex:
                    notify(f"  SciRev ({r.title}): {errmsg(ex, 120)}")
                    stt = None
                m = None
                if stt:
                    m = Metrics(source=stt.source, url=stt.url, scirev={
                        "first": stt.first_round_days, "total": stt.total_handling_days,
                        "imm": stt.immediate_rejection_days, "n": stt.n_reports, "src": stt.source, "url": stt.url})
                save(r, m, "scirev")
            if use_crossref and "crossref" not in stages and r.issns:
                report(phase="journals", i=n, total=total, title=r.title, step="Crossref")
                m = None
                try:
                    m = crossref_speed(r.issns, http)
                except Exception as ex:  # network trouble: report briefly, keep going
                    notify(f"  crossref ({r.title}): {type(ex).__name__}: {errmsg(ex, 120)}")
                save(r, m, "crossref")
            found = _tally(done.get(key(r)), counts)
            report(phase="journal_done", i=n, total=total, title=r.title, step="done", found=found)
    except KeyboardInterrupt:
        notify("Stopped. Run the same command again to resume.")
    finally:
        if br:
            br.close()
        df = write_csv(done, out_csv)
        report(phase="done", i=len(refs), total=len(refs), title="", step="finished")
        notify(f"Wrote {len(df)} journals with at least one metric -> {out_csv}")
        if blocked_rows:
            bp = Path(out_csv).with_suffix(".blocked.csv")
            pd.DataFrame(blocked_rows).drop_duplicates("URL").to_csv(bp, index=False, encoding="utf-8-sig")
            notify(f"{len(blocked_rows)} journal pages couldn't be read (bot checks) -> {bp.name}. "
                   f"Open them in your normal browser and add the figures to the CSV by hand if you need them.")
    return df


FOUND_NAMES = {"acceptance_rate": "acceptance rate", "days_first_decision": "first decision",
               "days_acceptance": "acceptance", "days_publication": "publication",
               "impact_factor": "impact factor", "citescore": "CiteScore"}


def _tally(rec: dict | None, counts: dict) -> list[str]:
    """Count one finished journal; return the names of the metrics found for it."""
    counts["done"] += 1
    md = (rec or {}).get("metrics") or {}
    found = [name for f, name in FOUND_NAMES.items() if md.get(f) is not None]
    if md.get("scirev"):
        found.append(f"SciRev (n={md['scirev'].get('n')})")
    counts["with_metrics" if found else "nothing_found"] += 1
    return found


def write_csv(done: dict, out_csv: str) -> pd.DataFrame:
    """One row per journal; every metric has its own source (with reliability) and URL column."""
    from .provenance import label
    rows, today = [], date.today().isoformat()
    for rec in done.values():
        md = rec.get("metrics")
        if not md or not rec.get("title"):
            continue
        m = Metrics(**md)
        if not m.any() and m.impact_factor is None and not m.scirev:
            continue
        row = {"Journal": rec["title"], "ISSN": rec.get("issn") or "", "Publisher": rec.get("publisher") or ""}
        for f, name in METRIC_COLS:
            v, b = getattr(m, f), _base(name)
            if v is None:
                row[name] = row[f"{b} as published"] = row[f"{b} source"] = row[f"{b} URL"] = ""
                continue
            row[name] = round(v * 100, 1) if f == "acceptance_rate" else (round(v) if f.startswith("days_") else v)
            row[f"{b} as published"] = m.reported.get(f, "")
            src = m.sources.get(f) or m.source
            row[f"{b} source"] = label(src.split(";")[0].split("<-")[-1].strip()) if src else ""
            row[f"{b} URL"] = m.urls.get(f) or m.url
        sr = m.scirev or {}
        fmt = lambda x: round(x) if x is not None else ""  # noqa: E731
        row.update({"SciRev first review round (days)": fmt(sr.get("first")),
                    "SciRev total handling time (days)": fmt(sr.get("total")),
                    "SciRev immediate rejection (days)": fmt(sr.get("imm")), "SciRev reports (n)": sr.get("n", ""),
                    "SciRev source": label(sr.get("src")) if sr else "", "SciRev URL": sr.get("url", ""),
                    "Checked": today})
        rows.append(row)
    df = pd.DataFrame(rows, columns=OUT_COLS)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")  # -sig so Excel shows characters correctly
    return df
