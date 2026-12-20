"""One-call entry point used by the CLI and the web app."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import dspy
import pandas as pd

from .enrich import MetricsTable, ScimagoTable, enrich_all
from .finders import CrossrefFinder, ImportFinder, OpenAlexFinder, ScopusFinder, SpringerMetaFinder
from .http import Http
from .models import Filters, Journal, Manuscript
from .program import JournalRecommender


@dataclass
class Preferences:
    """How much you care about each thing besides topical fit (0 = ignore). Used only for the
    'preference score' column; topical fit is never overridden, only re-weighted."""
    fit: float = 1.0
    quartile: float = 0.3
    speed: float = 0.2          # faster first decision is better
    acceptance: float = 0.1     # higher acceptance rate is better
    low_apc: float = 0.0
    consensus: float = 0.1      # proposed by several finders


QSCORE = {"Q1": 1.0, "Q2": 0.7, "Q3": 0.4, "Q4": 0.15}


def preference_score(j: Journal, p: Preferences) -> float:
    parts = [(p.fit, j.final_score or 0)]
    parts.append((p.quartile, QSCORE.get(j.sjr_quartile, 0.3)))
    if j.days_to_first_decision is not None:
        parts.append((p.speed, max(0.0, 1 - j.days_to_first_decision / 120)))
    if j.acceptance_rate is not None:
        parts.append((p.acceptance, min(1.0, j.acceptance_rate / 0.5)))
    if j.access == "oa" and j.apc_usd is not None:
        parts.append((p.low_apc, max(0.0, 1 - j.apc_usd / 4000)))
    parts.append((p.consensus, min(1.0, (len({e.finder.split(':')[0] for e in j.evidence}) - 1) / 2)))
    w = sum(a for a, _ in parts) or 1
    return sum(a * b for a, b in parts) / w


@dataclass
class SearchConfig:
    lm: str | None = None          # LiteLLM id; None = read from .env (JSCOUT_LM or PROVIDER+MODEL)
    provider: str | None = None    # only needed to disambiguate "openai_compatible"
    api_base: str | None = None    # server address override, e.g. Ollama on another machine
    program_path: str | None = None         # optimized program saved by `jscout optimize`
    crossref_publishers: list[str] = field(default_factory=lambda: ["elsevier", "springer-nature", "wiley", "taylor-francis", "sage", "emerald"])
    use_openalex: bool = True
    use_crossref_all: bool = False
    use_springer_api: bool = bool(os.environ.get("SPRINGER_API_KEY"))
    use_scopus_api: bool = bool(os.environ.get("ELSEVIER_API_KEY"))
    imports: list[tuple[str, str]] = field(default_factory=list)  # (path_or_text, finder_label)
    browser_sites: list[str] = field(default_factory=list)  # e.g. ["elsevier", "wiley"]: opens a window you control
    scimago_csv: str | None = None  # None = JSCOUT_SCIMAGO, else a scimagojr*.csv found in the current folder
    metric_tables: list[str] = field(default_factory=list)
    use_scirev: bool = False        # author-reported review times (slower: one page per journal)
    use_store: bool = True          # reuse publisher figures saved from earlier finder runs, and save new ones
    shortlist: int = 20
    from_year: int = 2018


def build_finders(cfg: SearchConfig, http: Http):
    fs = []
    if cfg.use_openalex:
        fs.append(OpenAlexFinder(http))
    if cfg.use_crossref_all:
        fs.append(CrossrefFinder(None, http))
    fs += [CrossrefFinder(p, http) for p in cfg.crossref_publishers]
    if cfg.use_springer_api:
        fs.append(SpringerMetaFinder(http=http))
    if cfg.use_scopus_api:
        fs.append(ScopusFinder(http=http))
    return fs


def build_program(cfg: SearchConfig, http: Http | None = None) -> JournalRecommender:
    http = http or Http()
    prog = JournalRecommender(build_finders(cfg, http), shortlist=cfg.shortlist, from_year=cfg.from_year)
    if cfg.program_path and Path(cfg.program_path).exists():
        prog.load(cfg.program_path)
    return prog


# Every duration is converted to DAYS (weeks x 7, months x 30.4) and rounded to whole days.
# The "... as published" column shows the figure exactly as the source wrote it.
DISPLAY = {
    "days_to_first_decision": "Submission to first decision (days)",
    "days_to_acceptance": "Submission to acceptance (days)",
    "days_to_publication": "Acceptance to publication (days)",
    "days_submission_to_publication": "Submission to publication, DOAJ (days)",
    "scirev_first_round_days": "SciRev first review round (days)",
    "scirev_total_days": "SciRev total handling time (days)",
    "scirev_immediate_reject_days": "SciRev immediate rejection (days)",
    "scirev_n": "SciRev reports (n)",
    "acceptance_rate": "Acceptance rate (%)",
    "apc_usd": "APC (USD)",
}


def readable(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for f in DISPLAY:
        if f in df and f.startswith(("days_", "scirev_")) and f != "scirev_n":
            df[f] = pd.to_numeric(df[f], errors="coerce").round(0).astype("Int64")
    if "acceptance_rate" in df:
        df["acceptance_rate"] = (pd.to_numeric(df["acceptance_rate"], errors="coerce") * 100).round(1)
    ren = {}
    for f, name in DISPLAY.items():
        base = name.rsplit(" (", 1)[0]
        ren[f] = name
        ren[f"{f}_source"] = f"{base} source"
        ren[f"{f}_as_published"] = f"{base} as published"
    df = df.rename(columns=ren)
    # put each metric's 'as published' and 'source' right after it
    cols = list(df.columns)
    for f, name in DISPLAY.items():
        base = name.rsplit(" (", 1)[0]
        for extra in (f"{base} as published", f"{base} source"):
            if name in cols and extra in cols:
                cols.remove(extra)
                cols.insert(cols.index(name) + 1 + (extra.endswith("source") and f"{base} as published" in cols), extra)
    return df[cols]


def resolve_lm(cfg: SearchConfig):
    """The LM for this run: an explicit cfg.lm, else one already configured in code, else .env."""
    from .llm import build_lm, lm_id
    if cfg.lm:
        return build_lm(cfg.lm, provider=cfg.provider, api_base=cfg.api_base)
    if dspy.settings.lm is not None:
        return dspy.settings.lm
    return build_lm(lm_id(), provider=cfg.provider, api_base=cfg.api_base)


def search(ms: Manuscript, cfg: SearchConfig, filters: Filters | None = None, prefs: Preferences | None = None,
           http: Http | None = None, log=print, lm=None) -> tuple[pd.DataFrame, pd.DataFrame, dspy.Prediction]:
    """Returns (kept, filtered_out, raw_prediction).

    The LM is applied with dspy.context (not dspy.configure), so the model can change between
    searches and the call is safe from Streamlit's worker threads."""
    with dspy.context(lm=lm or resolve_lm(cfg)):
        return _search(ms, cfg, filters, prefs, http, log)


def _search(ms, cfg, filters, prefs, http, log):
    http = http or Http()
    prog = build_program(cfg, http)
    imports = [ImportFinder(src, label).journals for src, label in cfg.imports]
    if cfg.browser_sites:
        from .browser_finders import run_in_browser
        for site in cfg.browser_sites:
            try:
                imports.append(run_in_browser(site, ms, notify=log))
            except Exception as ex:
                log(f"{site} browser finder failed: {ex}")
    pred = prog(title=ms.title, abstract=ms.abstract, text=ms.full_text, extra_candidates=imports)
    for e in pred.errors:
        log("finder error: " + e)
    from .enrich import find_scimago, scimago_country
    sc_path = cfg.scimago_csv if cfg.scimago_csv and Path(cfg.scimago_csv).exists() else find_scimago()
    scimago = ScimagoTable(sc_path) if sc_path else None
    if scimago and not cfg.scimago_csv:
        log(f"Quartiles from {Path(sc_path).name} (found in {Path(sc_path).parent}).")
    if scimago and (cty := scimago_country(Path(sc_path))):
        log(f"Note: {Path(sc_path).name} only lists journals from {cty}. Download the worldwide list from "
            f"scimagojr.com/journalrank.php (Country: All) for full quartile coverage.")
    tables = [MetricsTable(t) for t in cfg.metric_tables]
    from .enrich import MetricsStore
    store = MetricsStore() if cfg.use_store else None
    enrich_all(pred.ranked, http=http, scimago=scimago, tables=tables, on_error=log,
               use_scirev=cfg.use_scirev, store=store)
    if store is not None:
        n = store.record(pred.ranked)
        if n:
            log(f"Saved {n} publisher-reported figures from this run to {store.path} (reused in later searches).")
    if scimago:
        miss = scimago.stats["unmatched"]
        log(f"Quartile table: found {scimago.stats['matched']} of {len(pred.ranked)} journals"
            + ("" if scimago.stats["with_issn"] else " (table has no ISSN column, so matching is by title only)")
            + (f". Not in the table: {', '.join(miss[:12])}{' …' if len(miss) > 12 else ''}" if miss else ""))
    elif not sc_path:
        log("No quartile table loaded, so every quartile is unknown and the quartile filter can't remove anything.")

    filters, prefs = filters or Filters(), prefs or Preferences()
    keep, drop = [], []
    for j in pred.ranked:
        ok, why = filters.passes(j)
        row = j.to_row()
        row["preference_score"] = round(preference_score(j, prefs), 4)
        row["final_score"] = round(j.final_score or 0, 4)
        row["fit_rationale"] = j.fit_rationale
        row["sources_of_values"] = "; ".join(f"{k}<-{v}" for k, v in sorted(j.field_sources.items()))
        (keep if ok else drop).append(row if ok else {**row, "filtered_because": why})
    cols_first = ["title", "publisher", "preference_score", "final_score", "fit_score", "desk_reject_risk",
                  "sjr_quartile", "jif_quartile", "access", "apc_usd", "days_to_first_decision", "days_to_acceptance",
                  "days_to_publication", "days_submission_to_publication", "acceptance_rate", "scirev_first_round_days",
                  "scirev_total_days", "scirev_immediate_reject_days", "scirev_n", "citescore", "impact_factor", "wos_index", "sjr",
                  "two_yr_mean_citedness", "indexed_in", "finders", "n_finders", "issn_l", "homepage",
                  "fit_rationale"]
    def frame(rows):
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df = df.sort_values("preference_score", ascending=False)
        first = (["filtered_because"] if "filtered_because" in df else []) + cols_first
        df["sjr_quartile"] = df["sjr_quartile"].fillna("unknown")
        df = df[[c for c in first if c in df] + [c for c in df if c not in first]]
        return readable(df)
    return frame(keep), frame(drop), pred
