"""Command line: `jscout search`, `jscout build-trainset`, `jscout optimize`, `jscout finders`."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from .models import Filters, Manuscript

app = typer.Typer(add_completion=False, help="One place to find journals for a manuscript.")


def _set(values: Optional[str]) -> set[str]:
    return {v.strip() for v in values.split(",") if v.strip()} if values else set()


@app.command()
def search(
    title: str = typer.Option("", help="Manuscript title"),
    abstract: str = typer.Option("", help="Abstract text (or use --file)"),
    file: Optional[Path] = typer.Option(None, help="Manuscript .pdf/.docx/.txt"),
    access: str = typer.Option("oa,hybrid,subscription,unknown", help="Allowed access models"),
    quartiles: str = typer.Option("Q1,Q2,Q3,Q4", help="Allowed SCImago quartiles"),
    quartile_basis: str = typer.Option("sjr", help="sjr, jif or best"),
    max_apc: Optional[float] = typer.Option(None, help="Max APC in USD (OA journals)"),
    max_first_decision: Optional[float] = typer.Option(None, help="Max median days to first decision"),
    max_acceptance_days: Optional[float] = typer.Option(None, help="Max median days to acceptance"),
    min_acceptance_rate: Optional[float] = typer.Option(None, help="e.g. 0.2 for 20%"),
    publishers: str = typer.Option("", help="Only these publishers (comma list, substring match)"),
    require_index: str = typer.Option("", help="e.g. scopus or scopus,doaj"),
    drop_unknown: bool = typer.Option(False, help="Drop journals with missing values for active filters"),
    crossref_publishers: str = typer.Option("elsevier,springer-nature,wiley,taylor-francis,sage,emerald"),
    imports: list[str] = typer.Option([], "--import", help="finder export, as LABEL=path (repeatable)"),
    browser: str = typer.Option("", help="Open these finder sites in a browser you control: elsevier,wiley,springer,ieee"),
    scimago: Optional[Path] = typer.Option(None, help="SCImago CSV for quartiles (default: a scimagojr*.csv in this folder)"),
    metrics: list[Path] = typer.Option([], help="Your own metrics CSV/XLSX (repeatable)"),
    program: Optional[Path] = typer.Option(None, help="Optimized program JSON from `jscout optimize`"),
    scirev: bool = typer.Option(False, help="Add SciRev author-reported review times (one page per journal)"),
    lm: Optional[str] = typer.Option(None, help="Full LiteLLM id, e.g. ollama_chat/llama3.1:8b (default: from .env)"),
    provider: Optional[str] = typer.Option(None, help="openai, gemini, anthropic, ollama, ... (with --model)"),
    model: Optional[str] = typer.Option(None, help="Model name for --provider"),
    server: Optional[str] = typer.Option(None, "--server", "--ollama-url",
                                         help="Model server address, e.g. 192.168.1.20 for Ollama on another PC"),
    out: Path = typer.Option(Path("journals.xlsx"), help=".xlsx or .csv"),
):
    from .manuscript_io import load_manuscript
    from .pipeline import SearchConfig, search as run

    ms = load_manuscript(file, title or None) if file else Manuscript(title=title, abstract=abstract)
    if not ms.title:
        raise typer.BadParameter("give --title/--abstract or --file")
    qs = _set(quartiles)
    f = Filters(access=_set(access), quartiles=qs, quartile_basis=quartile_basis, max_apc_usd=max_apc,
                max_days_first_decision=max_first_decision, max_days_acceptance=max_acceptance_days,
                min_acceptance_rate=min_acceptance_rate, publishers=_set(publishers),
                require_indexing=_set(require_index), keep_unknown=not drop_unknown)
    cfg = SearchConfig(crossref_publishers=sorted(_set(crossref_publishers)),
                       imports=[tuple(reversed(i.split("=", 1))) for i in imports],
                       browser_sites=sorted(_set(browser)),
                       scimago_csv=str(scimago) if scimago else None,  # None: auto-detect scimagojr*.csv
                       metric_tables=[str(m) for m in metrics],
                       program_path=str(program) if program else None, use_scirev=scirev)
    if lm or provider or model:
        from .llm import lm_id
        cfg.lm, cfg.provider = lm or lm_id(provider, model), provider
    cfg.api_base = server
    keep, drop, pred = run(ms, cfg, f, log=lambda m: typer.echo(m, err=True))
    typer.echo(f"queries: {pred.queries}", err=True)
    if out.suffix == ".csv":
        keep.to_csv(out, index=False)
    else:
        with __import__("pandas").ExcelWriter(out) as xw:
            keep.to_excel(xw, sheet_name="recommended", index=False)
            drop.to_excel(xw, sheet_name="filtered_out", index=False)
    want = ["title", "publisher", "preference_score", "fit_score", "sjr_quartile", "access",
            "Submission to first decision (days)", "Acceptance rate (%)"]
    show = keep.head(15)[[c for c in want if c in keep]] if not keep.empty else keep
    typer.echo(show.to_string(index=False))
    typer.echo(f"\n{len(keep)} journals kept, {len(drop)} filtered out -> {out}")


@app.command("build-trainset")
def build_trainset(seed_issns: str = typer.Argument(..., help="Comma list of ISSNs of journals in your field"),
                   per_journal: int = 8, out: Path = Path("trainset.jsonl")):
    """Sample recent papers (with known venue) from OpenAlex to train and test the program."""
    from .data import openalex_examples
    exs = openalex_examples([s for s in seed_issns.split(",") if s.strip()], per_journal=per_journal)
    with out.open("w") as fh:
        for e in exs:
            fh.write(json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in e.toDict().items()}) + "\n")
    typer.echo(f"{len(exs)} examples -> {out}")


@app.command()
def optimize(trainset: Path, out: Path = Path("programs/recommender.json"),
             optimizer: str = typer.Option("mipro", help="mipro or gepa"),
             auto: str = typer.Option("light", help="light, medium, heavy"),
             lm: Optional[str] = None, prompt_lm: Optional[str] = None, threads: int = 8,
             crossref_publishers: str = typer.Option("", help="Finders used while optimizing (OpenAlex is always on)"),
             server: Optional[str] = typer.Option(None, "--server", "--ollama-url", help="Model server address")):
    """Optimize prompts/demos with DSPy; reports MRR@10 before/after on a held-out test split."""
    import dspy
    from .data import INPUTS, csv_examples
    from .optimize import optimize as run
    from .pipeline import SearchConfig

    if trainset.suffix == ".jsonl":
        exs = []
        for line in trainset.read_text().splitlines():
            d = json.loads(line)
            for k in ("exclude_work_ids", "exclude_dois"):
                d[k] = tuple(d.get(k) or ())
            exs.append(dspy.Example(**d).with_inputs(*INPUTS))
    else:
        exs = csv_examples(trainset)
    cfg = SearchConfig(crossref_publishers=sorted(_set(crossref_publishers)), api_base=server)
    rep = run(exs, cfg, str(out), optimizer=optimizer, auto=auto, task_lm=lm, prompt_lm=prompt_lm, threads=threads)
    typer.echo(json.dumps(rep, indent=2))


@app.command("harvest-metrics")
def harvest_metrics(
    journals: Optional[Path] = typer.Argument(None, help="SCImago CSV, Journal Scout results .xlsx, or any title/ISSN "
                                                       "table (default: a scimagojr*.csv in this folder)"),
    out: Path = typer.Option(Path("journal_metrics.csv"), help="Output CSV (load it in 'Your metrics tables')"),
    area: Optional[str] = typer.Option(None, help="SCImago area filter, e.g. 'Economics, Econometrics and Finance'"),
    category: Optional[str] = typer.Option(None, help="SCImago category filter, e.g. 'Economics and Econometrics'"),
    publisher: Optional[str] = typer.Option(None, help="Only journals from this publisher (substring)"),
    quartiles: str = typer.Option("", help="e.g. Q1,Q2"),
    limit: Optional[int] = typer.Option(None, help="Stop after N journals"),
    crossref: bool = typer.Option(True, help="Compute time to acceptance/publication from Crossref dates"),
    scirev: bool = typer.Option(True, help="Add SciRev author-reported review times (separate columns)"),
    homepages: bool = typer.Option(True, help="Read each journal's homepage + metrics page in your browser"),
    catalog: list[str] = typer.Option([], help="Catalogue URL(s); use {a..b} for page ranges, e.g. '...?page={1..40}'"),
    use_llm: bool = typer.Option(False, help="Use the .env model when the page wording isn't recognised"),
    server: Optional[str] = typer.Option(None, "--server", "--ollama-url", help="Model server address for --use-llm"),
    delay: str = typer.Option("4,9", help="Seconds between pages (min,max)"),
    skip_domains: str = typer.Option("", help="Don't open homepages on these sites, e.g. academic.oup.com"),
):
    """Collect acceptance rate, time to first decision, time to acceptance and time to publication."""
    from .harvest import JournalRef, harvest, load_journal_list
    import re as _re
    if journals is None and not catalog:
        from .enrich import find_scimago
        journals = find_scimago()
        if journals:
            typer.echo(f"Using {journals.name} from {journals.parent}")
    refs = load_journal_list(str(journals), area=area, category=category, publisher=publisher,
                             quartiles=_set(quartiles) or None, limit=limit) if journals else []
    urls = []
    for c in catalog:
        m = _re.search(r"\{(\d+)\.\.(\d+)\}", c)
        urls += [c[:m.start()] + str(i) + c[m.end():] for i in range(int(m.group(1)), int(m.group(2)) + 1)] if m else [c]
    skip = {d.strip().lower().removeprefix("www.") for d in skip_domains.split(",") if d.strip()}
    if not refs and not urls:
        raise typer.BadParameter("give a journal list and/or --catalog URLs")
    typer.echo(f"{len(refs)} journals, {len(urls)} catalogue pages")
    lm = None
    if use_llm:
        from .llm import build_lm
        lm = build_lm(api_base=server)
    lo, hi = (float(x) for x in delay.split(","))
    def show(ev):
        if ev["phase"] == "homepages":
            typer.echo(f"  homepages looked up: {ev['i']}/{ev['total']}")
        elif ev["phase"] == "journal_done":
            c = ev["counts"]
            what = ", ".join(ev.get("found") or []) or "nothing found"
            typer.echo(f"[{ev['i']}/{ev['total']}] {ev['title']}: {what}   "
                       f"(with metrics {c['with_metrics']} · nothing {c['nothing_found']} · blocked {c['blocked']})")
    harvest(refs, str(out), use_crossref=crossref, use_scirev=scirev, progress=show, use_homepages=homepages, catalog_urls=urls, lm=lm,
            notify=typer.echo, browser_kw={"delay": (lo, hi)}, skip_domains=skip)


@app.command("export-store")
def export_store(out: Path = typer.Option(Path("finder_metrics.csv"), help="CSV to write")):
    """Export every publisher-reported figure saved from your finder runs, with source and date per value."""
    from .enrich import MetricsStore
    st = MetricsStore()
    df = st.wide()
    df.to_csv(out, index=False, encoding="utf-8-sig")
    typer.echo(f"{len(df)} journals from {st.path} -> {out}")


@app.command()
def llm(test: bool = typer.Option(True, help="Send one tiny request to check the connection"),
        server: Optional[str] = typer.Option(None, "--server", "--ollama-url", help="Model server address")):
    """Show which LLM .env selects and which providers have credentials."""
    from . import ENV_FILE
    from .llm import PROVIDERS, build_lm, configured_providers, lm_id, ollama_models, test_lm
    typer.echo(f".env file: {ENV_FILE or 'none found (using shell environment)'}")
    typer.echo("Providers with credentials: " + ", ".join(PROVIDERS[k].label for k in configured_providers()))
    from .llm import ollama_root
    om = ollama_models(base=server)
    typer.echo(f"Ollama at {ollama_root(server)}: " + (", ".join(om) if om else "not reachable"))
    mid = lm_id()
    typer.echo(f"Selected model: {mid}")
    if test:
        try:
            typer.echo("Test reply: " + test_lm(build_lm(mid, api_base=server)))
        except Exception as ex:
            typer.echo(f"Test failed: {type(ex).__name__}: {str(ex)[:300]}", err=True)
            raise typer.Exit(1)


@app.command()
def finders():
    """List live finders and publisher finder websites you can import from."""
    from .finders import CROSSREF_MEMBERS, FINDER_WEBSITES
    typer.echo("Live (API): openalex, crossref[:" + "|".join(CROSSREF_MEMBERS) + "], springer-meta*, scopus*")
    typer.echo("  * need SPRINGER_API_KEY / ELSEVIER_API_KEY\nImport results from:")
    for k, v in FINDER_WEBSITES.items():
        typer.echo(f"  {k}: {v}")


if __name__ == "__main__":
    app()
