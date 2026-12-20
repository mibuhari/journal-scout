# Journal Scout user guide

Everything in detail: setup, every option, where each number comes from, and how to optimize the ranking with DSPy. For a short overview, see the [README](../README.md).

## Contents
- [How it works](#how-it-works)
- [Install](#install) · [Choosing the language model](#choosing-the-language-model-env)
- [Use](#use)
- [Publisher finder websites in a browser you control](#publisher-finder-websites-in-a-browser-you-control)
- [Collecting acceptance rates and review times](#collecting-acceptance-rates-and-review-times)
- [Quartile file found automatically](#quartile-file-found-automatically)
- [Units](#units) · [Provenance](#where-every-number-comes-from-provenance) · [Metric sources and limits](#where-each-metric-comes-from-and-its-limits)
- [Optimizing with DSPy](#optimizing-with-dspy)
- [Tests](#tests) · [Files](#files)

## How it works


```
title + abstract (+ full text)
        │
        ▼
  [LM] ManuscriptProfile ── discipline, contribution, methods, article type, 4–6 search queries
        │
        ▼
  Finders (one search per query, cached on disk)
    • OpenAlex           – similar papers across all publishers → vote for their journals
    • Crossref:<publisher> – the same, limited to one publisher (Elsevier, Springer Nature, Wiley,
                           T&F, SAGE, Emerald, MDPI, IEEE, OUP, CUP, Frontiers, PLOS, De Gruyter)
    • Springer Meta API / Scopus Search API (optional, need free keys)
    • Imports from publisher finder websites (Elsevier, Springer Nature, Wiley, IEEE, JANE …)
        │  merge by ISSN → title
        ▼
  [LM] JudgeShortlist ── fit 0–10, desk-reject risk, reason (for the top N)
        │
        ▼
  Enrichment: OpenAlex (OA, APC, 2-yr citedness, h-index, topics) · DOAJ (APC, weeks to publication)
              · SCImago CSV (quartile, SJR) · Scopus Serial Title API (CiteScore) · your own tables
        │
        ▼
  Filters (access, quartile, APC, days to 1st decision / acceptance, acceptance rate, publisher, indexing)
  + preference weights → Excel / CSV / web table, with the source of every value
```

## Install

Use a virtual environment, so Journal Scout's packages (DSPy, Streamlit, Playwright, pandas…) don't clash with other projects. If anything breaks, delete the `.venv` folder and install again.

```bash
python -m venv .venv                 # macOS / Linux: python3 -m venv .venv
.venv\Scripts\activate               # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt      # or: pip install -e ".[all]" for the jscout command
copy .env.example .env               # macOS / Linux: cp .env.example .env ; then edit .env
jscout llm                           # shows the selected model and sends one test request
```

Activate the environment each time you open a new terminal, before running the app or `jscout`. In PowerShell the activation script is `.venv\Scripts\Activate.ps1`; if scripts are blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. In VS Code, **Python: Select Interpreter** → the `.venv` one makes new terminals activate it automatically. `.gitignore` already keeps `.venv/` out of Git.

### Choosing the language model (.env)
All settings, including API keys, live in `.env` (loaded from the folder you start the app in, or
from the path in `JSCOUT_ENV_FILE`). Pick a provider and model:

| Provider | `JSCOUT_LLM_PROVIDER` | What else `.env` needs |
|---|---|---|
| Google Gemini | `gemini` | `GEMINI_API_KEY` |
| OpenAI | `openai` | `OPENAI_API_KEY` |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` |
| Ollama (local, free) | `ollama` | a running `ollama serve` (`OLLAMA_API_BASE` if not on localhost) |
| OpenRouter / Groq / Mistral / DeepSeek | `openrouter` / `groq` / `mistral` / `deepseek` | that provider's `*_API_KEY` |
| Azure OpenAI | `azure` | `AZURE_API_KEY`, `AZURE_API_BASE`, `AZURE_API_VERSION`; model = deployment name |
| LM Studio, vLLM, llama.cpp server | `openai_compatible` | `OPENAI_COMPATIBLE_BASE_URL` |

Set the model name with `JSCOUT_LLM_MODEL`, or give a full LiteLLM id in `JSCOUT_LM` (this overrides both). In the app you can switch provider and model from the sidebar. For Ollama it lists the models you have installed, and the **Test model** button checks the connection. On the command line, use `--provider ollama --model llama3.1:8b` or `--lm <litellm id>`. `JSCOUT_PROMPT_LM` lets `jscout optimize` use a stronger model for writing prompts.

**Ollama on another computer.** In the app, choose Ollama and type that machine's address in **Ollama server** (for example `192.168.1.20`; port 11434 is added). On the command line, use `--server 192.168.1.20`; in `.env`, use `OLLAMA_API_BASE=http://192.168.1.20:11434`. On the Ollama machine, set `OLLAMA_HOST=0.0.0.0` and restart Ollama so it accepts connections from the network, and allow port 11434 in its firewall. For an OpenAI-compatible server, put its URL in **Server URL**, for example `http://192.168.1.20:1234/v1`.

Small local models (under about 8B parameters) sometimes fail to return the structured list the fit judge asks for. If that happens, try a larger model or a hosted one.

## Use

**Web app** (the "single place"): `streamlit run app.py`

**Command line**
```bash
jscout search --file paper.docx \
  --access oa,hybrid --quartiles Q1,Q2 --max-apc 2500 --max-first-decision 60 \
  --import elsevier-jf=elsevier_results.tsv --import springer-jf=springer_export.csv \
  --metrics my_jcr_and_speed.xlsx --out shortlist.xlsx
```
`--drop-unknown` removes journals that have no value for an active filter. By default they're kept, because many journals don't publish their speed or acceptance figures.

**Python**
```python
from journal_scout.models import Manuscript, Filters
from journal_scout.pipeline import SearchConfig, Preferences, search
keep, dropped, pred = search(Manuscript(title, abstract), SearchConfig(),
                             Filters(access={"oa"}, quartiles={"Q1", "Q2"}, max_apc_usd=2000),
                             Preferences(speed=0.5))
```

## Publisher finder websites in a browser you control

Some finders (Wiley) put a "verify you are human" check in front of the page; others (Elsevier) don't.
Choose them with `--browser elsevier,wiley,springer,ieee` (or the sidebar in the app):

1. A normal, visible Chrome window opens on the finder (your installed Chrome; a separate profile
   in `~/.journal_scout/browser-profile` keeps cookies, so checks are rarer next time).
2. If there's a human check, **you** complete it in the window. The program waits; it never clicks it.
3. The program pastes your title/abstract (abstract trimmed to the site's 5,000-character limit) and
   presses the search button. If the page layout has changed, it asks you to do that by hand.
4. It reads the results from your session: the JSON the page itself downloads, else an HTML
   table, else the visible text via a small DSPy extractor. Close the tab to say "these are the
   results" if it hasn't picked them up on its own.
5. Raw captures are saved to `~/.journal_scout/captures/` so a parse can be redone or debugged.

```bash
pip install -e ".[browser]" && playwright install chromium   # Chromium is only a fallback if Chrome isn't installed
jscout search --file paper.docx --browser elsevier,wiley --access oa,hybrid --out shortlist.xlsx
```
Use it at human pace, one manuscript at a time, and within each site's terms (Elsevier's site, for
example, reserves rights over text and data mining). The Streamlit app opens the window on the
machine it runs on, so run it locally.

## Collecting acceptance rates and review times

**In the app:** the **Collect metrics** tab works on "Journals from my last search", or on a list you upload (SCImago CSV, a results file, or any table of titles and ISSNs). It runs the collection, shows progress, and gives you the CSV to download. Three other downloads are available: the metrics of the journals in your current results (on the Find journals tab), every figure saved from earlier finder runs, and the list of pages that couldn't be read.

**On the command line:** `jscout harvest-metrics`.

This builds `journal_metrics.csv`, which you then load under "Your metrics tables". It uses three sources:

1. **Crossref dates (no browser, every publisher that deposits them):** median days from received to accepted, and from accepted to published, over the journal's last two years of articles.
2. **Journal homepages (your browser):** each journal's homepage, plus up to two of its "metrics", "insights" or "about" pages. The harvester reads the figures publishers post there (Elsevier Journal Insights, Springer, Wiley, T&F, Emerald, CUP, IOP, MDPI and others). Homepages come from OpenAlex. If a site shows a human check or a cookie banner, you answer it; the harvester never accepts cookies for you.
3. **Catalogue pages (your browser):** pages that list figures for many journals at once.

```bash
# every Economics journal in your SCImago file (with ISSNs), Q1-Q2 only, at human pace
jscout harvest-metrics "scimagojr 2024.csv" --area "Economics, Econometrics and Finance" --quartiles Q1,Q2

# just the journals Journal Scout recommended for one paper
jscout harvest-metrics journal_shortlist.xlsx --out shortlist_metrics.csv

# Emerald's catalogue: about 40 pages, each listing acceptance rate and time to first decision
jscout harvest-metrics --catalog "https://emeraldgrouppublishing.com/publish-with-us/publish-in-a-journal/find-a-journal?page={1..40}"

# Crossref only (fast, no browser):  --no-homepages      browser only:  --no-crossref
# pages worded unusually: add --use-llm (uses the .env model)
```
Progress is saved in `<out>.checkpoint.jsonl`. Stop with Ctrl+C and run the same command again to resume. The `Source` and `Source URL` columns record where each number came from. Publisher-posted figures always win over values computed from Crossref.

At the default 4–9 seconds between pages, about 300 journals takes roughly 1–2 hours. Start with your area and quartiles, and keep it within each site's terms of use.

## Quartile file found automatically

Put the SCImago download in the folder you start the app or `jscout` from, and it's used without being named. Names like `scimagojr 2024.csv`, `scimagojr_2025.csv` and `SCImagoJR 2023 - Economics.csv` are recognised; `~/.journal_scout/` is checked too. If there are several, the latest year wins. A worldwide file beats a single-country export, such as `scimagojr_2024_US.csv` or a file whose Country column has only one value, and a single-country file produces a warning. `JSCOUT_SCIMAGO` in `.env`, an uploaded file, or `--scimago` override the automatic choice. `harvest-metrics` with no journal list also uses the found file.

## Units

Every duration is in **days**, rounded to whole days, and the column name says so: for example "Submission to first decision (days)". Weeks are converted at ×7 and months at ×30.4. Next to each value, an **"… as published"** column shows the figure exactly as the source wrote it ("3 weeks", "median received→accepted of 42 articles"), so you can check the conversion. Acceptance rate is a percentage, so 12.5 means 12.5%. DOAJ measures submission to publication, which is a different interval from the publishers' acceptance to publication, so it has its own column.

Implausible values are dropped, not shown. Time to acceptance under 14 days is one example: it usually means a publisher deposits the date of the *revised* version as "received". Same-day and partial dates from Crossref are ignored too.

## Where every number comes from (provenance)

Every metric has its own `…_source` column, which names the source and gives a reliability class:

| Class | Meaning | Examples |
|---|---|---|
| `[publisher-reported]` | the publisher's own figure | Elsevier / Wiley / Springer / IEEE finder results, journal homepage, catalogue page, DOAJ |
| `[computed]` | calculated by Journal Scout, with sample size | median received→accepted days from Crossref (n = articles) |
| `[author-reported]` | individual authors' reports on SciRev; small, self-selected samples | SciRev first review round (n = reports) |
| `[your data]` | a table you loaded | JCR export, IEEE title list |
| `[index]` / `[heuristic]` | citation databases / an inference | SCImago quartile / hybrid OA guessed from OA share |

SciRev values are **never mixed into** the publisher columns. They appear as `scirev_first_round_days`, `scirev_total_days`, `scirev_immediate_reject_days` and `scirev_n`, with a link to the SciRev page. Turn them on with `--scirev`, or the SciRev checkbox in the app; `harvest-metrics` includes them by default. Only SciRev's journal pages are read, and its robots.txt is honoured, so the `/search/` page is never used.

**Saved finder metrics.** Every publisher-reported figure that a finder run shows you (Elsevier, Wiley, Springer, IEEE, homepages, catalogues) is saved to `~/.journal_scout/metrics_store.csv`, with its source and date. Later searches reuse those figures, labelled "(saved <date>)", but they never overwrite fresh values. `jscout export-store --out finder_metrics.csv` exports them as one row per journal, with value, source and date columns for each metric.

## Where each metric comes from (and its limits)

| Metric | Source(s) | Coverage |
|---|---|---|
| Open access / hybrid / subscription | DOAJ, OpenAlex `is_oa`; hybrid is inferred from the share of OA papers (marked `openalex(heuristic)`) | all journals |
| APC (USD) | DOAJ, OpenAlex (list price), finder imports | fully OA journals; hybrid APCs only via imports or your tables |
| Quartile, SJR | SCImago CSV (free download; use the **worldwide** list, not a single-country export) | Scopus-indexed titles |
| CiteScore | Scopus Serial Title API, finder imports | needs Elsevier key |
| Impact factor, JCR quartile, WoS index (SCIE/SSCI/ESCI) | **only** from finder imports or tables you load, e.g. the IEEE Title List .xlsx (JCR is licensed). Choose the quartile basis with `--quartile-basis sjr\|jif\|best` | titles in the tables you load |
| Days to first decision / acceptance, acceptance rate | publisher finder results (browser or pasted), journal homepages and catalogue pages via `harvest-metrics`, Crossref dates (time to acceptance only) | patchy: many journals publish none |
| Days to publication | publisher pages and Crossref (acceptance → publication); DOAJ (submission → publication, its own column) | patchy |

Downloads also include a `sources_of_values` column listing every field's source in one place. Your own tables override the other sources.

### Why do publisher websites go through import?
Elsevier, Wiley, T&F and IEEE don't offer public APIs for their journal finders, and scraping them would break their terms and whenever a page changes. Instead you can:
1. Use the **Crossref publisher-scoped finders**. These do the same job (find similar papers published by that publisher) through an open API.
2. **Paste or upload** the results from the finder websites. Springer Nature's finder exports a CSV. For the others, you can copy the results table or just the list of journal names. Column names are matched automatically (`ALIASES` in `finders.py`), and values such as "5 weeks", "22%" and "$3,300" are parsed.

## Optimizing with DSPy

The program makes two language-model calls per manuscript: `profile` (writes the search queries) and `judge` (rates how well each shortlisted journal fits). Retrieval is plain Python and is cached, so after the first pass an optimizer run makes no further API calls for it.

**Ground truth:** for each training paper, the right answer is the journal it was actually published in. To prevent leakage, each example excludes the paper itself and uses only papers published *before* it as evidence.

```bash
# 1. sample ~8 recent papers each from journals in (and near) your field; include near-misses
jscout build-trainset 0002-8282,0033-5533,0022-3808,0012-9682,... --per-journal 8 --out econ.jsonl   # ISSNs of journals in your field
#    or use your own CSV: title,abstract,journal,issn[,publication_date,doi]

# 2. optimize (MIPROv2 by default; GEPA uses text feedback on *why* the gold journal was missed)
jscout optimize econ.jsonl --optimizer mipro --auto light --out programs/econ.json
jscout optimize econ.jsonl --optimizer gepa --prompt-lm openai/gpt-4.1 --out programs/econ_gepa.json

# 3. use it
jscout search --file paper.pdf --program programs/econ.json
```
The data is split into train, validation and a held-out test set. `programs/<name>.report.json` records **MRR@10 on the test split before and after** optimization, so you can see whether it actually helped. Aim for 60 or more examples drawn from 10–20 journals. A field-specific program (one for economics, say, one for education) usually does better than a single general one.

**Cost guide:** one search is 2 language-model calls. A `light` MIPROv2 run on about 60 examples typically makes a few hundred to a few thousand calls, so with a mini-class model expect a few US dollars.

## Tests
`pytest` runs fully offline: all APIs are mocked and the language model is DSPy's `DummyLM`.

## Files
- `journal_scout/finders.py` – live finders, import parser, unit parsers
- `journal_scout/enrich.py` – merge and the OpenAlex, DOAJ, SCImago, Scopus and user-table enrichers
- `journal_scout/program.py` – DSPy signatures, module, metrics (`mrr_at_10`, `gepa_metric`)
- `journal_scout/data.py` – training-set builders; `optimize.py` – optimizer runs
- `journal_scout/pipeline.py` – `search()` plus filters and preference ranking; `cli.py`; `app.py` (Streamlit)
