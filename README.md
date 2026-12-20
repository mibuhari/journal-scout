# Journal Scout

[![DOI](https://zenodo.org/badge/github/1504076832.svg)](https://doi.org/10.5281/zenodo.25442847)


**Where should I submit this paper?** Journal Scout runs your manuscript through several journal finders at once (Elsevier, Wiley, Springer Nature and IEEE, plus OpenAlex and Crossref across all publishers). It merges the suggestions into one list, adds open access, APC, quartile, time to first decision and acceptance rate, and ranks the journals with a [DSPy](https://dspy.ai) program you can optimize. Every number shows where it came from and how far to trust it.

[![Tests](https://github.com/mibuhari/journal-scout/actions/workflows/tests.yml/badge.svg)](https://github.com/mibuhari/journal-scout/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

![Journal Scout results: journals ranked by topical fit, with quartile and access model](docs/images/02-results.png)
<sub>Screenshot with sample data.</sub>

## Why

Each publisher's journal finder only recommends that publisher's own journals. The figures that decide where to submit are scattered and hard to compare: acceptance rate, review speed, APC and quartile. Some are reported by publishers, some are calculated, and some come from individual authors. Journal Scout puts them side by side, filters them, and keeps each value's source visible.

## What it does

- **One search, many finders:** OpenAlex and Crossref (all publishers, or one publisher at a time), the Springer Nature and Scopus APIs (with free keys), and the **Elsevier, Wiley, Springer Nature and IEEE finder websites**. For those websites, a visible browser window opens and fills in your abstract; if a site asks you to prove you're human, you do that yourself.
- **Filters:** open access / hybrid / subscription, quartile (SCImago or JCR), maximum APC, time to first decision, time to acceptance, minimum acceptance rate, publisher, and indexing (Scopus, Web of Science, DOAJ).
- **Ranking you control:** a language model judges topical fit and desk-reject risk. You set the weights for fit, quartile, speed, acceptance rate, APC and agreement between finders.
- **Provenance on every value:** each figure is tagged `[publisher-reported]`, `[computed]` (from Crossref article dates, with sample size), `[author-reported]` (SciRev, with number of reports), `[your data]`, `[index]` or `[heuristic]`, and shown alongside the original wording (for example "3 weeks").
- **Metric collection:** builds a CSV of acceptance rates and review times for any list of journals (your results, a SCImago export, any table), from journal homepages, publisher catalogues, Crossref and SciRev. It resumes if stopped.
- **Any language model:** Gemini, OpenAI, Anthropic, OpenRouter, Groq, Mistral, DeepSeek or Azure, or a free local model through **Ollama** (on your computer or another one on your network), set in a `.env` file.
- **Optimizable with DSPy:** train the ranker on papers whose journals are known (MIPROv2 or GEPA), and see the before/after score on held-out papers.

| Find journals | Every value with its source | Collect metrics |
|---|---|---|
| ![](docs/images/01-manuscript.png) | ![](docs/images/03-metrics-sources.png) | ![](docs/images/04-collect-metrics.png) |

## Quick start

Python 3.10 or newer. Using a virtual environment keeps Journal Scout's packages apart from your other projects.

**Windows** (Command Prompt or the VS Code terminal)

```bat
git clone https://github.com/mibuhari/journal-scout.git
cd journal-scout
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

**macOS / Linux**

```bash
git clone https://github.com/mibuhari/journal-scout.git
cd journal-scout
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Edit `.env` to choose a model and add its key, or point it at Ollama. Next time, activate the environment again (`.venv\Scripts\activate` or `source .venv/bin/activate`) before `streamlit run app.py`. In PowerShell, use `.venv\Scripts\Activate.ps1`; if it's blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. In VS Code, choose **Python: Select Interpreter** (Ctrl+Shift+P) and pick the one in `.venv`, so new terminals activate it automatically.

1. Pick a model in the sidebar and press **Test model**.
2. Paste your title and abstract (or upload the PDF / Word file) and press **Find journals**.
3. For quartiles, put SCImago's free journal list (`scimagojr 2025.csv` from [scimagojr.com](https://www.scimagojr.com/journalrank.php), Country: *All*) in the folder. It's picked up automatically.

Command line (inside the activated environment, after `pip install -e ".[all]"`):

```bash
jscout search --file paper.docx --browser elsevier,wiley,springer,ieee \
  --access oa,hybrid --quartiles Q1,Q2 --max-first-decision 60 --out shortlist.xlsx
jscout harvest-metrics shortlist.xlsx --out journal_metrics.csv
```

On Windows, `python -m journal_scout ...` works if the `jscout` command isn't found.

**Full documentation:** [docs/USER_GUIDE.md](docs/USER_GUIDE.md), covering every option, the browser finders, metric collection, units, provenance and DSPy optimization.

## Responsible use

- **You stay in control of publisher websites.** They're opened in a visible browser on your own computer, at human pace, one manuscript at a time. Journal Scout never solves "verify you are human" checks and never accepts cookie banners for you. If a site keeps blocking automated browsers, it's skipped and listed so you can check it by hand. Please use each site within its terms of use.
- **SciRev** is read only from its journal pages, respecting its robots.txt.
- **Your manuscript text** goes only to the finders you choose and to the language model you configure. With Ollama, the model runs on your own machine.
- **Treat the figures as guides, not facts.** Publishers measure acceptance rate and review times differently, author reports are small samples, and some implausible values are dropped automatically. Always check the journal's own pages before submitting.

## Limitations

- Many journals publish no acceptance rate or review times, so expect gaps.
- Impact factors and JCR quartiles are licensed data. They appear only if you load a table that contains them, such as a publisher's title list.
- Publisher websites change. If a finder stops filling in automatically, the program asks you to do that step by hand, and an issue report helps fix it quickly.
- The topical-fit judgement is made by a language model. Larger models judge better, and very small local models (under about 8B parameters) may fail to return scores.

## Contributing

Bug reports, new finder sites, metric sources and translations are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). The test suite runs offline: `pip install -r requirements-dev.txt && pytest`.

## Citing

If Journal Scout helps your research or teaching, please cite it. GitHub's **Cite this repository** button uses [CITATION.cff](CITATION.cff).

> Buhari, S. M. (2026). *Journal Scout: finding the right journal with publisher finders, open scholarly data and DSPy* (Version 0.1.0) [Computer software]. https://github.com/mibuhari/journal-scout

## Acknowledgements

Built on [DSPy](https://dspy.ai), with open data from [OpenAlex](https://openalex.org), [Crossref](https://www.crossref.org), [DOAJ](https://doaj.org), [SCImago Journal Rank](https://www.scimagojr.com) and [SciRev](https://scirev.org). Journal Scout is an independent project, not affiliated with or endorsed by any publisher or data provider named here.

## License

[MIT](LICENSE) © 2026 Seyed M Buhari, King Abdulaziz University
