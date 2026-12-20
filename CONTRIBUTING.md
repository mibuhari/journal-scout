# Contributing to Journal Scout

Thank you for helping. Researchers from every field use different journals and publishers, so
reports from your own searches are the most valuable contribution.

## Ways to help

- **A finder website changed** (the form isn't filled in, or results aren't read): open an issue with the
  "Finder site changed" template. Attach the page the program saved in `~/.journal_scout/captures/`
  (remove anything private first).
- **Metrics read wrongly** from a journal page: open an issue with the journal's link, the figure on the page,
  and what Journal Scout recorded ("… as published" and "… source" columns).
- **A new finder or data source**: say which one, whether it has an official API, and its terms of use.
- **Code**: fork, create a branch, add or update a test, and open a pull request.

## Development setup

```bash
git clone https://github.com/<you>/journal-scout.git
cd journal-scout
python -m venv .venv
.venv\Scripts\activate                  # macOS / Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                                # offline: all web services and the model are mocked
JSCOUT_BROWSER_TEST=1 pytest          # also drives real Chrome against local test pages (needs a display)
```

## Ground rules

- Never add code that solves CAPTCHAs, hides automation, accepts cookie banners, or ignores robots.txt.
  Publisher websites are used only in a visible browser that the user controls.
- Keep every metric's provenance: new sources must set a source label (see `journal_scout/provenance.py`).
- Don't commit API keys, `.env` files, SCImago or JCR data, or captured pages.
- Be kind. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
