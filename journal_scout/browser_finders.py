"""Run publisher journal finders in a real browser window that you can see and use.

The program opens the finder site in a visible Chrome window. If the site asks
you to prove you are human, you do that yourself in the window; the program
never touches the check and uses no tricks to avoid it. The program then
fills in your title and abstract and clicks the search button. If it can't
(the page changed), it tells you, and you paste and click yourself. Either
way it reads the results that appear in *your* session:

  1. JSON the page itself downloads (most finder front-ends fetch results
     as JSON) is captured and mined for journal records;
  2. otherwise HTML tables on the results page are read;
  3. otherwise the visible page text is handed to a small DSPy extractor.

When the results are showing, the program picks them up by itself; you can
also just close the tab to say "these are the results".

The browser keeps a profile in ~/.journal_scout/browser-profile, so cookies
(including a passed security check and your cookie-banner choice) persist
between runs and you are asked less often.

Please use this at human pace (one manuscript at a time) and within each
site's terms of use; it is a convenience for your own searches, not a crawler.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import dspy
from pydantic import BaseModel

from .finders import ALIASES, _rows_to_journals
from .models import Journal, Manuscript, errmsg

PROFILE_DIR = Path.home() / ".journal_scout" / "browser-profile"
CAPTURE_DIR = Path.home() / ".journal_scout" / "captures"


@dataclass
class FinderSite:
    key: str
    label: str
    url: str
    abstract_selectors: list[str]
    title_selectors: list[str] = field(default_factory=list)
    keyword_selectors: list[str] = field(default_factory=list)
    submit_texts: list[str] = field(default_factory=lambda: ["Find journals", "Find journal", "Search", "Match", "Submit"])
    max_abstract_chars: int = 5000
    results_hint: str = ""  # shown to the user
    choose_labels: list[str] = field(default_factory=list)  # radios/checkboxes to select first, by visible label
    abstract_near: str | None = None  # put the text in the box inside the block that shows this label
    combine: bool = False             # one box takes title + abstract + keywords together
    download_texts: list[str] = field(default_factory=list)  # results "Download" button(s) to read the file
    retoggle_labels: list[str] = field(default_factory=list)  # if submit is disabled: select these in order, retry


SITES: dict[str, FinderSite] = {
    "elsevier": FinderSite(
        "elsevier", "Elsevier Journal Finder", "https://journalfinder.elsevier.com/",
        abstract_selectors=['[aria-label="Enter your abstract"]', 'textarea', 'input[placeholder*="abstract" i]'],
        submit_texts=["Find journals"], max_abstract_chars=5000),
    "wiley": FinderSite(
        # Opens on "Search by keywords"; "Match my abstract" shows title + abstract boxes.
        "wiley", "Wiley Journal Finder", "https://www.wiley.com/en-us/journal-finder",
        choose_labels=["Match my abstract"],
        abstract_selectors=['textarea[name*="abstract" i]', 'textarea[placeholder*="abstract" i]',
                            'textarea[aria-label*="abstract" i]', 'textarea'],
        title_selectors=['input[name*="title" i]', 'input[placeholder*="title" i]', 'input[aria-label*="title" i]',
                         'textarea[placeholder*="title" i]', 'textarea[aria-label*="title" i]'],
        submit_texts=["Match my abstract", "Find matching journals", "Find journals", "Find Journals", "Match",
                      "Search"]),
    "springer": FinderSite(
        "springer", "Springer Nature Journal and funding finder", "https://link.springer.com/journals/browse-subject",
        # one box takes "title, abstract, or keywords" (max 5,000 characters)
        abstract_selectors=['textarea[aria-label*="abstract" i]', 'textarea[placeholder*="abstract" i]',
                            'input[aria-label*="abstract" i]', 'textarea'],
        submit_texts=["Find journals", "Find Journals", "Search"], max_abstract_chars=5000, combine=True,
        download_texts=["Download results", "Download"],
        results_hint="Springer can also download the list as .xlsx; you can import that file instead."),
    "ieee": FinderSite(
        # Page: "Both Periodicals and Conferences / Periodicals only / Conferences only", then two boxes:
        # "Enter keywords, key phrases, or article title" and "Extract keywords from your article".
        "ieee", "IEEE Publication Recommender", "https://publication-recommender.ieee.org/",
        choose_labels=["Periodicals only", "Extract keywords from your article"],
        abstract_near="Extract keywords from your article", combine=True, max_abstract_chars=20000,
        abstract_selectors=['textarea'],
        submit_texts=["Get Recommendation", "Update Recommendation", "Get Recommendations"],
        download_texts=["Download Results"],
        # the button only enables after the search type changes: switch to the keyword box and back
        retoggle_labels=["Enter keywords, key phrases, or article title", "Extract keywords from your article"]),
}

CHALLENGE_PAT = re.compile(r"just a moment|verify you are human|security verification|checking your browser|"
                           r"are you a robot|captcha", re.I)
ISSN_PAT = re.compile(r"\b\d{4}-\d{3}[\dXx]\b")


# --------------------------------------------------------------------------- parsing helpers (pure, testable)
def _words(key: str) -> str:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(key))
    return re.sub(r"[_\-.]+", " ", s).strip().lower()


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        name = f"{prefix} {_words(k)}".strip()
        if isinstance(v, dict) and len(v) <= 12:
            out.update(_flatten(v, name))
            # {"value": 21, "unit": "days"} style
            if "value" in v:
                out[name] = f'{v.get("value")} {v.get("unit", "")}'.strip()
        elif isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            out[name] = ", ".join(v)
        elif not isinstance(v, (dict, list)):
            out[name] = v
    return out


_TITLE_KEYS = {"title", "journal title", "journal name", "name", "display name", "publication title", "journal"}


def _looks_like_journal(flat: dict) -> bool:
    keys = set(flat)
    has_title = any(k in _TITLE_KEYS or k.endswith(" title") or k.endswith(" name") for k in keys)
    signals = sum(1 for k in keys for names in ALIASES.values() for n in names if n in k)
    return has_title and (signals >= 3 or any("issn" in k for k in keys))


def journals_from_json(payloads: list, finder: str) -> list[Journal]:
    """Find the biggest list of journal-like objects anywhere in captured JSON and convert it."""
    import pandas as pd
    best: list[dict] = []

    def walk(x):
        nonlocal best
        if isinstance(x, list):
            dicts = [e for e in x if isinstance(e, dict)]
            if len(dicts) >= 2:
                flats = [_flatten(e) for e in dicts]
                good = [f for f in flats if _looks_like_journal(f)]
                if len(good) >= max(2, len(flats) // 2) and len(good) > len(best):
                    best = good
            for e in x:
                walk(e)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)

    for p in payloads:
        walk(p)
    if not best:
        return []
    df = pd.DataFrame(best)
    # prefer the most specific title column so "publisher name" doesn't win
    for cand in ("journal title", "journal name", "title", "display name", "name"):
        if cand in df.columns:
            df = df.rename(columns={cand: "journal title"})
            break
    return _rows_to_journals(df, finder)


def journals_from_html(html: str, finder: str) -> list[Journal]:
    import pandas as pd
    from io import StringIO
    try:
        tables = pd.read_html(StringIO(html))
    except Exception:
        return []
    for t in sorted(tables, key=len, reverse=True):
        try:
            js = _rows_to_journals(t, finder)
            if len(js) >= 2:
                return js
        except ValueError:
            continue
    return []


class FinderRow(BaseModel):
    journal: str
    issn: str | None = None
    publisher: str | None = None
    match_score: str | None = None
    impact_factor: str | None = None
    citescore: str | None = None
    time_to_first_decision: str | None = None
    time_to_acceptance: str | None = None
    acceptance_rate: str | None = None
    open_access: str | None = None
    apc: str | None = None


class ExtractFinderResults(dspy.Signature):
    """Extract the ranked list of recommended journals from the visible text of a publisher's
    journal-finder results page. Keep the page's order. Copy values exactly as shown (with units);
    leave a field empty if the page does not show it. Ignore navigation, ads and cookie text."""
    page_text: str = dspy.InputField()
    journals: list[FinderRow] = dspy.OutputField()


def journals_from_text(text: str, finder: str, lm=None) -> list[Journal]:
    import pandas as pd
    if not text.strip():
        return []
    with dspy.context(lm=lm) if lm else _null():
        rows = dspy.Predict(ExtractFinderResults)(page_text=text[:30000]).journals or []
    if not rows:
        return []
    df = pd.DataFrame([r.model_dump() for r in rows]).rename(columns={
        "journal": "journal title", "match_score": "match", "impact_factor": "impact factor",
        "time_to_first_decision": "time to first decision", "time_to_acceptance": "time to acceptance",
        "acceptance_rate": "acceptance rate", "open_access": "open access"})
    return _rows_to_journals(df, finder)


class _null:
    def __enter__(self): return self
    def __exit__(self, *a): return False


# --------------------------------------------------------------------------- the browser session
# Cookie banners: we only ever press the privacy-preserving choice; otherwise we ask you.
REJECT_PAT = re.compile(r"^\s*(reject( all| optional)?( cookies)?|decline( all)?|deny|only (necessary|essential)|"
                        r"(use )?(necessary|essential)( cookies)? only|accept (only )?(necessary|essential)( cookies)?|"
                        r"continue without accepting)\s*$", re.I)
BANNER_SEL = ("dialog[open], [role=dialog], .cc-banner, #onetrust-banner-sdk, #CybotCookiebotDialog, "
              "[id*=cookie i][class*=banner i], [class*=cookie-banner i], [aria-label*=cookie i]")


def _alive(page) -> bool:
    try:
        return not page.is_closed()
    except Exception:
        return False


def _wait(page, ms: int) -> bool:
    """Sleep in the page; False if the user closed the tab/browser meanwhile."""
    try:
        page.wait_for_timeout(ms)
        return True
    except Exception:
        return False


def _frames(page):
    try:
        return [page.main_frame, *[f for f in page.frames if f != page.main_frame]]
    except Exception:
        return []


NOT_ABSTRACT = re.compile(r"keyword|search", re.I)


def _is_text_box(el, avoid: re.Pattern | None) -> bool:
    try:
        if not (el.is_visible() and el.is_editable()):
            return False
        kind = el.evaluate("""e => e.isContentEditable ? 'text' : e.tagName === 'TEXTAREA' ? 'text' :
            (e.tagName === 'INPUT' && ['text', 'search', ''].includes((e.getAttribute('type') || '').toLowerCase())) ? 'text' : 'other'""")
        if kind != "text":  # radio buttons, checkboxes, selects: never type into them
            return False
        if avoid is None:
            return True
        hint = " ".join(filter(None, (el.get_attribute(a) for a in ("placeholder", "aria-label", "name", "id"))))
        # a keyword-only / site-search box; a box for "title, abstract, or keywords" is fine
        return not (avoid.search(hint) and not re.search(r"abstract|manuscript", hint, re.I))
    except Exception:
        return False


def _first_visible(page, selectors: list[str], hint: str = "abstract|manuscript", avoid: re.Pattern | None = NOT_ABSTRACT):
    for fr in _frames(page):
        for sel in selectors:
            try:
                loc = fr.locator(sel)
                for i in range(min(loc.count(), 5)):
                    el = loc.nth(i)
                    if _is_text_box(el, avoid):
                        return el
            except Exception:
                continue
        # by placeholder / label, then the biggest visible text area
        for getter in (lambda f: f.get_by_placeholder(re.compile(hint, re.I)),
                       lambda f: f.get_by_label(re.compile(hint, re.I))):
            try:
                loc = getter(fr)
                for i in range(min(loc.count(), 5)):
                    if _is_text_box(loc.nth(i), avoid):
                        return loc.nth(i)
            except Exception:
                continue
    return None


def _choose(page, label: str) -> bool:
    """Select a radio button / checkbox by its visible label."""
    rx = re.compile(re.escape(label), re.I)
    for fr in _frames(page):
        for role in ("radio", "checkbox"):
            try:
                el = fr.get_by_role(role, name=rx)
                if el.count() and el.first.is_visible():
                    el.first.check(timeout=4000)
                    return True
            except Exception:
                pass
        try:
            el = fr.get_by_label(rx)
            if el.count():
                el.first.check(timeout=4000)
                return True
        except Exception:
            pass
        try:  # label text not linked to its input: click the text itself
            el = fr.get_by_text(rx)
            if el.count() and el.first.is_visible():
                el.first.click(timeout=4000)
                return True
        except Exception:
            pass
    return False


def _box_near(page, label: str):
    """The text box inside the smallest block that contains `label`."""
    for fr in _frames(page):
        try:
            anchor = fr.get_by_text(re.compile(re.escape(label), re.I)).first
            if not anchor.count():
                continue
            box = anchor.locator("xpath=ancestor::*[.//textarea or .//input[@type='text'] or .//*[@contenteditable='true']][1]")
            el = box.locator("textarea, input[type=text], [contenteditable=true]").first
            if el.count() and el.is_visible():
                return el
        except Exception:
            continue
    return None


def _download_results(page, texts: list[str], finder: str, notify) -> list[Journal]:
    """Press the site's own 'Download results' button and read the file it gives."""
    for txt in texts:
        rx = re.compile(re.escape(txt), re.I)
        for getter in (lambda: page.get_by_role("button", name=rx), lambda: page.get_by_role("link", name=rx)):
            try:
                el = getter()
                if not (el.count() and el.first.is_visible()):
                    continue
                with page.expect_download(timeout=20000) as dl:
                    el.first.click(timeout=5000)
                d = dl.value
                path = CAPTURE_DIR / f"{finder}-{time.strftime('%Y%m%d-%H%M%S')}-{d.suggested_filename}"
                d.save_as(str(path))
                js = _rows_from_file(path, finder)
                if js:
                    notify(f"Read {len(js)} journals from the site's download ({path.name}).")
                    return js
            except Exception:
                continue
    return []


def _rows_from_file(path, finder: str) -> list[Journal]:
    from .finders import read_finder_export
    try:
        js = read_finder_export(path, finder)
    except Exception:
        return []
    return js if len(js) >= 2 else []


CONSENT_BTN = re.compile(r"accept|agree|allow|reject|decline|necessary|essential|got it|ok\b", re.I)


def _cookie_banner_visible(page) -> bool:
    """A real consent banner: visible, mentions cookies, floats over the page (fixed/sticky or an open
    dialog) and has a consent button. Footer text like "We use cookies..." doesn't count."""
    try:
        loc = page.locator(BANNER_SEL)
        for i in range(min(loc.count(), 8)):
            el = loc.nth(i)
            if not el.is_visible():
                continue
            txt = (el.inner_text(timeout=1000) or "").lower()
            if "cookie" not in txt:
                continue
            floating = el.evaluate("""e => { for (let n = e; n && n !== document.body; n = n.parentElement) {
                const p = getComputedStyle(n).position; if (p === 'fixed' || p === 'sticky') return true; }
                return e.tagName === 'DIALOG' && e.open; }""")
            if not floating:
                continue
            btns = el.get_by_role("button", name=CONSENT_BTN)
            if btns.count():
                return True
        return False
    except Exception:
        return False


def _reject_cookies(page) -> bool:
    """Press a privacy-preserving button if a banner offers one. Never 'accept'."""
    try:
        btns = page.get_by_role("button", name=REJECT_PAT)
        for i in range(min(btns.count(), 5)):
            if btns.nth(i).is_visible():
                btns.nth(i).click(timeout=3000)
                _wait(page, 800)
                return True
    except Exception:
        pass
    return False


def _handle_cookie_banner(page, notify, label: str, wait_s: int = 60, ask: bool = True) -> None:
    """Try 'reject'; only if a real banner is still in the way, ask the user and wait."""
    if not _cookie_banner_visible(page):
        return
    if _reject_cookies(page) and not _cookie_banner_visible(page):
        return
    if not ask:
        return
    notify(f"{label}: please answer the cookie banner in the browser window (I won't accept cookies for you).")
    end = time.time() + wait_s
    while _alive(page) and time.time() < end and _cookie_banner_visible(page):
        _wait(page, 1000)


def _click_submit(page, texts: list[str]) -> bool:
    for fr in _frames(page):
        for txt in texts:
            try:
                btn = fr.get_by_role("button", name=re.compile(re.escape(txt), re.I))
                if btn.count() and btn.first.is_visible() and btn.first.is_enabled():
                    btn.first.click(timeout=5000)
                    return True
            except Exception:
                continue
    return False


def _save_capture(site_key: str, captured: list, html: str, notify) -> None:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    try:  # always UTF-8: Windows' default code page can't hold characters like U+200E / U+2028
        (CAPTURE_DIR / f"{site_key}-{stamp}.json").write_text(json.dumps(captured, ensure_ascii=False)[:5_000_000],
                                                             encoding="utf-8")
        (CAPTURE_DIR / f"{site_key}-{stamp}.html").write_text(html, encoding="utf-8", errors="replace")
    except Exception as ex:  # a debug copy must never cost you the results
        notify(f"(couldn't save debug capture: {ex})")


def _launch(pw, kw):
    """Start the persistent Chrome; fall back to Playwright's Chromium and, where the OS can't run
    Chrome's sandbox (e.g. as root on Linux), without it."""
    from playwright.sync_api import Error as PWError
    attempts = [dict(kw)]
    if "channel" in kw:
        attempts.append({k: v for k, v in kw.items() if k != "channel"})
    attempts += [{**a, "chromium_sandbox": False} for a in list(attempts)]
    err = None
    for a in attempts:
        try:
            return pw.chromium.launch_persistent_context(str(PROFILE_DIR), **a)
        except PWError as ex:
            err = ex
    raise err


def run_in_browser(site_key: str, ms: Manuscript, *, notify: Callable[[str], None] = print,
                   timeout_s: int = 600, auto_submit: bool = True, chrome_channel: str | None = "chrome",
                   executable_path: str | None = None, lm=None, url: str | None = None,
                   headless: bool = False) -> list[Journal]:
    """Open the finder, let the user pass any human check, fill the form, read the results."""
    from playwright.sync_api import sync_playwright, Error as PWError

    site = SITES[site_key]
    finder = f"{site_key}-jf"
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    captured: list = []
    last = {"html": "", "text": ""}
    found: list[Journal] = []

    with sync_playwright() as pw:
        kw = dict(headless=headless, viewport=None, args=["--start-maximized"], chromium_sandbox=True)
        if executable_path:
            kw["executable_path"] = executable_path
        elif chrome_channel:
            kw["channel"] = chrome_channel  # your installed Chrome; falls back below
        ctx = _launch(pw, kw)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()

        def on_response(resp):
            # Keep every JSON reply the page receives; the walker picks out journal lists.
            try:
                if "json" in (resp.headers.get("content-type") or "") and len(captured) < 400:
                    captured.append(resp.json())
            except Exception:
                pass
        page.on("response", on_response)

        def snapshot():
            try:
                last["html"] = page.content()
                last["text"] = page.inner_text("body")
            except Exception:
                pass

        try:
            page.goto(url or site.url, wait_until="domcontentloaded")
            deadline = time.time() + timeout_s

            # 1) human check, done by the user
            warned = False
            while _alive(page) and time.time() < deadline:
                snapshot()
                try:
                    title = page.title()
                except Exception:
                    break
                if not CHALLENGE_PAT.search(title + " " + last["text"][:2000]):
                    break
                if not warned:
                    notify(f"{site.label}: please complete the security check in the browser window.")
                    warned = True
                _wait(page, 1500)

            # 2) cookie banner, then fill and submit (best effort)
            filled = False
            if auto_submit and _alive(page):
                _wait(page, 1500)
                _handle_cookie_banner(page, notify, site.label, ask=False)  # reject if offered; don't wait yet
                for lab in site.choose_labels:
                    if not _choose(page, lab):
                        notify(f"{site.label}: couldn't select '{lab}'; please select it yourself.")
                box, t_end = None, time.time() + 20
                while box is None and _alive(page) and time.time() < t_end:
                    box = (_box_near(page, site.abstract_near) if site.abstract_near else None) \
                        or _first_visible(page, site.abstract_selectors)
                    if box is None:
                        _wait(page, 1000)
                if box:
                    try:
                        text = (f"{ms.title}\n\n{ms.abstract}" + (f"\n\nKeywords: {', '.join(ms.keywords)}"
                                                                     if ms.keywords else "")) if site.combine else ms.abstract
                        box.fill(text[: site.max_abstract_chars])
                        if not site.combine and site.title_selectors and \
                                (t := _first_visible(page, site.title_selectors, hint="title", avoid=NOT_ABSTRACT)) and t != box:
                            t.fill(ms.title)
                        if site.keyword_selectors and ms.keywords and (k := _first_visible(page, site.keyword_selectors, hint="keyword", avoid=None)):
                            k.fill(", ".join(ms.keywords))
                        filled = _click_submit(page, site.submit_texts)
                        if not filled and site.retoggle_labels:
                            for lab in site.retoggle_labels:
                                _choose(page, lab)
                                _wait(page, 600)
                            nb = (_box_near(page, site.abstract_near) if site.abstract_near else None) or box
                            try:
                                if not (nb.input_value() or "").strip():
                                    nb.fill(text[: site.max_abstract_chars])
                            except Exception:
                                pass
                            filled = _click_submit(page, site.submit_texts)
                        if not filled:  # a late banner may be in the way
                            _handle_cookie_banner(page, notify, site.label)
                            filled = _click_submit(page, site.submit_texts)
                    except Exception as ex:
                        notify(f"{site.label}: form step failed ({errmsg(ex)})")
                        filled = False
            if _alive(page):
                if not filled:
                    notify(f"{site.label}: I couldn't fill or submit the form automatically. Please paste your "
                           f"title/abstract in the browser and run the search. Close the tab when the results show.")
                else:
                    notify(f"{site.label}: searching… I'll read the results when they appear "
                           f"(or close the tab once you see them).")
                if site.results_hint:
                    notify(site.results_hint)

            # 3) wait for results (closing the tab means "these are the results")
            stable, prev_len = 0, -1
            while _alive(page) and time.time() < deadline:
                if not _wait(page, 2000):
                    break
                snapshot()
                found = journals_from_json(captured, finder)
                if len(found) >= 3:
                    _wait(page, 2500)  # let lazy-loaded rows arrive
                    snapshot()
                    found = journals_from_json(captured, finder) or found
                    break
                n = len(last["text"])
                stable = stable + 1 if abs(n - prev_len) < 50 and n > 300 else 0
                prev_len = n
                done_marker = filled and site.download_texts and any(
                    t.lower() in last["text"].lower() for t in site.download_texts)
                if (len(ISSN_PAT.findall(last["text"])) >= 3 or "results" in page.url.lower() or done_marker) \
                        and stable >= 2:
                    break
            if len(found) < 3 and site.download_texts and _alive(page):
                found = _download_results(page, site.download_texts, finder, notify) or found
        except PWError as ex:
            if _alive(page):
                notify(f"{site.label}: browser error ({errmsg(ex)}); reading what was captured.")
        finally:
            try:
                ctx.close()
            except Exception:
                pass

    _save_capture(site_key, captured, last["html"], notify)
    if not found:
        found = journals_from_json(captured, finder)
    if not found:
        found = journals_from_html(last["html"], finder)
    if not found:
        try:
            found = journals_from_text(last["text"], finder, lm=lm)
        except Exception as ex:
            notify(f"{site.label}: couldn't extract results from the page text ({ex}).")
    notify(f"{site.label}: read {len(found)} journals.")
    return found


class BrowserFinder:
    """Plugs a browser run into the pipeline like any other import."""

    def __init__(self, site_key: str, ms: Manuscript, **kw):
        self.name = f"{site_key}-jf"
        self.journals = run_in_browser(site_key, ms, **kw)

    def find(self, ctx, k: int = 30):
        return self.journals[:k]
