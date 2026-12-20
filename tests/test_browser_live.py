"""Drives a real Chrome against a local fake finder. Skipped unless JSCOUT_BROWSER_TEST=1
(needs Playwright and a display, e.g. `xvfb-run`)."""
import functools
import http.server
import os
import threading
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("JSCOUT_BROWSER_TEST") != "1", reason="set JSCOUT_BROWSER_TEST=1")
SITE = Path(__file__).parent / "fake_finder"


@pytest.fixture(scope="module")
def server():
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SITE))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_challenge_then_fill_then_json_capture(server):
    from journal_scout.browser_finders import run_in_browser
    from journal_scout.models import Manuscript
    msgs = []
    js = run_in_browser("elsevier", Manuscript("Remote work and productivity", "We study remote work and productivity."),
                        url=server + "/index.html", notify=msgs.append, timeout_s=60,
                        executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"))
    assert any("security check" in m for m in msgs)  # the user was asked to do the check
    assert [j.title for j in js] == ["Labour Economics", "Economic Modelling", "Journal of Policy Modeling"]
    assert js[0].days_to_first_decision == 21 and js[0].acceptance_rate == 0.12 and js[0].access == "hybrid"
    assert js[0].publisher == "Elsevier" and js[0].citescore == 4.1 and js[0].evidence[0].finder == "elsevier-jf"


def test_cookie_banner_rejected_and_unicode_capture(server, monkeypatch):
    import journal_scout.browser_finders as bf
    from journal_scout.models import Manuscript
    import pathlib
    real = pathlib.Path.write_text
    def cp1252_default(self, data, encoding=None, errors=None, newline=None):  # behave like Windows
        return real(self, data, encoding=encoding or "cp1252", errors=errors, newline=newline)
    monkeypatch.setattr(pathlib.Path, "write_text", cp1252_default)
    msgs = []
    js = bf.run_in_browser("springer", Manuscript("t", "abstract text"), url=server + "/banner.html",
                           notify=msgs.append, timeout_s=60,
                           executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"))
    assert [j.title.strip("\u200e") for j in js] == ["Labour Economics", "Economic Modelling", "Journal of Policy Modeling"]
    assert not any("couldn't fill" in m for m in msgs)
    assert not any("couldn't save" in m for m in msgs)


def test_ieee_layout_radios_box_button_and_download(server):
    import journal_scout.browser_finders as bf
    from journal_scout.models import Manuscript
    msgs, sent = [], {}
    from playwright.sync_api import Page
    orig_close = bf._download_results
    def spy(page, texts, finder, notify):  # read what the page received before the download
        sent.update(page.evaluate("window.sent"))
        return orig_close(page, texts, finder, notify)
    bf._download_results = spy
    try:
        js = bf.run_in_browser("ieee", Manuscript("Does remote work raise productivity?", "We study hybrid work in 200 firms.",
                                                  keywords=["remote work"]),
                               url=server + "/ieee.html", notify=msgs.append, timeout_s=90,
                               executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"))
    finally:
        bf._download_results = orig_close
    assert sent["scope"] == "per" and sent["mode"] == "ex" and sent["kw"] == ""
    assert sent["ex"].startswith("Does remote work raise productivity?") and "hybrid work in 200 firms" in sent["ex"] and "remote work" in sent["ex"]
    assert [j.title for j in js] == ["IEEE Transactions on Learning Technologies", "IEEE Transactions on Education", "IEEE Access"]
    assert js[0].impact_factor == 4.9 and js[0].issn_l == "1939-1382"
    assert any("download" in m for m in msgs) and not any("couldn't" in m for m in msgs)


def test_footer_cookie_text_is_not_a_banner(server):
    import time
    import journal_scout.browser_finders as bf
    from journal_scout.models import Manuscript
    msgs, t0 = [], time.time()
    js = bf.run_in_browser("elsevier", Manuscript("t", "abstract"), url=server + "/footer_cookie.html",
                           notify=msgs.append, timeout_s=60,
                           executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"))
    assert len(js) == 3 and not any("cookie banner" in m for m in msgs) and time.time() - t0 < 40


def test_wiley_match_my_abstract(server):
    import journal_scout.browser_finders as bf
    from journal_scout.models import Manuscript
    msgs, sent = [], {}
    orig = bf.journals_from_json
    def spy(payloads, finder):
        r = orig(payloads, finder)
        return r
    js = None
    from playwright.sync_api import sync_playwright  # noqa: F401
    orig_snap = bf._wait
    def wait_and_peek(page, ms):
        ok = orig_snap(page, ms)
        try:
            v = page.evaluate("window.sent || null")
            if v:
                sent.update(v)
        except Exception:
            pass
        return ok
    bf._wait = wait_and_peek
    try:
        js = bf.run_in_browser("wiley", Manuscript("Remote work and productivity", "We study hybrid work and output."),
                               url=server + "/wiley.html", notify=msgs.append, timeout_s=60,
                               executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"))
    finally:
        bf._wait = orig_snap
    assert sent == {"t": "Remote work and productivity", "a": "We study hybrid work and output.", "kw": "", "site": ""}
    assert len(js) == 3 and not any("couldn't" in m for m in msgs)
