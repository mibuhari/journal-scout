"""Real Chrome against local fake pages. Run with JSCOUT_BROWSER_TEST=1 under a display (xvfb-run)."""
import functools, http.server, os, threading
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


def test_harvest_homepage_and_catalog(server, tmp_path):
    from journal_scout.harvest import JournalRef, harvest
    msgs = []
    refs = [JournalRef(title="Labour Economics", homepage=server + "/journal_home.html")]
    df = harvest(refs, str(tmp_path / "m.csv"), use_crossref=False, catalog_urls=[server + "/catalog.html"],
                 notify=msgs.append, browser_kw={"delay": (0.1, 0.2),
                                                 "executable_path": os.environ.get("CHROME", "/usr/bin/google-chrome")})
    got = {r["Journal"]: r for r in df.to_dict("records")}
    le = got["Labour Economics"]
    assert le["Time to first decision (days)"] == 14 and le["Time to first decision as published"].endswith("14 days")
    assert le["Acceptance rate (%)"] == 12.0 and le["Time to acceptance (days)"] == 160
    assert got["Journal of Workplace Studies"]["Time to first decision (days)"] == 45
    assert got["Journal of Service Management"]["Acceptance rate (%)"] == 7.5
    assert any("security check" in m for m in msgs)
    # resume: a second run does no browser work and keeps the rows
    df2 = harvest(refs, str(tmp_path / "m.csv"), use_crossref=False, catalog_urls=[server + "/catalog.html"],
                  notify=msgs.append, browser_kw={"executable_path": "/nonexistent"})
    assert len(df2) == 3


def test_looping_bot_check_is_skipped_per_site(server, tmp_path):
    import time
    import journal_scout.harvest as hv
    from journal_scout.harvest import JournalRef, harvest
    orig = hv.Browser.get
    hv.Browser.get = lambda self, url, wait_human_s=3: orig(self, url, wait_human_s)  # short wait for the test
    try:
        msgs = []
        refs = [JournalRef(title=f"J{i}", homepage=server + f"/loop_check.html?j={i}") for i in range(4)]
        t0 = time.time()
        harvest(refs, str(tmp_path / "m.csv"), use_crossref=False, notify=msgs.append,
                browser_kw={"delay": (0.1, 0.2), "executable_path": os.environ.get("CHROME", "/usr/bin/google-chrome")})
    finally:
        hv.Browser.get = orig
    import pandas as pd
    b = pd.read_csv(tmp_path / "m.blocked.csv")
    assert len(b) == 4 and any("skipping its other journals" in m for m in msgs)
    assert time.time() - t0 < 60  # only two pages were actually tried
