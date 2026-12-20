import os, tempfile
os.environ.setdefault("JSCOUT_CACHE", os.path.join(tempfile.mkdtemp(), "c.sqlite"))
import httpx
from journal_scout.http import Http
from journal_scout.models import Journal
from journal_scout.provenance import describe, label


def test_labels():
    assert describe("elsevier-jf") == ("Elsevier Journal Finder", "publisher-reported")
    assert describe("crossref dates (n=42)") == ("Computed from Crossref received/accepted/published dates (n=42)", "computed")
    assert describe("scirev (n=3)")[1] == "author-reported"
    assert describe("openalex(heuristic)")[1] == "heuristic"
    lab, rel = describe("table:journal_metrics.csv <- Journal homepage [publisher-reported]")
    assert rel == "publisher-reported" and "via journal_metrics.csv" in lab
    assert describe("store:wiley-jf@2026-12-19") == ("Wiley Journal Finder (saved 2026-12-19)", "publisher-reported")


def test_finder_values_saved_and_reused_with_source(tmp_path, monkeypatch):
    monkeypatch.setenv("JSCOUT_METRICS_STORE", str(tmp_path / "store.csv"))
    from journal_scout.enrich import MetricsStore
    from journal_scout.finders import read_finder_export
    js = read_finder_export("Journal\tISSN\tTime to first decision\tAcceptance rate\nLabour Economics\t0927-5371\t3 weeks\t12%",
                            "elsevier-jf")
    assert MetricsStore().record(js) == 2
    later = Journal(title="Labour Economics", issn_l="0927-5371")
    MetricsStore().enrich(later)
    assert later.days_to_first_decision == 21 and later.acceptance_rate == 0.12
    row = later.to_row()
    assert row["days_to_first_decision_source"].startswith("Elsevier Journal Finder (saved")
    assert row["days_to_first_decision_source"].endswith("[publisher-reported]")
    fresh = Journal(title="Labour Economics", issn_l="0927-5371", days_to_first_decision=14,
                    field_sources={"days_to_first_decision": "wiley-jf"})
    MetricsStore().enrich(fresh)
    assert fresh.days_to_first_decision == 14  # saved values never overwrite fresh ones
    w = MetricsStore().wide()
    assert w.iloc[0]["Time to first decision"] == "21 days" and "[publisher-reported]" in w.iloc[0]["Time to first decision source"]


def test_scirev_robots_and_parse():
    from journal_scout.scirev import SciRev
    page = ("<table><tr><th>Journal title</th><th>Dur. 1st rev. rnd</th><th>Tot. handling time</th><th>Imm. rejection time</th>"
            "<th>Outcome</th></tr><tr><td>A</td><td>6 weeks</td><td>10 weeks</td><td>n/a</td><td>Accepted</td></tr>"
            "<tr><td>A</td><td>10 weeks</td><td>n/a</td><td>n/a</td><td>Rejected</td></tr></table>")
    def h(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /search/\n")
        if req.url.path == "/journal/journal-of-workplace-studies/":
            return httpx.Response(200, text=page)
        return httpx.Response(404)
    sr = SciRev(Http(transport=httpx.MockTransport(h), cache=False))
    st = sr.lookup("Journal of Workplace Studies")
    assert st.first_round_days == 56 and st.n_reports == 2 and st.source == "scirev (n=2)"
    assert not sr.allowed("https://scirev.org/search/?q=x")
    assert sr.lookup("Nonexistent Journal") is None


def test_harvest_csv_roundtrip_keeps_sources(tmp_path):
    from dataclasses import asdict
    from journal_scout.enrich import MetricsTable
    from journal_scout.harvest import Metrics, write_csv
    m = Metrics(days_first_decision=26, acceptance_rate=0.075, sources={"days_first_decision": "catalogue",
                "acceptance_rate": "catalogue"}, urls={"days_first_decision": "u1", "acceptance_rate": "u1"},
                scirev={"first": 56.0, "total": 70.0, "imm": None, "n": 2, "src": "scirev (n=2)", "url": "s"})
    m2 = Metrics(days_acceptance=120, sources={"days_acceptance": "crossref dates (n=40)"}, urls={"days_acceptance": "c"})
    m.fill_from(m2)
    df = write_csv({"k": {"title": "Journal of Service Management", "issn": "1757-5818", "metrics": asdict(m)}},
                   str(tmp_path / "o.csv"))
    r = df.iloc[0]
    assert r["Time to first decision source"] == "Publisher catalogue page [publisher-reported]"
    assert r["Time to acceptance source"].startswith("Computed from Crossref") and r["Time to acceptance URL"] == "c"
    assert r["SciRev first review round (days)"] == 56 and "[author-reported]" in r["SciRev source"]
    assert r["Acceptance rate (%)"] == 7.5 and r["Time to first decision (days)"] == 26
    j = Journal(title="Journal of Service Management")
    MetricsTable(tmp_path / "o.csv").enrich(j)
    row = j.to_row()
    assert j.days_to_acceptance == 120 and row["days_to_acceptance_source"].endswith("[computed]")
    assert row["acceptance_rate_source"].endswith("[publisher-reported]")
    assert j.scirev_first_round_days == 56 and row["scirev_first_round_days_source"].endswith("[author-reported]")
