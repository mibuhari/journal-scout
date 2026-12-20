import os, tempfile
os.environ.setdefault("JSCOUT_CACHE", os.path.join(tempfile.mkdtemp(), "c.sqlite"))
import httpx
from journal_scout.harvest import crossref_speed, extract_catalog, extract_metrics, load_journal_list, write_csv
from journal_scout.http import Http


def test_publisher_phrasings():
    elsevier = ("Journal insights\nSubmission to first decision\n5 days\nSubmission to decision after review\n62 days\n"
                "Submission to acceptance\n147 days\nAcceptance to publication\n4 days\nAcceptance rate\n11%")
    m = extract_metrics(elsevier)
    assert (m.days_first_decision, m.days_acceptance, m.days_publication, m.acceptance_rate) == (5, 147, 4, 0.11)
    springer = "Journal metrics\nImpact factor 2.1\nSubmission to first decision (median) 25 days\nDownloads 96,064"
    m = extract_metrics(springer)
    assert m.days_first_decision == 25 and m.impact_factor == 2.1
    iop = ("Submission to first decision before peer review | 8 days |\nSubmission to first decision after peer review | 63 days |\n"
           "Submission to first decision overall (including articles rejected before peer review) | 17 days |\n"
           "Submission to final acceptance after peer review and any author revisions | 100 days |\nAcceptance rate* | 18% |")
    m = extract_metrics(iop)
    assert (m.days_first_decision, m.days_acceptance, m.acceptance_rate) == (17, 100, 0.18)
    mdpi = "Rapid Publication: manuscripts are peer-reviewed and a first decision is provided to authors approximately 18.6 days after submission; acceptance to publication is undertaken in 2.9 days"
    m = extract_metrics(mdpi)
    assert m.days_first_decision == 18.6 and m.days_publication == 2.9
    wiley = "Journal Metrics\nSubmission to first decision: 3 weeks\nAcceptance rate: 22%\n5-year impact factor 4.0\nImpact factor 3.1"
    m = extract_metrics(wiley)
    assert (m.days_first_decision, m.acceptance_rate, m.impact_factor) == (21, 0.22, 3.1)
    assert not extract_metrics("Editor in chief: J. Smith. Founded 1998. 12 issues per year.").any()


def test_catalog_blocks():
    text = ("Find a journal\nJournal of Service Management\n- Acceptance rate: 7.5%\n- Time to first decision: 26 days\n"
            "- Impact factor: 7.9\nJournal of Social Impact in Business Research\n- Acceptance rate: -\n- Time to first decision: -\n"
            "- Impact factor: -\nJournal of Workplace Studies\n- Acceptance rate: 12%\n- Time to first decision: 45 days\n")
    rows = extract_catalog(text, "catalogue", "u")
    assert [(t, m.acceptance_rate, m.days_first_decision) for t, m in rows] == [
        ("Journal of Service Management", 0.075, 26), ("Journal of Workplace Studies", 0.12, 45)]


def test_crossref_speed_and_csv(tmp_path):
    def item(r, a, p):
        return {"assertion": [{"name": "received", "value": r, "group": {"name": "publication_history"}},
                              {"name": "accepted", "value": a, "group": {"name": "publication_history"}}],
                "published": {"date-parts": [[int(x) for x in p.split("-")]]}}
    items = [item("2025-01-01", f"2025-0{k}-01", f"2025-0{k}-15") for k in range(2, 9)]  # 31..212 days
    items += [item("2025-03-01", "2025-03-01", "2025-03-10"), item("2025-03", "2025-04", "2025-04-20")]  # ignored
    http = Http(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"message": {"items": items}})), cache=False)
    m = crossref_speed("1234-5679", http)
    assert m.days_acceptance == 120 and m.days_publication == 14 and "n=7" in m.source
    from dataclasses import asdict
    df = write_csv({"k": {"title": "Journal of Workplace Studies", "issn": "1234-5679", "publisher": "Emerald",
                          "metrics": asdict(m)}}, str(tmp_path / "o.csv"))
    assert df.iloc[0]["Time to acceptance (days)"] == 120
    assert df.iloc[0]["Time to acceptance as published"] == "median received→accepted of 7 articles"
    # the CSV feeds straight into Journal Scout as a metrics table
    from journal_scout.enrich import MetricsTable
    from journal_scout.models import Journal
    j = Journal(title="x", issn_l="1234-5679")
    MetricsTable(tmp_path / "o.csv").enrich(j)
    assert j.days_to_acceptance == 120 and j.days_to_publication == 14


def test_load_journal_list_from_scimago(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text('Rank;Sourceid;Title;Type;Issn;Publisher;SJR Best Quartile;Categories;Areas\n'
                 '1;1;Labour Economics;journal;"09275371";Elsevier;Q1;Economics and Econometrics (Q1);Economics, Econometrics and Finance\n'
                 '2;2;Cell;journal;"00928674";Cell Press;Q1;Cell Biology (Q1);Biochemistry\n'
                 '3;3;Some Book Series;book series;"12345679";X;Q3;Economics (Q3);Economics, Econometrics and Finance\n')
    refs = load_journal_list(str(p), area="Economics, Econometrics and Finance")
    assert [(r.title, r.issn) for r in refs] == [("Labour Economics", "0927-5371")]


def test_implausible_acceptance_dropped():
    def item(r, a):
        return {"assertion": [{"name": "received", "value": r, "group": {"name": "publication_history"}},
                              {"name": "accepted", "value": a, "group": {"name": "publication_history"}}]}
    items = [item("2025-01-10", "2025-01-11")] * 8  # "received" = revised version: 1 day
    http = Http(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"message": {"items": items}})), cache=False)
    assert crossref_speed("0000-0000", http) is None
    assert extract_metrics("Submission to acceptance\n1 Reviewer guidelines").days_acceptance is None
    assert extract_metrics("Submission to acceptance\n98 days").days_acceptance == 98


def test_resume_cleans_old_implausible_values(tmp_path):
    import json
    from journal_scout.harvest import harvest
    ck = tmp_path / "m.checkpoint.jsonl"
    ck.write_text(json.dumps({"key": "0000-0001", "title": "J", "issn": "0000-0001", "stages": ["crossref", "homepage", "scirev"],
                              "metrics": {"days_acceptance": 1.0, "days_first_decision": 30.0,
                                          "sources": {"days_acceptance": "crossref dates (n=9)", "days_first_decision": "homepage"}}}) + "\n")
    msgs = []
    df = harvest([], str(tmp_path / "m.csv"), use_crossref=False, use_homepages=False, use_scirev=False, notify=msgs.append)
    assert df.iloc[0]["Time to acceptance (days)"] in ("", None) or str(df.iloc[0]["Time to acceptance (days)"]) == "nan"
    assert df.iloc[0]["Time to first decision (days)"] == 30 and any("implausible" in m for m in msgs)


def test_crossref_uses_all_issns_and_falls_back_without_select():
    calls = []
    def h(req):
        calls.append(req.url.params)
        if "select" in req.url.params:
            return httpx.Response(400, json={"message": "bad select"})
        return httpx.Response(200, json={"message": {"items": []}})
    assert crossref_speed(["1097-4172", "0092-8674"], Http(transport=httpx.MockTransport(h), cache=False)) is None
    assert "issn:1097-4172,issn:0092-8674" in calls[0]["filter"] and "select" not in calls[-1]


def test_progress_events_and_empty_error_message(tmp_path):
    from journal_scout.harvest import JournalRef, harvest
    def h(req):
        if req.url.host == "api.crossref.org":
            return httpx.Response(500)  # error whose message may be empty
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="")
        return httpx.Response(404)
    import journal_scout.http as H
    orig = H.time.sleep
    H.time.sleep = lambda s: None
    try:
        ev = []
        harvest([JournalRef(title="A", issn="0000-0019", issns=["0000-0019"])], str(tmp_path / "m.csv"),
                use_homepages=False, http=Http(transport=httpx.MockTransport(h), cache=False),
                progress=ev.append, notify=lambda m: None)
    finally:
        H.time.sleep = orig
    phases = [e["phase"] for e in ev]
    assert phases[-1] == "done" and "journal_done" in phases and ev[-1]["counts"]["done"] == 1
