"""Offline tests: all HTTP is mocked and the LM is DSPy's DummyLM."""
import json
import os
import tempfile

import dspy
import httpx
import pytest
from dspy.utils import DummyLM

os.environ["JSCOUT_CACHE"] = os.path.join(tempfile.mkdtemp(), "c.sqlite")
os.environ["JSCOUT_METRICS_STORE"] = os.path.join(tempfile.mkdtemp(), "store.csv")

from journal_scout.enrich import ScimagoTable, merge  # noqa: E402
from journal_scout.finders import (CrossrefFinder, OpenAlexFinder, SearchContext, parse_days, parse_money,  # noqa: E402
                                   parse_rate, read_finder_export)
from journal_scout.http import Http  # noqa: E402
from journal_scout.models import Filters, Journal, Manuscript, norm_issn  # noqa: E402
from journal_scout.program import JournalRecommender, gepa_metric, mrr_at_10  # noqa: E402

LABOUR = {"id": "https://openalex.org/S1", "display_name": "Labour Economics", "issn_l": "0927-5371",
          "issn": ["0927-5371"], "host_organization_name": "Elsevier BV", "is_oa": False, "is_in_doaj": False,
          "apc_usd": 3450, "summary_stats": {"2yr_mean_citedness": 2.1, "h_index": 90}, "works_count": 2000,
          "oa_works_count": 400, "topics": [{"display_name": "Labor market dynamics"}], "homepage_url": "http://x"}
IJM = {"id": "https://openalex.org/S2", "display_name": "Journal of Workplace Studies",
       "issn_l": "1234-5679", "issn": ["1234-5679"], "host_organization_name": "Emerald", "is_oa": False,
       "is_in_doaj": False, "apc_usd": None, "summary_stats": {"2yr_mean_citedness": 1.8, "h_index": 70},
       "works_count": 3000, "oa_works_count": 30, "topics": [{"display_name": "Employment and welfare"}]}
OAJ = {"id": "https://openalex.org/S3", "display_name": "Economies", "issn_l": "2227-7099", "issn": ["2227-7099"],
       "host_organization_name": "MDPI", "is_oa": True, "is_in_doaj": True, "apc_usd": 1800,
       "summary_stats": {"2yr_mean_citedness": 2.0, "h_index": 30}, "works_count": 900, "oa_works_count": 900,
       "topics": [{"display_name": "Economic growth"}]}
SOURCES = {s["id"]: s for s in (LABOUR, IJM, OAJ)}


def work(i, src, title):
    return {"id": f"https://openalex.org/W{i}", "doi": f"https://doi.org/10.1/{i}", "title": title,
            "primary_location": {"source": {"id": src["id"], "display_name": src["display_name"]}}}


def handler(request: httpx.Request) -> httpx.Response:
    u = request.url
    if u.host == "api.openalex.org" and u.path == "/works":
        res = [work(0, IJM, "Remote work and productivity in mid-sized firms"),  # the paper itself (excluded in eval)
               work(1, LABOUR, "Public sector hiring and youth unemployment"),
               work(2, IJM, "Hybrid work arrangements and output"), work(3, LABOUR, "Search frictions"),
               work(4, OAJ, "Digital tools and small-business growth")]
        return httpx.Response(200, json={"results": res})
    if u.host == "api.openalex.org" and u.path == "/sources":
        f = u.params["filter"]
        if f.startswith("openalex:"):
            ids = f.split(":", 1)[1].split("|")
            return httpx.Response(200, json={"results": [SOURCES[f"https://openalex.org/{i}"] for i in ids]})
        issns = f.split(":", 1)[1].split("|")
        return httpx.Response(200, json={"results": [s for s in SOURCES.values() if s["issn_l"] in issns]})
    if u.host == "api.crossref.org":
        assert "member:311" in u.params["filter"]
        return httpx.Response(200, json={"message": {"items": [
            {"DOI": "10.1/9", "title": ["Labour demand"], "container-title": ["Journal of Labor Research"],
             "ISSN": ["0195-3613", "1936-4768"], "publisher": "Wiley"}]}})
    if u.host == "doaj.org":
        if "2227-7099" in u.path:
            return httpx.Response(200, json={"results": [{"bibjson": {"apc": {"has_apc": True, "max": [{"price": 1800, "currency": "CHF"}]},
                                                                       "publication_time_weeks": 5}}]})
        return httpx.Response(200, json={"results": []})
    return httpx.Response(404)


@pytest.fixture
def http():
    return Http(transport=httpx.MockTransport(handler), cache=False)


def test_parsers():
    assert parse_days("5 weeks") == 35 and parse_days("43 days") == 43
    assert parse_rate("22%") == 0.22 and parse_rate("0.3") == 0.3
    assert parse_money("$3,300") == 3300 and parse_money("No APC") == 0
    assert norm_issn("0927537x") == "0927-537X" and norm_issn("1234567") == "0123-4567"


def test_import_and_merge(http):
    pasted = ("Journal\tISSN\tImpact factor\tTime to first decision\tAcceptance rate\tOpen access\n"
              "Labour Economics\t0927-5371\t2.3\t14 days\t12%\tHybrid\n"
              "Economic Modelling\t0264-9993\t4.2\t3 weeks\t21%\tSubscription\n")
    imp = read_finder_export(pasted, "elsevier-jf")
    assert imp[1].days_to_first_decision == 21 and imp[0].acceptance_rate == 0.12
    names = read_finder_export("1. Labour Economics\n2. Journal of Policy Modeling", "wiley-jf")
    assert [j.title for j in names] == ["Labour Economics", "Journal of Policy Modeling"]
    oa = OpenAlexFinder(http).find(SearchContext(["remote work"], Manuscript("t")), k=10)
    merged = merge([oa, imp, names])
    le = next(j for j in merged if j.title == "Labour Economics")
    assert {e.finder for e in le.evidence} == {"openalex", "elsevier-jf", "wiley-jf"}
    assert le.days_to_first_decision == 14 and le.field_sources["days_to_first_decision"] == "elsevier-jf"
    assert le.access == "hybrid"  # 20% OA papers in a subscription title


def test_crossref_publisher_scope(http):
    js = CrossrefFinder("wiley", http).find(SearchContext(["labour demand"], Manuscript("t")))
    assert js[0].title == "Journal of Labor Research" and js[0].issn_l == "0195-3613"


def test_filters():
    j = Journal(title="x", access="oa", apc_usd=2500, sjr_quartile="Q2", days_to_first_decision=40)
    assert Filters(max_apc_usd=3000).passes(j)[0]
    assert not Filters(max_apc_usd=2000).passes(j)[0]
    assert not Filters(quartiles={"Q1"}).passes(j)[0]
    assert not Filters(access={"subscription", "hybrid"}).passes(j)[0]
    assert not Filters(max_days_first_decision=30).passes(j)[0]
    unknown = Journal(title="y")
    assert Filters(quartiles={"Q1"}).passes(unknown)[0]
    assert not Filters(quartiles={"Q1"}, keep_unknown=False).passes(unknown)[0]


def test_scimago(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text('Rank;Sourceid;Title;Type;Issn;SJR;SJR Best Quartile;Publisher;Categories\n'
                 '1;1;Journal of Workplace Studies;journal;"12345679";0,612;Q2;Emerald;Economics (Q2)\n')
    j = Journal(title="Journal of Workplace Studies", issn_l="1234-5679")
    ScimagoTable(p).enrich(j)
    assert j.sjr_quartile == "Q2" and abs(j.sjr - 0.612) < 1e-9 and "scopus" in j.indexed_in


def _dummy_lm():
    profile = {"plan": "labour paper", "discipline": "Economics > Labour", "contribution": "model",
               "methods": json.dumps(["simulation"]), "article_type": "empirical",
               "search_queries": json.dumps(["remote work productivity", "hybrid work firm performance"])}
    judge = {"plan": "compare", "assessments": json.dumps([
        {"index": 1, "fit": 6, "desk_reject_risk": "medium", "reason": "general labour"},
        {"index": 2, "fit": 9, "desk_reject_risk": "low", "reason": "remote work is core"},
        {"index": 3, "fit": 3, "desk_reject_risk": "high", "reason": "macro"}])}
    return DummyLM([profile, judge] * 10)


def test_program_end_to_end_and_metric(http):
    dspy.configure(lm=_dummy_lm())
    prog = JournalRecommender([OpenAlexFinder(http)], shortlist=3)
    ex = dspy.Example(title="Remote work and productivity in mid-sized firms", abstract="We model ...",
                      before_date="2025-01-01", exclude_work_ids=("https://openalex.org/W0",), exclude_dois=(),
                      journal="Journal of Workplace Studies", openalex_source_id="https://openalex.org/S2",
                      issns=["1234-5679"]).with_inputs("title", "abstract", "before_date", "exclude_work_ids", "exclude_dois")
    pred = prog(**ex.inputs())
    assert pred.queries == ["remote work productivity", "hybrid work firm performance"]
    assert pred.ranked[0].title == "Journal of Workplace Studies"
    assert mrr_at_10(ex, pred) == 1.0
    fb = gepa_metric(ex, pred)
    assert fb.score == 1.0 and "ranked 1" in fb.feedback


def test_full_search_with_enrichment(http, tmp_path):
    from journal_scout.pipeline import SearchConfig, search
    dspy.configure(lm=_dummy_lm())
    cfg = SearchConfig(crossref_publishers=[], use_springer_api=False, use_scopus_api=False, scimago_csv=None,
                       imports=[("Labour Economics\t0927-5371\t14 days", "elsevier-jf")], shortlist=3)
    keep, drop, pred = search(Manuscript("Remote work and productivity", "abstract"), cfg,
                              Filters(access={"oa"}), http=http, log=lambda m: None)
    assert list(keep.title) == ["Economies"]
    row = keep.iloc[0]
    assert row["APC (USD)"] == 1800 and row["Submission to publication, DOAJ (days)"] == 35 and "doaj" in row.indexed_in
    assert row["Submission to publication, DOAJ as published"] == "5 weeks (submission to publication)"
    assert set(drop.title) >= {"Labour Economics", "Journal of Workplace Studies"}


def test_evaluate_and_save_load(http, tmp_path):
    from journal_scout.optimize import evaluate
    dspy.configure(lm=_dummy_lm())
    prog = JournalRecommender([OpenAlexFinder(http)], shortlist=3)
    ex = dspy.Example(title="t", abstract="a", before_date=None, exclude_work_ids=(), exclude_dois=(),
                      journal="Labour Economics", openalex_source_id="https://openalex.org/S1",
                      issns=["0927-5371"]).with_inputs("title", "abstract", "before_date", "exclude_work_ids", "exclude_dois")
    score = evaluate(prog, [ex], threads=1)
    assert score == 100.0  # judge rates candidate 2 (Labour Economics) highest -> rank 1
    prog.profile.predict.signature = prog.profile.predict.signature.with_instructions("NEW INSTRUCTIONS")
    p = tmp_path / "prog.json"
    prog.save(str(p))
    fresh = JournalRecommender([OpenAlexFinder(http)], shortlist=3)
    fresh.load(str(p))
    assert fresh.profile.predict.signature.instructions == "NEW INSTRUCTIONS"


def test_browser_parsers_json_html_text():
    from journal_scout.browser_finders import CHALLENGE_PAT, journals_from_html, journals_from_json, journals_from_text
    payloads = [{"config": [{"name": "a", "value": 1}, {"name": "b", "value": 2}]},  # noise
                {"results": {"items": [
                    {"journal": {"title": "Labour Economics", "issn": "0927-5371"}, "metrics": {"submissionToFirstDecision": "21 days", "acceptanceRate": 0.12}},
                    {"journal": {"title": "Economic Modelling", "issn": "0264-9993"}, "metrics": {"submissionToFirstDecision": "4 weeks", "acceptanceRate": 0.2}}]}}]
    js = journals_from_json(payloads, "x-jf")
    assert [j.title for j in js] == ["Labour Economics", "Economic Modelling"]
    assert js[1].days_to_first_decision == 28 and js[0].issn_l == "0927-5371"
    html = "<table><tr><th>Journal</th><th>Acceptance rate</th></tr><tr><td>A J</td><td>10%</td></tr><tr><td>B J</td><td>30%</td></tr></table>"
    assert [j.acceptance_rate for j in journals_from_html(html, "x")] == [0.1, 0.3]
    lm = DummyLM([{"journals": json.dumps([{"journal": "Labour Economics", "issn": "0927-5371",
                                            "time_to_first_decision": "3 weeks", "acceptance_rate": "12%"}])}])
    t = journals_from_text("1. Labour Economics ISSN 0927-5371 3 weeks 12%", "x", lm=lm)
    assert t[0].days_to_first_decision == 21 and t[0].acceptance_rate == 0.12
    assert CHALLENGE_PAT.search("Just a moment...") and not CHALLENGE_PAT.search("Find the right journal")


def test_simple_quartile_table_and_filter_reasons(tmp_path):
    p = tmp_path / "q.csv"
    p.write_text("\ufeffname,sjr_quartile,open_access,open_access_diamond,areas,categories\n"
                 "Journal of Labor Research,Q3,No,No,Economics,Economics and Econometrics\n"
                 "Economies,Q2,Yes,Yes,Economics,Economics\n", encoding="utf-8")
    t = ScimagoTable(p)
    a, b, c = Journal(title="Journal of Labor Research"), Journal(title="Economies"), Journal(title="Labour Economics")
    for j in (a, b, c):
        t.enrich(j)
    assert (a.sjr_quartile, b.sjr_quartile, c.sjr_quartile) == ("Q3", "Q2", None)
    assert b.access == "oa" and b.apc_usd == 0.0 and t.stats["unmatched"] == ["Labour Economics"]
    f = Filters(quartiles={"Q1", "Q2"})
    assert f.passes(b)[0] and f.passes(c)[0]           # unknown kept by default
    assert f.passes(a) == (False, "quartile Q3 not selected")
    assert Filters(quartiles={"Q1"}, keep_unknown=False).passes(c) == (False, "quartile unknown (missing data not kept)")


def test_publisher_list_with_banner_row_and_jif_quartile(tmp_path):
    import pandas as pd
    from journal_scout.enrich import MetricsTable
    p = tmp_path / "ieee.xlsx"
    rows = [["IEEE Title List", None, None, None, None, None, None],
            ["Publication Title", "Open Access Type", "ISSN", "Index", "Journal Impact Factor (JIF)*", "Quartile (JIF)", "Article Influence Score (AIS)"],
            ["IEEE Transactions on Learning Technologies", "Hybrid Open Access", "1939-1382", "SCIE", 4.9, "Q2", 0.9]]
    pd.DataFrame(rows).to_excel(p, header=False, index=False)
    j = Journal(title="IEEE Transactions on Learning Technologies")
    MetricsTable(p).enrich(j)
    assert (j.impact_factor, j.jif_quartile, j.access, j.wos_index) == (4.9, "Q2", "hybrid", "SCIE")
    assert "wos" in j.indexed_in and j.sjr_quartile is None
    assert Filters(quartiles={"Q2"}, quartile_basis="jif").passes(j)[0]
    assert not Filters(quartiles={"Q1"}, quartile_basis="jif").passes(j)[0]


def test_llm_config_from_env(tmp_path, monkeypatch):
    from journal_scout import llm
    for k in ("JSCOUT_LM", "JSCOUT_LLM_PROVIDER", "JSCOUT_LLM_MODEL", "GEMINI_API_KEY", "OLLAMA_API_BASE"):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / ".env"
    env.write_text("JSCOUT_LLM_PROVIDER=gemini\nJSCOUT_LLM_MODEL=gemini-x\nGEMINI_API_KEY=abc\n")
    assert llm.load_env(str(env)) == str(env)
    assert llm.lm_id() == "gemini/gemini-x" and llm.has_credentials("gemini")
    lm = llm.build_lm()
    assert lm.model == "gemini/gemini-x" and lm.kwargs.get("api_key") == "abc" and lm.kwargs["temperature"] == 0.0
    o = llm.build_lm(llm.lm_id("ollama", "llama3.1:8b"))
    assert o.model == "ollama_chat/llama3.1:8b" and o.kwargs["api_base"] in ("http://localhost:11434/v1", "http://localhost:11434")
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:1234/v1")
    c = llm.build_lm(llm.lm_id("openai_compatible", "qwen"), provider="openai_compatible")
    assert c.model == "openai/qwen" and c.kwargs["api_base"] == "http://localhost:1234/v1"
    monkeypatch.setenv("JSCOUT_LM", "anthropic/claude-x")
    assert llm.lm_id() == "anthropic/claude-x"


def test_ollama_base_normalised(monkeypatch):
    from journal_scout import llm
    for base in ["http://localhost:11434", "http://localhost:11434/", "http://localhost:11434/v1", "http://localhost:11434/api/"]:
        monkeypatch.setenv("OLLAMA_API_BASE", base)
        assert llm.ollama_root() == "http://localhost:11434"
        assert llm.build_lm("ollama_chat/m").kwargs["api_base"] == "http://localhost:11434" + ("/v1" if llm._dspy_native_engine() else "")


def test_lm_output_shapes():
    from journal_scout.llm import output_text
    from journal_scout.program import _as_text
    assert output_text(["ok"]) == "ok"
    assert output_text([{"text": "ok", "reasoning_content": "hmm"}]) == "ok"
    assert output_text([None]) == "" and output_text([]) == ""
    assert _as_text({"query": "labour demand"}) == "labour demand" and _as_text(" x ") == "x"


def test_server_address_forms(monkeypatch):
    from journal_scout import llm
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    assert llm.ollama_root("192.168.1.20") == "http://192.168.1.20:11434"
    assert llm.ollama_root("myserver.local:11434/") == "http://myserver.local:11434"
    assert llm.ollama_root("https://gpu.lab.edu/ollama/v1") == "https://gpu.lab.edu/ollama"
    assert llm.ollama_root() == "http://localhost:11434"
    lm = llm.build_lm("ollama_chat/llama3.1:8b", api_base="10.0.0.9")
    assert lm.kwargs["api_base"].startswith("http://10.0.0.9:11434")
    c = llm.build_lm("openai/qwen", provider="openai_compatible", api_base="10.0.0.7:1234/v1")
    assert c.kwargs["api_base"] == "http://10.0.0.7:1234/v1"


def test_find_scimago_in_folder(tmp_path, monkeypatch):
    from journal_scout.enrich import find_scimago, scimago_country
    monkeypatch.delenv("JSCOUT_SCIMAGO", raising=False)
    head = "Rank;Sourceid;Title;Type;Issn;SJR;SJR Best Quartile;Country\n"
    (tmp_path / "scimagojr 2023.csv").write_text(head + '1;1;A;journal;"1";1;Q1;Netherlands\n2;2;B;journal;"2";1;Q2;Germany\n')
    (tmp_path / "scimagojr 2024.csv").write_text(head + '1;1;A;journal;"1";1;Q1;Netherlands\n2;2;B;journal;"2";1;Q2;Germany\n')
    (tmp_path / "scimagojr_2024_US.csv").write_text(head + '1;1;C;journal;"3";1;Q1;United States\n')
    (tmp_path / "notes.csv").write_text("x\n")
    assert find_scimago([tmp_path]).name == "scimagojr 2024.csv"  # latest year, worldwide preferred
    (tmp_path / "scimagojr 2024.csv").unlink()
    (tmp_path / "scimagojr 2023.csv").unlink()
    only = find_scimago([tmp_path])
    assert only.name == "scimagojr_2024_US.csv" and scimago_country(only) == "US"
    (tmp_path / "SCImagoJR 2025 - Economics.csv").write_text(head + '1;1;D;journal;"4";1;Q1;Japan\n2;2;E;journal;"5";1;Q2;Malaysia\n')
    assert find_scimago([tmp_path]).name == "SCImagoJR 2025 - Economics.csv"
    monkeypatch.setenv("JSCOUT_SCIMAGO", str(only))
    assert find_scimago([tmp_path]) == only  # .env setting wins


def test_pasted_results_of_any_length():
    from journal_scout.finders import read_finder_export
    rows = "\n".join(f"Journal number {i} of economics and finance\t0000-00{i:02d}\t{i} weeks\t{10 + i}%" for i in range(12))
    js = read_finder_export("Journal\tISSN\tTime to first decision\tAcceptance rate\n" + rows, "elsevier-jf")
    assert len(js) == 12 and js[3].days_to_first_decision == 21
    one_line = "Labour Economics" + " x" * 200  # long single line, no tabs
    assert read_finder_export(one_line, "wiley-jf")[0].title.startswith("Labour Economics")
