"""Streamlit front end: `streamlit run app.py`"""
import io
import os
import tempfile

import pandas as pd
import streamlit as st

import journal_scout  # loads .env before anything reads os.environ
from journal_scout.finders import CROSSREF_MEMBERS, FINDER_WEBSITES
from journal_scout.manuscript_io import split_manuscript, read_text
from journal_scout.models import Filters, Manuscript, concat_frames
from journal_scout.llm import PROVIDERS, build_lm, has_credentials, lm_id, ollama_models, ollama_root, test_lm
from journal_scout.pipeline import Preferences, SearchConfig, search

st.set_page_config(page_title="Journal Scout", layout="wide")
st.title("Journal Scout")
st.caption("Several journal finders in one place, filtered by access model, quartile, speed and acceptance rate, "
           "and ranked by a DSPy program you can optimize.")

LABELS = {  # on-screen headers only; downloads keep the stable column names
    "title": "Journal", "publisher": "Publisher", "preference_score": "Overall score",
    "final_score": "Fit + evidence", "fit_score": "Topical fit", "desk_reject_risk": "Desk-reject risk",
    "sjr_quartile": "Quartile (SCImago)", "jif_quartile": "Quartile (JCR)", "access": "Access",
    "citescore": "CiteScore", "impact_factor": "Impact factor", "wos_index": "Web of Science",
    "sjr": "SJR", "two_yr_mean_citedness": "2-yr mean citedness", "h_index": "h-index", "indexed_in": "Indexed in",
    "finders": "Suggested by", "n_finders": "No. of finders", "issn_l": "ISSN", "homepage": "Homepage",
    "fit_rationale": "Why it fits", "topics": "Topics", "filtered_because": "Filtered out because",
    "scirev_url": "SciRev page", "in_doaj": "In DOAJ",
    "sjr_quartile_source": "Quartile (SCImago) source", "jif_quartile_source": "Quartile (JCR) source",
    "access_source": "Access source", "impact_factor_source": "Impact factor source",
    "citescore_source": "CiteScore source",
}
HIDDEN = {"openalex_id", "issns", "sources_of_values", "scope", "scirev_total_days", "scirev_immediate_reject_days"}


def show_table(df):
    cfg = {c: st.column_config.Column(LABELS[c]) for c in df.columns if c in LABELS}
    cfg.update({"homepage": st.column_config.LinkColumn("Homepage"),
                "scirev_url": st.column_config.LinkColumn("SciRev page"),
                "preference_score": st.column_config.ProgressColumn("Overall score", min_value=0, max_value=1),
                "fit_score": st.column_config.NumberColumn("Topical fit", format="%.1f"),
                "final_score": st.column_config.NumberColumn("Fit + evidence", format="%.2f"),
                "Acceptance rate (%)": st.column_config.NumberColumn(format="%.1f%%")})
    order = [c for c in df.columns if c not in HIDDEN]
    st.dataframe(df, width="stretch", hide_index=True, column_config={k: v for k, v in cfg.items() if k in df.columns},
                 column_order=order)


def results_metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    """Just the journal identity + every metric column with its 'as published' and source columns."""
    if df.empty:
        return df
    keep_cols = ["title", "issn_l", "publisher", "homepage", "sjr_quartile", "jif_quartile", "access"]
    metric_like = [c for c in df.columns if ("(days)" in c or "(%)" in c or "(USD)" in c or "(n)" in c
                                             or c.endswith(" as published") or c.endswith(" source")
                                             or c.endswith("_source") or c in ("impact_factor", "citescore", "sjr",
                                                                              "scirev_url"))]
    out = df[[c for c in keep_cols + metric_like if c in df.columns]].drop_duplicates("title")
    return out.rename(columns={"title": "Journal", "issn_l": "ISSN", "publisher": "Publisher"})


def refs_from_results(df: pd.DataFrame):
    from journal_scout.harvest import JournalRef
    from journal_scout.models import norm_issn
    out = []
    for r in df.drop_duplicates("title").to_dict("records"):
        issns = [x for x in dict.fromkeys(norm_issn(i) for i in str(r.get("issns") or r.get("issn_l") or "").split(","))
                 if x]
        hp = r.get("homepage")
        out.append(JournalRef(title=r["title"], issn=issns[0] if issns else None, issns=issns,
                              publisher=r.get("publisher") if isinstance(r.get("publisher"), str) else None,
                              homepage=hp if isinstance(hp, str) and hp.startswith("http") else None))
    return out


with st.sidebar:
    st.header("Model")
    st.caption(f".env: `{journal_scout.ENV_FILE or 'not found'}`")
    env_full = os.environ.get("JSCOUT_LM")
    env_prov = os.environ.get("JSCOUT_LLM_PROVIDER") or (env_full.split("/", 1)[0].replace("ollama_chat", "ollama")
                                                         if env_full else "openai")
    keys = list(PROVIDERS)
    provider = st.selectbox(
        "Provider", keys, index=keys.index(env_prov) if env_prov in keys else 0,
        format_func=lambda k: PROVIDERS[k].label + ("" if has_credentials(k) else "  (no key in .env)"))
    env_model = os.environ.get("JSCOUT_LLM_MODEL") or (env_full.split("/", 1)[1] if env_full and "/" in env_full else "")
    server = None
    if provider == "ollama":
        server = st.text_input(
            "Ollama server", ollama_root(),
            help="This computer: localhost. Another computer: its IP address or name, e.g. 192.168.1.20 "
                 "(port 11434 is added). That machine must run Ollama with OLLAMA_HOST=0.0.0.0 and allow port 11434.")
        local = ollama_models(base=server)
        if local:
            st.caption(f"Connected to {ollama_root(server)}")
            model = st.selectbox("Model (installed on that server)", local,
                                 index=local.index(env_model) if env_model in local else 0)
        else:
            st.warning(f"Ollama isn't reachable at {ollama_root(server)}. Check the address, that Ollama is running, "
                       "and (for another computer) that it listens on the network.")
            model = st.text_input("Model", env_model or "llama3.1:8b")
    elif provider == "openai_compatible":
        server = st.text_input("Server URL", os.environ.get("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:1234/v1"),
                               help="LM Studio, vLLM, llama.cpp server... e.g. http://192.168.1.20:1234/v1")
        model = st.text_input("Model", env_model if provider == env_prov else "")
    else:
        model = st.text_input("Model", env_model if provider == env_prov else "",
                              help="As the provider names it. Default comes from JSCOUT_LLM_MODEL in .env.")
    if not has_credentials(provider) and not (provider == "openai_compatible" and server):
        need = PROVIDERS[provider].key_env or PROVIDERS[provider].base_env
        st.error(f"Add {need} to your .env file, then restart the app.")
    lm = lm_id(provider, model) if model else None
    if lm:
        st.caption(f"LiteLLM id: `{lm}`")
    if st.button("Test model", disabled=not lm):
        try:
            st.success("Reply: " + test_lm(build_lm(lm, provider=provider, api_base=server)))
        except Exception as ex:
            st.error(f"{type(ex).__name__}: {str(ex)[:400]}")
    program_path = st.text_input("Optimized program (optional)", os.environ.get("JSCOUT_PROGRAM", ""))
    st.header("Finders")
    use_openalex = st.checkbox("OpenAlex (all publishers)", True)
    pubs = st.multiselect("Publisher-scoped finders (Crossref)", sorted(CROSSREF_MEMBERS),
                          ["elsevier", "springer-nature", "wiley", "taylor-francis", "sage", "emerald"])
    use_springer = st.checkbox("Springer Nature Meta API", bool(os.environ.get("SPRINGER_API_KEY")),
                               disabled=not os.environ.get("SPRINGER_API_KEY"))
    use_scopus = st.checkbox("Scopus Search API", bool(os.environ.get("ELSEVIER_API_KEY")),
                             disabled=not os.environ.get("ELSEVIER_API_KEY"))
    st.header("Publisher finder websites")
    from journal_scout.browser_finders import SITES
    browser_sites = st.multiselect(
        "Open in a browser window (you complete any 'verify you are human' check; the app fills the form "
        "and reads the results)", list(SITES), [], format_func=lambda k: SITES[k].label)
    st.header("Metrics")
    scimago = st.file_uploader("SCImago CSV (for quartiles)", type=["csv"])
    from journal_scout.enrich import find_scimago, scimago_country
    auto_sc = find_scimago()
    if not scimago:
        if auto_sc:
            cty = scimago_country(auto_sc)
            st.caption(f"Using **{auto_sc.name}** from {auto_sc.parent}" + (f" (only {cty} journals)" if cty else ""))
        else:
            st.caption("No scimagojr*.csv found in this folder: quartiles will be unknown unless you upload one.")
    metric_files = st.file_uploader("Your metrics tables (IF, speed, acceptance)", type=["csv", "xlsx"],
                                    accept_multiple_files=True)
    use_scirev = st.checkbox("SciRev review times (author-reported)", False,
                             help="Medians of authors' own reports on scirev.org, shown with the number of reports (n). "
                                  "Small samples: kept in separate columns from publisher figures.")
    use_store = st.checkbox("Reuse figures saved from earlier finder runs", True)

page_find, page_metrics = st.tabs(["Find journals", "Collect metrics"])
with page_find:
  tab_in, tab_imp = st.tabs(["Manuscript", "Results from publisher finder websites"])
  with tab_in:
      up = st.file_uploader("Upload manuscript (.pdf/.docx/.txt) or type below", type=["pdf", "docx", "txt", "md"])
      pre = Manuscript(title="")
      if up:
          with tempfile.NamedTemporaryFile(suffix="." + up.name.rsplit(".", 1)[-1], delete=False) as fh:
              fh.write(up.getvalue())
          pre = split_manuscript(read_text(fh.name))
      title = st.text_input("Title", pre.title)
      abstract = st.text_area("Abstract", pre.abstract, height=180)
      keywords = st.text_input("Keywords (comma separated)", ", ".join(pre.keywords))

  with tab_imp:
      st.write("These sites have no public API. Run your abstract there, then paste the results table "
               "(or upload Springer Nature's CSV). A plain list of journal names also works.")
      for k, v in FINDER_WEBSITES.items():
          st.markdown(f"- [{k}]({v})")
      imports = []
      for label in ["elsevier-jf", "springer-jf", "wiley-jf", "other-finder"]:
          c1, c2 = st.columns([2, 1])
          txt = c1.text_area(f"Paste results: {label}", key=f"t_{label}", height=90)
          f = c2.file_uploader(f"or file: {label}", type=["csv", "tsv", "xlsx", "html"], key=f"f_{label}")
          if f:
              p = os.path.join(tempfile.gettempdir(), f"{label}_{f.name}")
              open(p, "wb").write(f.getvalue())
              imports.append((p, label))
          elif txt.strip():
              imports.append((txt, label))

  st.subheader("Filters")
  c = st.columns(4)
  access = c[0].multiselect("Access model", ["oa", "hybrid", "subscription", "unknown"],
                            ["oa", "hybrid", "subscription", "unknown"])
  quart = c[1].multiselect("Quartile", ["Q1", "Q2", "Q3", "Q4"], ["Q1", "Q2", "Q3", "Q4"])
  q_basis = c[1].radio("Quartile from", ["sjr", "jif", "best"], horizontal=True,
                       format_func={"sjr": "SCImago", "jif": "JCR (JIF)", "best": "better of both"}.get,
                       help="JCR quartiles come only from tables you upload (e.g. the IEEE title list).")
  max_apc = c[2].number_input("Max APC (USD, OA only; 0 = no limit)", 0, 20000, 0, step=250)
  keep_unknown = c[3].checkbox("Keep journals with missing data", True,
      help="On: a journal whose quartile/speed/acceptance rate is unknown is kept and shown as 'unknown'. "
           "Off: it is moved to Filtered out.")
  c = st.columns(4)
  mfd = c[0].number_input("Max days to first decision (0 = any)", 0, 400, 0)
  mad = c[1].number_input("Max days to acceptance (0 = any)", 0, 800, 0)
  mar = c[2].slider("Min acceptance rate", 0.0, 1.0, 0.0, 0.05)
  req = c[3].multiselect("Must be indexed in", ["scopus", "wos", "doaj"])

  st.subheader("What matters to you (ranking weights)")
  c = st.columns(6)
  prefs = Preferences(fit=c[0].slider("Topical fit", 0.0, 1.0, 1.0), quartile=c[1].slider("Quartile", 0.0, 1.0, 0.3),
                      speed=c[2].slider("Speed", 0.0, 1.0, 0.2), acceptance=c[3].slider("Acceptance rate", 0.0, 1.0, 0.1),
                      low_apc=c[4].slider("Low APC", 0.0, 1.0, 0.0), consensus=c[5].slider("Finder agreement", 0.0, 1.0, 0.1))

  if st.button("Find journals", type="primary", disabled=not (title and lm)):
      sc_path = None
      if scimago:
          sc_path = os.path.join(tempfile.gettempdir(), "scimago.csv")
          open(sc_path, "wb").write(scimago.getvalue())
      mt = []
      for m in metric_files or []:
          p = os.path.join(tempfile.gettempdir(), m.name)
          open(p, "wb").write(m.getvalue())
          mt.append(p)
      cfg = SearchConfig(lm=lm, provider=provider, api_base=server, program_path=program_path or None,
                         crossref_publishers=pubs, use_openalex=use_openalex, use_springer_api=use_springer,
                         use_scopus_api=use_scopus, imports=imports, browser_sites=browser_sites,
                         use_scirev=use_scirev, use_store=use_store,
                         scimago_csv=sc_path or (str(auto_sc) if auto_sc else None), metric_tables=mt)
      filt = Filters(access=set(access), quartiles=set(quart), quartile_basis=q_basis, max_apc_usd=max_apc or None,
                     max_days_first_decision=mfd or None, max_days_acceptance=mad or None,
                     min_acceptance_rate=mar or None, require_indexing=set(req), keep_unknown=keep_unknown)
      logs = []
      ms = Manuscript(title=title, abstract=abstract, keywords=[k.strip() for k in keywords.split(",") if k.strip()],
                      full_text=pre.full_text)
      status = st.empty()

      def log(m):
          logs.append(m)
          status.info(m)
      with st.spinner(f"Profiling the manuscript with {lm}, querying finders, enriching metrics, judging fit..."):
          try:
              keep, drop, pred = search(ms, cfg, filt, prefs, log=log)
          except Exception as ex:
              st.error(f"Search failed: {type(ex).__name__}: {str(ex)[:600]}")
              st.stop()
      status.empty()
      # keep results across reruns (download buttons and the other tab rerun the script)
      st.session_state["results"] = {"keep": keep, "drop": drop, "queries": pred.queries,
                                     "discipline": pred.profile.discipline, "type": pred.profile.article_type,
                                     "logs": logs}

  res = st.session_state.get("results")
  if res:
      keep, drop = res["keep"], res["drop"]
      st.write("**Search queries the program wrote:** " + " · ".join(res["queries"]))
      st.write(f"**Discipline:** {res['discipline']} — **Type:** {res['type']}")
      show_table(keep)
      st.caption("All times are in DAYS (weeks × 7, months × 30.4), rounded. '… as published' shows the figure exactly "
                 "as the source wrote it. Each metric has a source column: [publisher-reported] = the publisher's own "
                 "figure; [computed] = calculated from Crossref article dates; [author-reported] = SciRev, small "
                 "samples; [your data] = your table; [heuristic] = inferred.")
      st.caption(f"{len(keep)} journals kept, {len(drop)} filtered out. "
                 + (f"{(keep.sjr_quartile == 'unknown').sum()} kept journals have no quartile in your table."
                    if not keep.empty else ""))
      with st.expander(f"Filtered out ({len(drop)}) — with the reason for each"):
          if not drop.empty:
              st.write(drop.filtered_because.str.replace(r" = .*| \$.*", "", regex=True).value_counts().rename("journals"))
              show_table(drop)
      if res["logs"]:
          with st.expander("Messages"):
              st.write("\n".join(res["logs"]))
      c1, c2, c3 = st.columns(3)
      buf = io.BytesIO()
      with pd.ExcelWriter(buf) as xw:
          keep.to_excel(xw, sheet_name="recommended", index=False)
          drop.to_excel(xw, sheet_name="filtered_out", index=False)
      c1.download_button("Download results (Excel)", buf.getvalue(), "journal_shortlist.xlsx")
      mtab = results_metrics_table(concat_frames([keep, drop]))
      c2.download_button(f"Download metrics of these {len(mtab)} journals (CSV)",
                         mtab.to_csv(index=False).encode("utf-8-sig"), "journal_metrics_from_search.csv", "text/csv")
      c3.caption("To fill gaps (homepages, Crossref, SciRev), use the **Collect metrics** tab with "
                 "'Journals from my last search'.")

with page_metrics:
    st.subheader("Collect acceptance rate, time to first decision, time to acceptance and time to publication")
    st.write("Sources: Crossref article dates (computed), each journal's homepage and metrics page read in a "
             "browser window you can see (publisher-reported), publisher catalogue pages, and SciRev "
             "(author-reported). Every value comes with its source, original wording and link.")
    choices = ["Journals from my last search", "Upload a list"] + ([f"{auto_sc.name} (in this folder)"] if auto_sc else [])
    src = st.radio("Journals", choices, horizontal=True)
    refs, list_note = [], ""
    if src == "Journals from my last search":
        res = st.session_state.get("results")
        if res:
            refs = refs_from_results(concat_frames([res["keep"], res["drop"]]))
            list_note = f"{len(refs)} journals from your last search."
        else:
            list_note = "Run a search on the 'Find journals' tab first, or upload a list."
    else:
        lf = st.file_uploader("SCImago CSV, Journal Scout results (.xlsx/.csv), or any table with journal titles "
                              "(and ISSNs)", type=["csv", "xlsx"], key="harvest_list") if src == "Upload a list" else None
        c = st.columns(4)
        area = c[0].text_input("SCImago area contains", "", placeholder="Economics, Econometrics and Finance")
        cat = c[1].text_input("Category contains", "", placeholder="Economics and Econometrics")
        hq = c[2].multiselect("Quartiles", ["Q1", "Q2", "Q3", "Q4"], [])
        lim = c[3].number_input("At most (0 = all)", 0, 50000, 0)
        lp = None
        if lf:
            lp = os.path.join(tempfile.gettempdir(), "harvest_" + lf.name)
            open(lp, "wb").write(lf.getvalue())
        elif auto_sc and src != "Upload a list":
            lp = str(auto_sc)
        if lp:
            from journal_scout.harvest import load_journal_list
            try:
                refs = load_journal_list(lp, area=area or None, category=cat or None,
                                         quartiles=set(hq) or None, limit=lim or None)
                list_note = f"{len(refs)} journals selected from {os.path.basename(lp).removeprefix('harvest_')}."
            except Exception as ex:
                st.error(str(ex))
    st.caption(list_note)

    c = st.columns(4)
    h_cross = c[0].checkbox("Crossref dates", True, help="Median received→accepted and accepted→published days.")
    h_home = c[1].checkbox("Journal homepages (browser)", True,
                           help="Opens each homepage in a visible Chrome window; you answer any human check.")
    h_scirev = c[2].checkbox("SciRev", True, help="Author-reported; kept in separate columns.")
    h_llm = c[3].checkbox("Use the model for unusual pages", False, disabled=not lm)
    catalog = st.text_area("Catalogue pages (optional, one URL per line; {1..40} for page ranges)", "",
                           placeholder="https://emeraldgrouppublishing.com/publish-with-us/publish-in-a-journal/"
                                       "find-a-journal?page={1..40}")
    c = st.columns(3)
    skip = c[0].text_input("Skip homepages on these sites", "academic.oup.com",
                           help="Sites whose bot check loops; Crossref and SciRev are still used for them.")
    name = c[1].text_input("Output name", "journal_metrics", help="Re-using a name resumes that collection.")
    delay = c[2].slider("Seconds between pages", 1, 20, (4, 9))
    outdir = os.path.join(os.path.expanduser("~"), ".journal_scout", "harvests")
    out_csv = os.path.join(outdir, f"{name}.csv")
    st.caption(f"Saved to {out_csv} (progress is kept; running again with the same name resumes).")

    import re as _re
    urls = []
    for line in catalog.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _re.search(r"\{(\d+)\.\.(\d+)\}", line)
        urls += [line[:m.start()] + str(k) + line[m.end():] for k in range(int(m.group(1)), int(m.group(2)) + 1)] \
            if m else [line]

    if st.button("Collect metrics", type="primary", disabled=not (refs or urls)):
        from journal_scout.harvest import harvest
        os.makedirs(outdir, exist_ok=True)
        hl = build_lm(lm, provider=provider, api_base=server) if (h_llm and lm) else None
        bar = st.progress(0.0, text=f"Starting: {len(refs)} journals…")
        now = st.empty()      # current journal and step
        tally = st.empty()    # running counts
        recent = st.empty()   # last messages only, so a long run doesn't slow the page
        lines = []

        def note(m):
            lines.append(m)
            recent.code("\n".join(lines[-12:]), language=None)

        def prog(ev):
            c, tot = ev.get("counts", {}), max(ev.get("total") or 1, 1)
            if ev["phase"] == "homepages":
                bar.progress(min(ev["i"] / tot, 1.0) * 0.1, text=f"Looking up homepages: {ev['i']}/{tot}")
                return
            if ev["phase"] == "done":
                bar.progress(1.0, text="Finished")
                now.empty()
            else:
                frac = (ev["i"] - (0 if ev["phase"] == "journal_done" else 1)) / tot
                bar.progress(0.1 + 0.9 * min(frac, 1.0), text=f"Journal {ev['i']} of {tot}")
                if ev["phase"] == "journals":
                    now.markdown(f"**{ev['title']}** · {ev['step']}")
                elif ev.get("found"):
                    note(f"[{ev['i']}/{tot}] {ev['title']}: {', '.join(ev['found'])}")
            tally.caption(f"Metrics found for **{c.get('with_metrics', 0)}** · nothing found {c.get('nothing_found', 0)} "
                          f"· skipped (bot check) {c.get('blocked', 0)} · processed {c.get('done', 0)} of {tot}")
        df = harvest(refs, out_csv, use_crossref=h_cross, use_homepages=h_home, use_scirev=h_scirev,
                     catalog_urls=urls, lm=hl, notify=note, progress=prog,
                     browser_kw={"delay": tuple(float(x) for x in delay)},
                     skip_domains={d.strip().lower().removeprefix("www.") for d in skip.split(",") if d.strip()})
        st.success(f"Done: {len(df)} journals with at least one metric.")
        st.session_state["harvest_log"] = "\n".join(lines)
        st.session_state["harvest_csv"] = out_csv

    hc = st.session_state.get("harvest_csv")
    if hc and os.path.exists(hc):
        df = pd.read_csv(hc, encoding="utf-8-sig")
        st.dataframe(df, width="stretch", hide_index=True,
                     column_config={c: st.column_config.LinkColumn() for c in df.columns if c.endswith("URL")})
        st.download_button(f"Download {os.path.basename(hc)}", open(hc, "rb").read(), os.path.basename(hc), "text/csv")
        bp = hc[:-4] + ".blocked.csv"
        if os.path.exists(bp):
            st.download_button("Download the list of pages that couldn't be read (bot checks)",
                               open(bp, "rb").read(), os.path.basename(bp), "text/csv")
        if st.session_state.get("harvest_log"):
            st.download_button("Download the full message log", st.session_state["harvest_log"].encode("utf-8"),
                               "collect_metrics_log.txt", "text/plain")
        st.caption("Load this CSV under 'Your metrics tables' in the sidebar to use it in searches.")

    st.divider()
    st.subheader("Figures saved from your finder runs")
    from journal_scout.enrich import MetricsStore
    store = MetricsStore()
    wide = store.wide()
    st.caption(f"{len(wide)} journals in {store.path}. Every publisher-reported figure the Elsevier, Wiley, Springer and "
               "IEEE finders (and homepages) showed you, with source and date.")
    if not wide.empty:
        st.download_button("Download saved finder metrics (CSV)", wide.to_csv(index=False).encode("utf-8-sig"),
                           "finder_metrics.csv", "text/csv")
