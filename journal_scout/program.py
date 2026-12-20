"""The DSPy program.

    manuscript ──► Profile (LM) ──► search queries ──► finders (APIs, cached) ──► merged pool
                                                                         │
                         ranked journals ◄── combine ◄── JudgeShortlist (LM) ◄┘

Two LM calls per manuscript. Both predictors are optimizable:
  * `profile`  – learns to write queries that retrieve the right journals;
  * `judge`    – learns to score topical fit / desk-reject risk the way real
                 editors' decisions turned out (gold = where similar papers
                 were actually published).
Retrieval is ordinary Python, so the optimizer only spends LM calls on the
two parts that benefit from prompting.
"""
from __future__ import annotations

from typing import Literal

import dspy
from pydantic import BaseModel, Field

from .enrich import merge
from .finders import Finder, SearchContext
from .models import Journal, Manuscript, norm_doi


class ManuscriptProfile(dspy.Signature):
    """Read a research manuscript and describe it the way a journal editor would when
    deciding whether it is in scope. Then write search queries that would retrieve
    previously published papers on the same question, data and method; those papers'
    journals are the candidate venues. Queries are plain keyword phrases (3-8 words),
    no boolean operators; mix the specific topic, the method, and the setting/data."""

    title: str = dspy.InputField()
    abstract: str = dspy.InputField()
    text_excerpt: str = dspy.InputField(desc="optional extra text from the paper; may be empty")

    discipline: str = dspy.OutputField(desc="main discipline and sub-field, e.g. 'Economics > Labour economics'")
    contribution: str = dspy.OutputField(desc="one sentence: what is new, for whom")
    methods: list[str] = dspy.OutputField(desc="key methods / data types")
    article_type: Literal["empirical", "theoretical", "methodological", "review", "case study", "applied/policy", "other"] = dspy.OutputField()
    search_queries: list[str] = dspy.OutputField(desc="4-6 distinct keyword queries")


class FitAssessment(BaseModel):
    index: int = Field(description="candidate number as given in the list")
    fit: int = Field(ge=0, le=10, description="0 = out of scope, 10 = squarely in the core scope")
    desk_reject_risk: Literal["low", "medium", "high"]
    reason: str = Field(description="one short sentence")


class JudgeShortlist(dspy.Signature):
    """You are an experienced editor. For each candidate journal, judge how well the
    manuscript fits that journal's scope and readership, using the journal's topics and
    the titles of similar papers it has published. Penalise venues that are too general,
    in the wrong discipline, or that publish a different article type. Ignore prestige:
    judge fit only."""

    manuscript_profile: str = dspy.InputField()
    candidates: str = dspy.InputField(desc="numbered journal cards")
    assessments: list[FitAssessment] = dspy.OutputField(desc="one entry per candidate")


def _as_text(x) -> str:
    """Small models sometimes return {"query": "..."} instead of "..."; accept either."""
    if isinstance(x, dict):
        x = next((v for k, v in x.items() if k.lower() in ("query", "text", "value", "method", "name")),
                 next(iter(x.values()), ""))
    return str(x or "").strip()


def journal_card(i: int, j: Journal) -> str:
    sims = [t for e in j.evidence for t in e.similar_titles][:4]
    lines = [f"[{i}] {j.title}" + (f" — {j.publisher}" if j.publisher else "")]
    if j.topics:
        lines.append("  topics: " + "; ".join(j.topics[:6]))
    if j.scope:
        lines.append("  scope: " + j.scope[:400])
    if sims:
        lines.append("  similar papers it published: " + " | ".join(s[:140] for s in sims))
    return "\n".join(lines)


def retrieval_score(j: Journal) -> float:
    """Agreement across finders: best score per finder, summed, with diminishing returns."""
    best: dict[str, float] = {}
    for e in j.evidence:
        best[e.finder] = max(best.get(e.finder, 0.0), e.score or 0.0)
    vals = sorted(best.values(), reverse=True)
    return sum(v / (i + 1) for i, v in enumerate(vals))


class JournalRecommender(dspy.Module):
    def __init__(self, finders: list[Finder], shortlist: int = 15, per_finder: int = 25,
                 fit_weight: float = 0.7, from_year: int | None = 2018):
        super().__init__()
        self.profile = dspy.ChainOfThought(ManuscriptProfile)
        self.judge = dspy.ChainOfThought(JudgeShortlist)
        self.finders = finders
        self.shortlist = shortlist
        self.per_finder = per_finder
        self.fit_weight = fit_weight
        self.from_year = from_year

    def forward(self, title: str, abstract: str, text: str = "", before_date: str | None = None,
                exclude_work_ids: tuple = (), exclude_dois: tuple = (), extra_candidates: list[list[Journal]] = ()):
        prof = self.profile(title=title, abstract=abstract, text_excerpt=(text or "")[:4000])
        queries = [q for q in (_as_text(x) for x in (prof.search_queries or [])) if q][:6] or [title]
        ctx = SearchContext(queries=queries, manuscript=Manuscript(title, abstract, full_text=text),
                            from_year=self.from_year, before_date=before_date,
                            exclude_work_ids=frozenset(exclude_work_ids),
                            exclude_dois=frozenset(norm_doi(d) for d in exclude_dois if d))
        lists, errors = [], []
        for f in self.finders:
            try:
                lists.append(f.find(ctx, k=self.per_finder))
            except Exception as ex:  # one broken finder must not sink the run
                errors.append(f"{getattr(f, 'name', f)}: {ex}")
        pool = merge(lists + list(extra_candidates))
        pool.sort(key=retrieval_score, reverse=True)
        rmax = max((retrieval_score(j) for j in pool), default=1.0) or 1.0
        short = pool[: self.shortlist]

        profile_text = (f"Title: {title}\nDiscipline: {prof.discipline}\nContribution: {prof.contribution}\n"
                        f"Methods: {', '.join(_as_text(m) for m in (prof.methods or []))}\nArticle type: {prof.article_type}\n"
                        f"Abstract: {abstract[:1500]}")
        if short:
            cards = "\n".join(journal_card(i, j) for i, j in enumerate(short, 1))
            judged = self.judge(manuscript_profile=profile_text, candidates=cards)
            for a in judged.assessments or []:
                if 1 <= a.index <= len(short):
                    j = short[a.index - 1]
                    j.fit_score, j.desk_reject_risk, j.fit_rationale = a.fit / 10, a.desk_reject_risk, a.reason
        for j in pool:
            r = retrieval_score(j) / rmax
            fit = j.fit_score if j.fit_score is not None else 0.0
            j.final_score = self.fit_weight * fit + (1 - self.fit_weight) * r if j in short else 0.5 * (1 - self.fit_weight) * r
        ranked = sorted(pool, key=lambda j: j.final_score or 0, reverse=True)
        return dspy.Prediction(ranked=ranked, queries=queries, profile=prof, errors=errors)


# --------------------------------------------------------------------------- metric
def _gold_rank(example, pred) -> int | None:
    gold_ids = {x for x in [getattr(example, "openalex_source_id", None), *getattr(example, "issns", [])] if x}
    for r, j in enumerate(pred.ranked, 1):
        if {j.openalex_id, j.issn_l, *j.issns} & gold_ids:
            return r
    return None


def mrr_at_10(example, pred, trace=None) -> float:
    """Reciprocal rank of the journal the paper was actually published in (0 if not in top 10)."""
    r = _gold_rank(example, pred)
    return 1.0 / r if r and r <= 10 else 0.0


def gepa_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """Same score as mrr_at_10, plus text feedback that GEPA's reflection LM can act on."""
    score = mrr_at_10(gold, pred)
    r = _gold_rank(gold, pred)
    name = getattr(gold, "journal", "the gold journal")
    retrieved = any({j.openalex_id, j.issn_l, *j.issns} & {getattr(gold, "openalex_source_id", None), *gold.issns}
                    for j in pred.ranked)
    if r is None:
        fb = (f"The paper was published in '{name}', which was NOT retrieved by any query. "
              f"Queries were: {pred.queries}. Write queries closer to this journal's typical topics and methods.")
    elif r > 10:
        fb = f"'{name}' was retrieved but ranked {r}; the judge under-rated its fit."
    else:
        fb = f"'{name}' ranked {r}. " + ("Good." if r == 1 else "Push it higher: compare scope more carefully.")
    if pred_name and "profile" in pred_name and retrieved:
        fb = f"Retrieval succeeded for '{name}' (queries {pred.queries}); keep this style of query."
    top = [j.title for j in pred.ranked[:3]]
    fb += f" Top-3 predicted: {top}."
    return dspy.Prediction(score=score, feedback=fb)
