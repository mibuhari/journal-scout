"""Optimize the recommender with DSPy (MIPROv2 or GEPA) on papers with known venues."""
from __future__ import annotations

import json
import random
from pathlib import Path

import dspy

from .http import Http
from .pipeline import SearchConfig, build_program
from .program import gepa_metric, mrr_at_10


def evaluate(program, devset, threads: int = 8) -> float:
    ev = dspy.Evaluate(devset=devset, metric=mrr_at_10, num_threads=threads, display_progress=True,
                       provide_traceback=True)
    res = ev(program)
    return float(getattr(res, "score", res))


def optimize(examples: list[dspy.Example], cfg: SearchConfig, out_path: str, optimizer: str = "mipro",
             auto: str = "light", task_lm: str | None = None, prompt_lm: str | None = None,
             test_fraction: float = 0.25, threads: int = 8, seed: int = 0) -> dict:
    """Split into train / val / test. The optimizer sees train+val; before/after scores are
    reported on the untouched test split so the gain is not overstated."""
    from .llm import build_lm, lm_id, prompt_lm as env_prompt_lm
    task = build_lm(task_lm or cfg.lm or lm_id(), provider=cfg.provider, api_base=cfg.api_base)
    dspy.configure(lm=task)
    big = (build_lm(prompt_lm, temperature=1.0, max_tokens=8000) if prompt_lm else env_prompt_lm()) or task

    ex = examples[:]
    random.Random(seed).shuffle(ex)
    n_test = max(5, int(len(ex) * test_fraction))
    test, rest = ex[:n_test], ex[n_test:]
    n_val = max(5, len(rest) // 3)
    val, train = rest[:n_val], rest[n_val:]
    if len(train) < 5:
        raise ValueError(f"need more examples (got {len(examples)}; aim for 60+)")

    http = Http()  # cached: retrieval is paid for once, then free on every trial
    cfg = SearchConfig(**{**cfg.__dict__, "program_path": None})
    student = build_program(cfg, http)

    base = evaluate(student, test, threads)
    if optimizer == "gepa":
        opt = dspy.GEPA(metric=gepa_metric, auto=auto, reflection_lm=big, num_threads=threads, seed=seed)
        compiled = opt.compile(student, trainset=train, valset=val)
    else:
        opt = dspy.MIPROv2(metric=mrr_at_10, prompt_model=big, task_model=task, auto=auto,
                           num_threads=threads, seed=seed, max_bootstrapped_demos=2, max_labeled_demos=0)
        compiled = opt.compile(student, trainset=train, valset=val, requires_permission_to_run=False)
    after = evaluate(compiled, test, threads)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    compiled.save(out_path)
    report = {"optimizer": optimizer, "auto": auto, "n_train": len(train), "n_val": len(val),
              "n_test": len(test), "test_mrr@10_before": base, "test_mrr@10_after": after, "saved_to": out_path}
    Path(out_path).with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    return report
