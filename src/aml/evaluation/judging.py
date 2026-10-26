"""Judge-versus-human workflow: judge the human-labelled sample, check agreement, and only then judge the rest."""
from __future__ import annotations

from aml.evaluation.rubric import ITEMS, agreement


def pass_rates(labels: dict[str, dict[str, int]]) -> dict[str, float | None]:
    return {it: (sum(v[it] for v in labels.values()) / len(labels)) if labels else None for it in ITEMS}


def run_judging(sample: list[dict], remaining: list[dict], human: dict[str, dict[str, int]], judge) -> dict:
    """sample: the summaries humans labelled; remaining: all other completed summaries; human: {summary_id: {item: 0/1}};
    judge: object with .judge(item) -> {item: 0/1} or None. The remaining summaries are judged only if agreement is acceptable."""
    on_sample, failed = {}, 0
    for it in sample:
        if it["summary_id"] not in human:
            continue
        j = judge.judge(it)
        if j is None:
            failed += 1
        else:
            on_sample[it["summary_id"]] = j
    agr = agreement({k: v for k, v in human.items() if k in on_sample}, on_sample)
    out = {"agreement": agr, "judge_failures_on_sample": failed, "pass_rates": None, "n_judged_remaining": 0,
           "human_pass_rates": pass_rates({k: human[k] for k in on_sample})}
    if agr["judge_acceptable"]:
        rest = {}
        for it in remaining:
            j = judge.judge(it)
            if j is not None:
                rest[it["summary_id"]] = j
        out["pass_rates"], out["n_judged_remaining"] = pass_rates(rest), len(rest)
    return out
