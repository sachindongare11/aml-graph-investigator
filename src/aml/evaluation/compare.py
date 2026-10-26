"""Paired comparison of two investigators run on the same alerts."""
from __future__ import annotations

import numpy as np

from aml.evaluation.metrics import _pred_rec, _pred_typology


def rec_correct(r: dict) -> int:
    return int((r["truth"]["y"] == 1 and _pred_rec(r) == "escalate") or (r["truth"]["y"] == 0 and _pred_rec(r) == "close"))


def typology_correct(r: dict) -> int | None:
    t = "none_identified" if r["truth"]["typology"] == "none (false positive)" else r["truth"]["typology"]
    return None if t == "unlabelled" else int(_pred_typology(r) == t)


def paired_difference(a: list[dict], b: list[dict], fn, n_boot: int = 2000, seed: int = 0) -> dict:
    """mean(fn(a)) - mean(fn(b)) over the alerts both have, with a paired bootstrap 95% interval."""
    bi = {r["alert"]["account_id"] + r["alert"]["alert_time"]: r for r in b}
    pairs = [(fn(r), fn(bi[k])) for r in a if (k := r["alert"]["account_id"] + r["alert"]["alert_time"]) in bi]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    if not pairs:
        return {"n": 0, "difference": None, "ci95": None}
    d = np.array([x - y for x, y in pairs], float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"n": len(d), "a": float(np.mean([x for x, _ in pairs])), "b": float(np.mean([y for _, y in pairs])),
            "difference": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def compare(a_name: str, a: list[dict], b_name: str, b: list[dict]) -> dict:
    """a minus b. Cost is reported next to quality so the 'is it worth it' question can be answered from one place."""
    ca = sum(r["run"]["input_tokens"] + r["run"]["output_tokens"] for r in a) / max(len(a), 1)
    cb = sum(r["run"]["input_tokens"] + r["run"]["output_tokens"] for r in b) / max(len(b), 1)
    return {"a": a_name, "b": b_name,
            "recommendation_accuracy": paired_difference(a, b, rec_correct),
            "typology_accuracy": paired_difference(a, b, typology_correct),
            "tokens_per_alert": {a_name: ca, b_name: cb, "ratio_a_over_b": (ca / cb) if cb else None},
            "tool_calls_per_alert": {a_name: sum(r["run"]["tool_calls"] for r in a) / max(len(a), 1),
                                     b_name: sum(r["run"]["tool_calls"] for r in b) / max(len(b), 1)}}
