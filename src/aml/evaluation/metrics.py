"""Evaluation metrics over a list of records {alert, truth: {y, typology}, run, citations, structured_issues}.

Ground truth: y = the account sent or received a laundering transaction in the scored day; typology = the patterns-file
typology of those transactions (false positives count as 'none_identified'; true positives with no typology label are left
out of typology metrics and counted separately). Failed investigations count as wrong everywhere they could be right.
"""
from __future__ import annotations

import math
import os
from statistics import mean, median

from aml.evaluation.sample import KNOWN

CLASSES = KNOWN + ["none_identified"]
RECS = ["escalate", "close", "needs_more_information"]


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 4), round((c + h) / d, 4)]


def rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": (k / n) if n else None, "ci95": wilson(k, n)}


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    i = (len(s) - 1) * q
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def _pred_typology(r: dict) -> str:
    rep = r["run"].get("report")
    return rep["suspected_typology"]["typology"] if rep else "failed"


def _pred_rec(r: dict) -> str:
    rep = r["run"].get("report")
    return rep["recommendation"]["action"] if rep else "failed"


def citation_metrics(records: list[dict]) -> dict:
    ms = [r["citations"]["metrics"] for r in records if r.get("citations")]
    uniq = sum(m["n_unique_txn_ids"] for m in ms)
    valid = sum(m["n_txn_ids_visible_at_alert"] for m in ms)
    claims = sum(m["n_attribute_claims"] for m in ms)
    ok = sum(m["n_attribute_claims_ok"] for m in ms)
    fact = sum(m["n_factual_sentences"] for m in ms)
    ver = sum(m["n_verified"] for m in ms)
    clean = sum(1 for m in ms if m["n_contradicted"] == 0 and m["n_unsupported"] == 0)
    by_kind: dict[str, list[int]] = {}
    for m in ms:
        for k, (a, b) in m["claims_by_kind"].items():
            cur = by_kind.setdefault(k, [0, 0])
            cur[0] += a
            cur[1] += b
    return {
        "reports_checked": len(ms),
        "txn_ids_exist_and_visible": rate(valid, uniq),
        "claims_match_database": rate(ok, claims),
        "factual_sentences_verified": rate(ver, fact),
        "reports_with_no_contradicted_or_unsupported_sentence": rate(clean, len(ms)),
        "unverified_semantic_sentences": sum(m["n_unverified_semantic"] for m in ms),
        "claims_by_kind": {k: rate(a, b) for k, (a, b) in sorted(by_kind.items())},
        "structured_field_issues": sum(len(r.get("structured_issues") or []) for r in records),
    }


def typology_metrics(records: list[dict]) -> dict:
    rows, excluded = [], 0
    for r in records:
        t = r["truth"]["typology"]
        if t == "none (false positive)":
            t = "none_identified"
        if t not in CLASSES:
            excluded += 1                                      # a true positive whose typology the patterns file does not label
            continue
        rows.append((t, _pred_typology(r)))
    cols = CLASSES + ["failed"]
    conf = {t: {p: 0 for p in cols} for t in CLASSES}
    for t, p in rows:
        conf[t][p] += 1
    correct = sum(t == p for t, p in rows)
    tp_rows = [(t, p) for t, p in rows if t != "none_identified"]
    per_class = {}
    for c in CLASSES:
        tp = conf[c][c]
        n_true, n_pred = sum(conf[c].values()), sum(conf[t][c] for t in CLASSES)
        per_class[c] = {"support": n_true, "recall": (tp / n_true) if n_true else None, "precision": (tp / n_pred) if n_pred else None}
    return {
        "n": len(rows), "excluded_true_positives_without_typology_label": excluded,
        "accuracy_all": rate(correct, len(rows)),
        "accuracy_true_positives_only": rate(sum(t == p for t, p in tp_rows), len(tp_rows)),
        "false_positives_correctly_called_none": rate(sum(p == "none_identified" for t, p in rows if t == "none_identified"),
                                                      sum(t == "none_identified" for t, _ in rows)),
        "majority_class_baseline_accuracy": (max(sum(t == c for t, _ in rows) for c in CLASSES) / len(rows)) if rows else None,
        "classes": cols, "confusion_true_by_predicted": conf, "per_class": per_class,
    }


def recommendation_metrics(records: list[dict]) -> dict:
    table = {lab: {r: 0 for r in RECS + ["failed"]} for lab in ("true_positive", "false_positive")}
    for r in records:
        table["true_positive" if r["truth"]["y"] == 1 else "false_positive"][_pred_rec(r)] += 1
    n = len(records)
    tp_n, fp_n = sum(table["true_positive"].values()), sum(table["false_positive"].values())
    correct = table["true_positive"]["escalate"] + table["false_positive"]["close"]
    decisive = sum(table[l][x] for l in table for x in ("escalate", "close"))
    return {
        "n": n, "table_label_by_recommendation": table,
        "accuracy_strict": rate(correct, n),                          # needs_more_information is never counted as right
        "accuracy_when_decisive": rate(correct, decisive),
        "share_decisive": rate(decisive, n),
        "escalate_precision": rate(table["true_positive"]["escalate"], table["true_positive"]["escalate"] + table["false_positive"]["escalate"]),
        "escalate_recall": rate(table["true_positive"]["escalate"], tp_n),
        "close_rate_on_false_positives": rate(table["false_positive"]["close"], fp_n),
        "true_positives_wrongly_closed": rate(table["true_positive"]["close"], tp_n),
        "baseline_escalate_everything_accuracy": rate(tp_n, n),
    }


def cost_metrics(records: list[dict]) -> dict:
    runs = [r["run"] for r in records]
    secs = [x["seconds"] for x in runs]
    tin, tout = [x["input_tokens"] for x in runs], [x["output_tokens"] for x in runs]
    out = {"tool_calls_mean": mean(x["tool_calls"] for x in runs) if runs else None,
           "tool_calls_median": median(x["tool_calls"] for x in runs) if runs else None,
           "tool_calls_max": max((x["tool_calls"] for x in runs), default=None),
           "seconds_p50": pct(secs, 0.5), "seconds_p95": pct(secs, 0.95),
           "input_tokens_mean": mean(tin) if tin else None, "output_tokens_mean": mean(tout) if tout else None,
           "input_tokens_total": sum(tin), "output_tokens_total": sum(tout), "cost_usd_total": None, "cost_usd_per_alert": None}
    pin, pout = os.environ.get("AML_PRICE_IN_PER_MTOK"), os.environ.get("AML_PRICE_OUT_PER_MTOK")
    if pin and pout and runs:
        total = sum(tin) / 1e6 * float(pin) + sum(tout) / 1e6 * float(pout)
        out.update(cost_usd_total=round(total, 4), cost_usd_per_alert=round(total / len(runs), 5), price_per_mtok={"input": float(pin), "output": float(pout)})
    return out


def run_status(records: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for r in records:
        counts[r["run"]["status"]] = counts.get(r["run"]["status"], 0) + 1
    return {"n": len(records), "counts": counts, "completed": rate(counts.get("completed", 0), len(records))}


def summarise(records: list[dict]) -> dict:
    return {"runs": run_status(records), "citations": citation_metrics(records), "typology": typology_metrics(records),
            "recommendation": recommendation_metrics(records), "cost_latency": cost_metrics(records)}
