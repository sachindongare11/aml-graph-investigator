"""Evaluate the typology queries against the IBM patterns file.

  python -I scripts/eval_typologies.py run     # query Neo4j (as agent_reader), save matches + runtimes
  python -I scripts/eval_typologies.py report  # score saved matches, write docs/typology_eval.{json,md}

Definitions
  target txns      transactions in patterns-file attempts of the same typology as the query
  attempt detected >= 50% of the attempt's transactions appear in some match with score >= k
  match is correct >= 50% of the match's transactions are target txns ("typology") or laundering ("any laundering")
Periods follow the project split: train = Sep 1-6, validation = Sep 7-8, test = Sep 9-10. Matches are placed by
first transaction time, attempts by their first transaction. Matches starting after Sep 10 are "tail".

Default min_degree per typology is chosen on the TRAIN period only: the k that maximises F1 of
(match precision vs typology, attempt recall); ties go to the larger k. The rule was fixed before the
validation and test numbers were looked at.
"""
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from aml.graph.db import session_for
from aml.graph.typologies import CANDIDATES, QUERIES, TypologyParams, run_typology

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "typology_matches"
DOCS = ROOT / "docs"

START, END = datetime(2022, 9, 1), datetime(2022, 9, 19)
PERIODS = {"train": ("2022-09-01", "2022-09-07"), "val": ("2022-09-07", "2022-09-09"),
           "test": ("2022-09-09", "2022-09-11"), "tail": ("2022-09-11", "2022-09-20")}
PATTERN_NAME = {"fan_in": "fan-in", "fan_out": "fan-out", "cycle": "cycle",
                "scatter_gather": "scatter-gather", "gather_scatter": "gather-scatter"}
SWEEP_FLOOR = {"fan_in": 3, "fan_out": 3, "scatter_gather": 2, "gather_scatter": 2, "cycle": 2}
CYCLE_SAMPLE_RATE = 0.05
WORKERS = 4
SEED = 7


def epoch(s): return int(pd.Timestamp(s).timestamp())


def period_of(ts_epoch: int) -> str:
    for name, (a, b) in PERIODS.items():
        if epoch(a) <= ts_epoch < epoch(b):
            return name
    return "other"


# ------------------------------------------------------------------ run
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    tx = pd.read_parquet(PROC / "transactions.parquet", columns=["from_id", "to_id", "typology"])
    cyc = tx[tx.typology == "cycle"]
    forced = set(cyc.from_id) | set(cyc.to_id)
    factory = lambda: session_for("reader")
    runtimes = {}
    for name in QUERIES:
        k = SWEEP_FLOOR[name]
        params = TypologyParams(start=START, end=END, min_degree=k, limit=1_000_000, max_txns=500)
        scan_ids = None
        extra = {}
        if name == "cycle":
            rng = random.Random(SEED)
            with session_for("reader") as s:
                cands = s.run(CANDIDATES["cycle"], min_degree=2).data()
            eligible = [c["id"] for c in cands if c["d_out"] <= params.max_cycle_degree]
            rest = [i for i in eligible if i not in forced]
            sample = rng.sample(rest, int(len(rest) * CYCLE_SAMPLE_RATE))
            scan_ids = sorted((set(eligible) & forced) | set(sample))
            extra = {"cycle_forced_accounts": len(set(eligible) & forced), "cycle_sampled_accounts": len(sample),
                     "cycle_other_eligible_accounts": len(rest), "cycle_sample_rate": CYCLE_SAMPLE_RATE,
                     "cycle_forced_ids": sorted(set(eligible) & forced)}
        t0 = time.time()
        with session_for("reader") as s:
            res = run_typology(s, name, params, workers=WORKERS, session_factory=factory, scan_ids=scan_ids)
        rows = res["rows"]
        df = pd.DataFrame(rows)
        df.to_parquet(OUT / f"{name}.parquet", index=False)
        runtimes[name] = {"scan_seconds": round(res["runtime_s"], 1), "workers": WORKERS, "min_degree_floor": k,
                          "start_accounts": res["n_start_accounts"], "skipped_by_degree_cap": res["n_skipped"],
                          "rows": len(rows), "truncated_rows": int(sum(bool(r["truncated"]) for r in rows if r["truncated"] is not None)),
                          **extra}
        print(name, {k_: v for k_, v in runtimes[name].items() if k_ != "cycle_forced_ids"}, flush=True)

    # anchored latency: what the agent tool experiences
    rng = random.Random(SEED)
    with session_for("reader") as s:
        pool = [r["id"] for r in s.run(CANDIDATES["fan_in"], min_degree=3)]
    probe = rng.sample(pool, 100)
    lat = {}
    for name in QUERIES:
        ms = []
        with session_for("reader") as s:
            for a in probe:
                p = TypologyParams(anchors=[a], start=START, end=END, min_degree=SWEEP_FLOOR[name])
                ms.append(run_typology(s, name, p)["runtime_s"] * 1000)
        lat[name] = {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)), "max_ms": float(max(ms))}
        print("anchored", name, lat[name], flush=True)
    (OUT / "runtimes.json").write_text(json.dumps({"scan": runtimes, "anchored_latency": lat}, indent=1))


# ------------------------------------------------------------------ report
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def boot_ratio(num, den_w, w, n=1000, seed=0):
    """Weighted proportion with a percentile bootstrap over matches. num is 0/1, w the weights."""
    num, w = np.asarray(num, float), np.asarray(w, float)
    if len(num) == 0:
        return (float("nan"),) * 3
    est = (num * w).sum() / w.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n, len(num)))
    bs = (num[idx] * w[idx]).sum(1) / w[idx].sum(1)
    return est, *np.percentile(bs, [2.5, 97.5])


def prop_ci(flags, w):
    """Proportion with a 95% interval: Wilson when every match counts once, weighted bootstrap otherwise."""
    if len(flags) == 0:
        return (float("nan"),) * 3
    if np.all(np.asarray(w) == 1):
        lo, hi = wilson(int(np.sum(flags)), len(flags))
        return float(np.mean(flags)), lo, hi
    return boot_ratio(flags, None, w)


def load_labels():
    tx = pd.read_parquet(PROC / "transactions.parquet",
                         columns=["txn_id", "ts_epoch", "is_laundering", "attempt_id", "typology"])
    return tx


def evaluate(name, matches, tx, k, period, weights_fn=None):
    """Metrics for one typology at threshold k in one period."""
    target = PATTERN_NAME[name]
    t_ids = set(tx.loc[tx.typology == target, "txn_id"])
    l_ids = set(tx.loc[tx.is_laundering == 1, "txn_id"])
    att = tx[tx.typology == target].groupby("attempt_id").agg(start=("ts_epoch", "min"), ids=("txn_id", list))
    att["period"] = att["start"].map(period_of)
    m = matches[matches.score >= k].copy()
    m["period"] = m["first_ts"].map(period_of)
    flagged_all = set(t for ids in m.txn_ids for t in ids)
    a = att if period == "all" else att[att.period == period]
    detected = sum(len(flagged_all & set(ids)) / len(ids) >= 0.5 for ids in a.ids)
    txn_rec_hit = sum(len(flagged_all & set(ids)) for ids in a.ids)
    txn_rec_den = sum(len(ids) for ids in a.ids)
    mp = m if period == "all" else m[m.period == period]
    w = weights_fn(mp) if weights_fn else np.ones(len(mp))
    is_typ = np.array([np.mean([t in t_ids for t in ids]) >= 0.5 for ids in mp.txn_ids]) if len(mp) else np.array([])
    is_l = np.array([np.mean([t in l_ids for t in ids]) >= 0.5 for ids in mp.txn_ids]) if len(mp) else np.array([])
    fl = set(t for ids in mp.txn_ids for t in ids)
    rec_lo, rec_hi = wilson(detected, len(a))
    pt, pt_lo, pt_hi = prop_ci(is_typ, w)
    pl, pl_lo, pl_hi = prop_ci(is_l, w)
    days = {"train": 6, "val": 2, "test": 2, "tail": 8, "all": 18}.get(period, 1)
    return {
        "k": k, "period": period, "attempts": len(a), "attempts_detected": int(detected),
        "attempt_recall": detected / len(a) if len(a) else float("nan"), "attempt_recall_ci": [rec_lo, rec_hi],
        "txn_recall": txn_rec_hit / txn_rec_den if txn_rec_den else float("nan"),
        "matches": len(mp), "weighted_matches": float(w.sum()), "matches_per_day": float(w.sum()) / days,
        "match_precision_typology": pt, "match_precision_typology_ci": [pt_lo, pt_hi],
        "match_precision_laundering": pl, "match_precision_laundering_ci": [pl_lo, pl_hi],
        "txn_precision_typology": len(fl & t_ids) / len(fl) if fl else float("nan"),
        "txn_precision_laundering": len(fl & l_ids) / len(fl) if fl else float("nan"),
    }


def f1(p, r):
    return 0.0 if (p != p or r != r or p + r == 0) else 2 * p * r / (p + r)


def report():
    tx = load_labels()
    rt = json.loads((OUT / "runtimes.json").read_text())
    results, chosen = {}, {}
    for name in QUERIES:
        matches = pd.read_parquet(OUT / f"{name}.parquet")
        weights_fn = None
        if name == "cycle":
            forced = set(rt["scan"]["cycle"]["cycle_forced_ids"])
            inv = 1 / rt["scan"]["cycle"]["cycle_sample_rate"]
            weights_fn = lambda mp: np.where(mp.anchor.isin(forced), 1.0, inv)
        ks = [None] if name == "cycle" else list(range(SWEEP_FLOOR[name], 17))
        rows = []
        for k in (ks if name != "cycle" else [2]):
            for period in ("train", "val", "test", "all"):
                rows.append(evaluate(name, matches, tx, k, period, weights_fn))
        # choose k on train only
        if name != "cycle":
            tr = [r for r in rows if r["period"] == "train"]
            best = max(tr, key=lambda r: (round(f1(r["match_precision_typology"], r["attempt_recall"]), 6), r["k"]))
            chosen[name] = best["k"]
        else:
            chosen[name] = 2
        by_len = {}
        if name == "cycle":
            for n in range(2, 7):
                sub = matches[matches.score == n]
                by_len[n] = evaluate(name, sub, tx, n, "all", weights_fn)
        results[name] = {"sweep": rows, "chosen_k": chosen[name], "by_length": by_len,
                         "runtime": rt["scan"][name], "anchored_latency": rt["anchored_latency"][name]}
    # coverage of typologies without a query
    cover = {}
    flagged = set()
    for name in QUERIES:
        m = pd.read_parquet(OUT / f"{name}.parquet")
        m = m[m.score >= chosen[name]]
        flagged |= set(t for ids in m.txn_ids for t in ids)
    for typ, g in tx[tx.typology.notna()].groupby("typology"):
        cover[typ] = {"txns": len(g), "flagged_by_any_query": int(g.txn_id.isin(flagged).sum()),
                      "share": float(g.txn_id.isin(flagged).mean())}
    unl = tx[(tx.is_laundering == 1) & tx.typology.isna()]
    cover["(laundering, no typology label)"] = {"txns": len(unl), "flagged_by_any_query": int(unl.txn_id.isin(flagged).sum()),
                                                "share": float(unl.txn_id.isin(flagged).mean())}
    out = {"periods": PERIODS, "window_hours": 96, "chosen_min_degree": chosen, "results": results, "coverage": cover}
    DOCS.mkdir(exist_ok=True)
    (DOCS / "typology_eval.json").write_text(json.dumps(out, indent=1, default=float))
    (DOCS / "typology_eval.md").write_text(render_md(out))
    print((DOCS / "typology_eval.md").read_text())


def fmt(x, pct=True):
    if x != x:
        return "n/a"
    return f"{100 * x:.1f}%" if pct else f"{x:.2f}"


def ci(c):
    return f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]" if c[0] == c[0] else ""


def render_md(out):
    L = ["# Typology query evaluation", "",
         "Generated by `scripts/eval_typologies.py`. Window 96 h. Queries run as `agent_reader` over 2022-09-01 to 2022-09-18.",
         "Periods: train Sep 1-6, validation Sep 7-8, test Sep 9-10. Default `min_degree` was chosen on train only "
         "(max F1 of match precision and attempt recall).", "",
         "**Read precision with care.** A match is correct if at least half its transactions are in labelled attempts of that "
         "typology. About 38% of laundering transactions have no typology label, so 'any laundering' precision is also shown.", ""]
    for name, r in out["results"].items():
        k = r["chosen_k"]
        L += [f"## {name}  (default min_degree = {k})" if name != "cycle" else f"## {name}  (lengths 2-6)", ""]
        rt, lat = r["runtime"], r["anchored_latency"]
        L += [f"Global scan: {rt['scan_seconds']} s on {rt['workers']} workers, {rt['start_accounts']:,} start accounts, "
              f"{rt['rows']:,} matches at the sweep floor. Anchored call (agent tool): p50 {lat['p50_ms']:.0f} ms, "
              f"p95 {lat['p95_ms']:.0f} ms, max {lat['max_ms']:.0f} ms.", ""]
        if name == "cycle":
            L += [f"Sampled scan: all {rt['cycle_forced_accounts']} accounts in labelled cycles plus a "
                  f"{int(100 * rt['cycle_sample_rate'])}% random sample ({rt['cycle_sampled_accounts']:,}) of the other "
                  f"{rt['cycle_other_eligible_accounts']:,} eligible accounts, weighted back up. Recall is exact; "
                  f"precision and matches/day are estimates. {rt['skipped_by_degree_cap']:,} accounts above the degree cap are skipped.", ""]
        L += ["| period | attempts | detected | attempt recall (95% CI) | txn recall | matches (est.) | per day | match prec. typology (95% CI) | match prec. any laundering | txn prec. typology |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for row in r["sweep"]:
            if row["k"] != k:
                continue
            L.append(f"| {row['period']} | {row['attempts']} | {row['attempts_detected']} | {fmt(row['attempt_recall'])} {ci(row['attempt_recall_ci'])} | "
                     f"{fmt(row['txn_recall'])} | {row['weighted_matches']:.0f} | {row['matches_per_day']:.0f} | "
                     f"{fmt(row['match_precision_typology'])} {ci(row['match_precision_typology_ci'])} | "
                     f"{fmt(row['match_precision_laundering'])} | {fmt(row['txn_precision_typology'])} |")
        L.append("")
        if name != "cycle":
            L += ["Train-period sweep:", "", "| k | attempt recall | match prec. typology | F1 | matches/day |", "|---|---|---|---|---|"]
            for row in r["sweep"]:
                if row["period"] == "train":
                    L.append(f"| {row['k']} | {fmt(row['attempt_recall'])} | {fmt(row['match_precision_typology'])} | "
                             f"{fmt(f1(row['match_precision_typology'], row['attempt_recall']), pct=False)} | {row['matches_per_day']:.0f} |")
            L.append("")
        else:
            L += ["By cycle length (all periods):", "", "| length | matches (est.) | match prec. typology | match prec. any laundering |", "|---|---|---|---|"]
            for n, row in r["by_length"].items():
                L.append(f"| {n} | {row['weighted_matches']:.0f} | {fmt(row['match_precision_typology'])} {ci(row['match_precision_typology_ci'])} | {fmt(row['match_precision_laundering'])} |")
            L.append("")
    L += ["## Coverage of every labelled transaction by any query (at default k)", "",
          "| typology | txns | flagged | share |", "|---|---|---|---|"]
    for typ, c in out["coverage"].items():
        L.append(f"| {typ} | {c['txns']:,} | {c['flagged_by_any_query']:,} | {fmt(c['share'])} |")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
