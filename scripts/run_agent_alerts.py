"""Run the investigator on a sample of test-period alerts and check every citation.

  python -I scripts/run_agent_alerts.py --n 10 --seed 1 [--dry-run] [--model ID] [--region R]

Selection (labels are used only here, never in a prompt or tool): half true positives spread across typologies,
half false positives (alerts whose account had no laundering transaction in the scored day).
Writes eval/results/agent_trace_<timestamp>.json with, per alert: ground truth, the full run (conversation, tool calls,
tokens, status), the citation report, and structured-field issues. Prints a readable trace.
"""
import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from aml.agent import citations as C
from aml.agent.runner import AgentConfig, investigate
from aml.agent.schema import Alert
from aml.graph.db import driver_for
from aml.splits import SNAPSHOTS

ROOT = Path(__file__).resolve().parents[1]


def iso(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def select_alerts(n: int, seed: int) -> pd.DataFrame:
    al = pd.read_parquet(ROOT / "data/processed/alerts_model_c_test.parquet")
    cut = {s.name: s.cutoff for s in SNAPSHOTS}
    al["cutoff"] = al["snapshot"].map(cut)
    tx = pd.read_parquet(ROOT / "data/processed/transactions.parquet",
                         columns=["ts_epoch", "from_id", "to_id", "is_laundering", "typology", "attempt_id"])
    tx = tx[(tx.is_laundering == 1) & (tx.ts_epoch < max(cut.values()))]
    rows = []
    for snap, g in al[al.y == 1].groupby("snapshot"):
        c = cut[snap]
        w = tx[(tx.ts_epoch >= c - 86400) & (tx.ts_epoch < c)]
        long = pd.concat([w.assign(id=w.from_id), w.assign(id=w.to_id)])
        long["typology"] = long["typology"].fillna("unlabelled")
        typ = long.groupby("id")["typology"].agg(lambda s: s.value_counts().index[0])
        rows.append(g.assign(true_typology=g["id"].map(typ).fillna("unlabelled")))
    tp = pd.concat(rows)
    rng = random.Random(seed)
    # one true positive per typology first (round robin), then fill
    picks, pool = [], {t: g.sample(frac=1, random_state=seed) for t, g in tp.groupby("true_typology")}
    order = sorted(pool)
    while len(picks) < n // 2 and any(len(p) for p in pool.values()):
        for t in order:
            if pool[t].shape[0] and len(picks) < n // 2:
                picks.append(pool[t].iloc[0]); pool[t] = pool[t].iloc[1:]
    fp = al[al.y == 0]
    n_fp = n - len(picks)
    high = fp.nlargest(max(1, n_fp // 2), "score")
    rest = fp.drop(high.index).sample(n_fp - len(high), random_state=seed)
    fps = pd.concat([high, rest]).assign(true_typology="none (false positive)")
    out = pd.concat([pd.DataFrame(picks), fps]).reset_index(drop=True)
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def show(rec):
    a, run = rec["alert"], rec["run"]
    print("=" * 100)
    print(f"ALERT {a['account_id']}  score {a['model_score']:.4f}  time {a['alert_time']}   truth: label={rec['truth']['y']} typology={rec['truth']['typology']}")
    print(f"status: {run['status']}  tool calls: {run['tool_calls']}  tokens in/out: {run['input_tokens']}/{run['output_tokens']}  {run['seconds']}s")
    for e in run["tool_call_log"]:
        print(f"   tool {e['tool']:<22} {json.dumps(e['args'])[:90]}  [{e['status']}]")
    if run.get("failure_detail"):
        print("   failure:", run["failure_detail"][:300])
    rep = run.get("report")
    if rep:
        print(f"typology: {rep['suspected_typology']['typology']}  | recommendation: {rep['recommendation']['action']}  | confidence: {rep['confidence']}")
        print("summary:", rep["case_summary"])
        m = rec["citations"]["metrics"]
        print(f"citations: ids valid {m['txn_id_validity']}  claims ok {m['claim_match_rate']}  sentences verified {m['sentence_pass_rate']}  "
              f"(contradicted {m['n_contradicted']}, unsupported {m['n_unsupported']}, unverified {m['n_unverified_semantic']})")
        for s in rec["citations"]["sentences"]:
            if s["status"] not in ("verified", "non_factual"):
                print(f"   [{s['status']}] {s['text'][:140]}  -> {'; '.join(s['issues'])[:200]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model")
    ap.add_argument("--region")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sel = select_alerts(args.n, args.seed)
    print(sel[["id", "snapshot", "score", "y", "true_typology"]].to_string())
    if args.dry_run:
        return
    cfg = AgentConfig(**({"model_id": args.model} if args.model else {}), **({"region": args.region} if args.region else {}),
                      log_path=str(ROOT / "logs" / "mcp_calls_agent.jsonl"))
    drv = driver_for("reader")
    fetch = C.db_fetch(drv, cfg.database)
    sem = C.BedrockSemanticChecker(cfg.model_id, cfg.region)
    records = []
    for r in sel.itertuples():
        alert = Alert(account_id=r.id, alert_time=iso(r.cutoff), model_score=float(r.score))
        run = investigate(alert, cfg)
        rec = {"alert": alert.model_dump(), "truth": {"y": int(r.y), "typology": r.true_typology}, "run": run.model_dump()}
        if run.report:
            as_of = int(r.cutoff)
            try:
                rep = C.check_summary(run.report.case_summary, fetch, as_of, sem)
            except Exception as e:                       # the semantic checker may be unavailable; fall back to deterministic only
                rep = C.check_summary(run.report.case_summary, fetch, as_of, None)
                rep.metrics["semantic_checker_error"] = f"{type(e).__name__}: {str(e)[:120]}"
            rec["citations"] = rep.as_dict()
            rec["structured_issues"] = C.check_structured(run.report, fetch, as_of)
        records.append(rec)
        show(rec) if rec.get("citations") or run.status != "completed" else show({**rec, "citations": {"metrics": {}, "sentences": []}})
    out = ROOT / "eval" / "results" / f"agent_trace_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    out.write_text(json.dumps({"config": vars(cfg), "records": records}, indent=1, default=str))
    drv.close()
    print("\nwrote", out)


if __name__ == "__main__":
    main()
