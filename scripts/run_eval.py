"""make eval: sample alerts, run the investigator(s), check every citation, score, and write eval/results/<timestamp>.{json,md}.

  python scripts/run_eval.py [--investigators template,baseline-llm,llm] [--n-tp 100 --n-fp 100 --seed 1] [--workers 4]

template      deterministic investigator (no model); the default, needs nothing but Neo4j
baseline-llm  one model call on a prebuilt evidence summary, no tools
llm           the tool-using agent (Strands + Bedrock)
Model settings come from AML_AGENT_MODEL / AWS_REGION; prices (for cost) from AML_PRICE_IN_PER_MTOK / AML_PRICE_OUT_PER_MTOK.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from aml.agent import citations as C
from aml.agent.schema import Alert
from aml.app.service import alert_id_for
from aml.evaluation import judge as J
from aml.evaluation.compare import compare
from aml.evaluation.metrics import summarise
from aml.evaluation.report import render
from aml.evaluation.sample import select_alerts
from aml.graph.db import driver_for
from aml.mcp_server.service import ToolService
from aml.splits import SNAPSHOTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "results"


def iso(e) -> str:
    return datetime.fromtimestamp(int(e), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--investigators", default="template")
    ap.add_argument("--n-tp", type=int, default=100)
    ap.add_argument("--n-fp", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default=os.environ.get("AML_AGENT_MODEL", "us.anthropic.claude-sonnet-5-5"))
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    args = ap.parse_args()
    names = [n.strip() for n in args.investigators.split(",")]

    art = ROOT / "data" / "artifacts"
    meta_c = json.loads((art / "model_c_meta.json").read_text())
    thr = meta_c["threshold"]
    alerts = pd.read_parquet(ROOT / "data/processed/alerts_model_c_test.parquet")          # includes labels: used for sampling and scoring only
    tx = pd.read_parquet(ROOT / "data/processed/transactions.parquet", columns=["ts_epoch", "from_id", "to_id", "is_laundering", "typology"])
    sample = select_alerts(alerts, tx, args.n_tp, args.n_fp, args.seed)
    print(f"sample: {len(sample)} alerts ({int(sample.y.sum())} true positives)\n{sample.true_typology.value_counts().to_string()}", flush=True)

    svcs: dict[int, ToolService] = {}

    def service_for(as_of: int) -> ToolService:
        if as_of not in svcs:
            svcs[as_of] = ToolService("bolt://localhost:7687" if "NEO4J_URI" not in os.environ else os.environ["NEO4J_URI"],
                                      os.environ["AGENT_READER_PASSWORD"], os.environ.get("NEO4J_DATABASE", "neo4j"), as_of=as_of,
                                      audit_path=ROOT / "logs" / "mcp_calls_eval.jsonl")
        return svcs[as_of]

    drv = driver_for("reader")
    fetch = C.db_fetch(drv)
    semantic = None
    investigators = {}
    for n in names:
        if n == "template":
            from aml.investigator.template import TemplateInvestigator
            investigators[n] = TemplateInvestigator(service_for)
        elif n == "baseline-llm":
            from aml.evaluation.baseline_llm import LLMBaseline
            investigators[n] = LLMBaseline(service_for, args.model, args.region)
            semantic = semantic or C.BedrockSemanticChecker(args.model, args.region)
        elif n == "llm":
            from aml.agent.runner import AgentConfig, investigate
            cfg = AgentConfig(model_id=args.model, region=args.region, log_path=str(ROOT / "logs" / "mcp_calls_agent.jsonl"))
            investigators[n] = type("Agent", (), {"investigate": staticmethod(lambda a, cfg=cfg: investigate(a, cfg))})()
            semantic = semantic or C.BedrockSemanticChecker(args.model, args.region)
        else:
            sys.exit(f"unknown investigator {n!r}")

    def one(inv, row) -> dict:
        alert = Alert(account_id=row.id, alert_time=iso(row.cutoff), model_score=float(row.score))
        run = inv.investigate(alert)
        rec = {"alert_id": alert_id_for(row.snapshot, row.id), "alert": alert.model_dump(),
               "truth": {"y": int(row.y), "typology": row.true_typology}, "run": run.model_dump(), "citations": None, "structured_issues": []}
        if run.report:
            try:
                cr = C.check_summary(run.report.case_summary, fetch, int(row.cutoff), semantic)
            except Exception:                                   # semantic checker unavailable: fall back to deterministic only
                cr = C.check_summary(run.report.case_summary, fetch, int(row.cutoff), None)
            rec["citations"] = cr.as_dict()
            rec["structured_issues"] = C.check_structured(run.report, fetch, int(row.cutoff))
        return rec

    all_records: dict[str, list[dict]] = {}
    for name, inv in investigators.items():
        t0 = time.time()
        rows = list(sample.itertuples())
        workers = 1 if name == "llm" and args.workers < 2 else args.workers
        with ThreadPoolExecutor(max_workers=workers) as ex:
            recs = list(ex.map(lambda r, inv=inv: one(inv, r), rows))
        all_records[name] = recs
        done = sum(r["run"]["status"] == "completed" for r in recs)
        print(f"{name}: {done}/{len(recs)} completed in {time.time() - t0:.0f}s", flush=True)

    summaries = {n: summarise(r) for n, r in all_records.items()}
    comparisons = []
    order = [n for n in ("llm", "baseline-llm", "template") if n in all_records]
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            comparisons.append(compare(a, all_records[a], b, all_records[b]))
    ts = datetime.now().strftime("%Y%m%dT%H%M%S")
    meta = {"timestamp": ts, "n_alerts": len(sample), "n_true_positive": int(sample.y.sum()), "n_false_positive": int((sample.y == 0).sum()),
            "seed": args.seed, "investigators": names, "threshold": thr, "model_id": args.model,
            "sample_by_typology": sample.true_typology.value_counts().to_dict(),
            "alerts": [{"alert_id": alert_id_for(r.snapshot, r.id), "score": round(float(r.score), 5)} for r in sample.itertuples()]}
    result = {"meta": meta, "summaries": summaries, "comparisons": comparisons, "judge": None}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{ts}.json").write_text(json.dumps(result, indent=1, default=str))
    (OUT / f"{ts}.records.json").write_text(json.dumps(all_records, default=str))
    (OUT / f"{ts}.md").write_text(render(result))

    # the 50 summaries for human labelling come from the most capable investigator that ran
    primary = next(n for n in ("llm", "baseline-llm", "template") if n in all_records)
    rubric = J.build_rubric_sample(all_records[primary], fetch, n=50, seed=args.seed)
    for item in rubric:
        item["investigator"] = primary
    (ROOT / "data" / "app").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "app" / "rubric_sample.json").write_text(json.dumps(rubric, indent=1))
    drv.close()
    print(render(result))
    print(f"\nwrote {OUT / (ts + '.json')}, {ts}.md and {ts}.records.json; {len(rubric)} summaries ready for labelling ({primary})")


if __name__ == "__main__":
    main()
