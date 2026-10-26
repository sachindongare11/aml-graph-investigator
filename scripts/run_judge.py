"""make judge: compare an LLM judge with your labels on the 50-summary sample; judge the rest only if agreement is high enough.

  python scripts/run_judge.py [--rater NAME] [--results eval/results/<ts>.json] [--model ID] [--region R] [--dry-run]

Needs: labels from the labelling page (30 or more), a finished `make eval` run, and model access for the judge.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from aml.agent import citations as C
from aml.app.service import AppConfig
from aml.app.store import Store
from aml.evaluation import judge as J
from aml.evaluation.judging import run_judging
from aml.evaluation.report import render
from aml.graph.db import driver_for

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rater")
    ap.add_argument("--results")
    ap.add_argument("--model", default=os.environ.get("AML_JUDGE_MODEL", os.environ.get("AML_AGENT_MODEL", "us.anthropic.claude-sonnet-5-5")))
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    store = Store(AppConfig().db_path)
    labels = store.labels(a.rater)
    raters = sorted({l["rater"] for l in labels})
    if not raters:
        sys.exit("no human labels yet: label summaries on the 'Rubric labelling' page first")
    rater = a.rater or max(raters, key=lambda r: sum(l["rater"] == r for l in labels))
    human: dict[str, dict[str, int]] = {}
    for l in store.labels(rater):
        human.setdefault(l["summary_id"], {})[l["item"]] = l["value"]
    human = {k: v for k, v in human.items() if len(v) == len(J.ITEMS)}
    print(f"rater {rater}: {len(human)} fully labelled summaries (raters present: {raters})")
    if a.dry_run:
        return

    res_path = Path(a.results) if a.results else sorted((ROOT / "eval" / "results").glob("2*.json"))[-1]
    result = json.loads(res_path.read_text())
    records = json.loads(res_path.with_name(res_path.name.replace(".json", ".records.json")).read_text())
    sample = json.loads((ROOT / "data" / "app" / "rubric_sample.json").read_text())
    primary = sample[0].get("investigator") or next(iter(records))
    drv = driver_for("reader")
    everyone = J.build_rubric_sample(records[primary], C.db_fetch(drv), n=10**6, seed=1)
    in_sample = {s["summary_id"] for s in sample}
    remaining = [s for s in everyone if s["summary_id"] not in in_sample]
    out = run_judging(sample, remaining, human, J.LLMJudge(a.model, a.region))
    out["model_id"], out["rater"] = a.model, rater
    result["judge"] = out
    res_path.write_text(json.dumps(result, indent=1, default=str))
    res_path.with_suffix(".md").write_text(render(result))
    print(out["agreement"]["verdict"])
    for item, v in out["agreement"]["per_item"].items():
        print(f"  {item:24s} n={v['n']:3d} kappa={v['kappa']}")
    drv.close()


if __name__ == "__main__":
    main()
