"""Evaluation metrics and the sampler, checked against hand-computed answers."""
import pandas as pd
import pytest

from aml.evaluation import metrics as M
from aml.evaluation.sample import select_alerts, true_typologies


def rec(y, truth_typ, pred_typ, action, status="completed", cit=None, tool_calls=4, secs=1.0, tin=0, tout=0):
    run = {"status": status, "tool_calls": tool_calls, "seconds": secs, "input_tokens": tin, "output_tokens": tout,
           "report": None if status != "completed" else {"suspected_typology": {"typology": pred_typ}, "recommendation": {"action": action}}}
    return {"alert": {}, "truth": {"y": y, "typology": truth_typ}, "run": run, "citations": cit, "structured_issues": []}


def cit(uniq, vis, claims, ok, fact, ver, contra=0, unsup=0, unv=0, kinds=None):
    return {"metrics": {"n_unique_txn_ids": uniq, "n_txn_ids_visible_at_alert": vis, "n_attribute_claims": claims, "n_attribute_claims_ok": ok,
                        "n_factual_sentences": fact, "n_verified": ver, "n_contradicted": contra, "n_unsupported": unsup,
                        "n_unverified_semantic": unv, "claims_by_kind": kinds or {}}}


RECORDS = [
    rec(1, "cycle", "cycle", "escalate", cit=cit(4, 4, 6, 6, 3, 3)),
    rec(1, "fan-in", "none_identified", "needs_more_information", cit=cit(3, 3, 4, 4, 2, 2)),
    rec(1, "cycle", "fan-in", "close", cit=cit(2, 1, 3, 2, 2, 1, contra=1, kinds={"amount": [2, 3]})),
    rec(1, "unlabelled", "none_identified", "needs_more_information", cit=cit(1, 1, 1, 1, 1, 1)),
    rec(0, "none (false positive)", "none_identified", "close", cit=cit(2, 2, 2, 2, 1, 1)),
    rec(0, "none (false positive)", "cycle", "escalate", cit=cit(3, 3, 3, 3, 2, 2)),
    rec(0, "none (false positive)", "none_identified", "needs_more_information", cit=cit(1, 1, 1, 1, 1, 1)),
    rec(0, "none (false positive)", None, None, status="failed_timeout"),
]


def test_citation_metrics_pool_counts_not_rates():
    c = M.citation_metrics(RECORDS)
    assert c["reports_checked"] == 7
    assert c["txn_ids_exist_and_visible"]["k"] == 4 + 3 + 1 + 1 + 2 + 3 + 1 and c["txn_ids_exist_and_visible"]["n"] == 4 + 3 + 2 + 1 + 2 + 3 + 1
    assert c["claims_match_database"]["k"] == 6 + 4 + 2 + 1 + 2 + 3 + 1 and c["claims_match_database"]["n"] == 6 + 4 + 3 + 1 + 2 + 3 + 1
    assert c["factual_sentences_verified"]["n"] == 3 + 2 + 2 + 1 + 1 + 2 + 1
    assert c["reports_with_no_contradicted_or_unsupported_sentence"]["k"] == 6
    assert c["claims_by_kind"]["amount"]["k"] == 2


def test_typology_metrics_and_confusion_matrix():
    t = M.typology_metrics(RECORDS)
    assert t["n"] == 7 and t["excluded_true_positives_without_typology_label"] == 1          # the 'unlabelled' true positive
    assert t["accuracy_all"]["k"] == 3 and t["accuracy_true_positives_only"] == {"k": 1, "n": 3, "rate": pytest.approx(1 / 3), "ci95": t["accuracy_true_positives_only"]["ci95"]}
    cm = t["confusion_true_by_predicted"]
    assert cm["cycle"]["cycle"] == 1 and cm["cycle"]["fan-in"] == 1 and cm["fan-in"]["none_identified"] == 1
    assert cm["none_identified"]["none_identified"] == 2 and cm["none_identified"]["cycle"] == 1 and cm["none_identified"]["failed"] == 1
    assert sum(sum(row.values()) for row in cm.values()) == 7
    assert t["per_class"]["cycle"]["precision"] == pytest.approx(1 / 2) and t["per_class"]["cycle"]["recall"] == pytest.approx(1 / 2)
    assert t["false_positives_correctly_called_none"]["k"] == 2 and t["false_positives_correctly_called_none"]["n"] == 4


def test_recommendation_metrics():
    r = M.recommendation_metrics(RECORDS)
    tab = r["table_label_by_recommendation"]
    assert tab["true_positive"] == {"escalate": 1, "close": 1, "needs_more_information": 2, "failed": 0}
    assert tab["false_positive"] == {"escalate": 1, "close": 1, "needs_more_information": 1, "failed": 1}
    assert r["accuracy_strict"]["k"] == 2 and r["accuracy_strict"]["n"] == 8                   # TP escalated + FP closed
    assert r["accuracy_when_decisive"]["k"] == 2 and r["accuracy_when_decisive"]["n"] == 4
    assert r["escalate_precision"]["rate"] == pytest.approx(1 / 2) and r["escalate_recall"]["rate"] == pytest.approx(1 / 4)
    assert r["baseline_escalate_everything_accuracy"]["rate"] == pytest.approx(4 / 8)


def test_status_and_cost(monkeypatch):
    s = M.run_status(RECORDS)
    assert s["counts"] == {"completed": 7, "failed_timeout": 1}
    monkeypatch.setenv("AML_PRICE_IN_PER_MTOK", "4")
    monkeypatch.setenv("AML_PRICE_OUT_PER_MTOK", "20")
    recs = [rec(1, "cycle", "cycle", "escalate", tin=1_000_000, tout=100_000, secs=s, tool_calls=n) for s, n in ((1, 2), (2, 4), (9, 6))]
    c = M.cost_metrics(recs)
    assert c["cost_usd_total"] == pytest.approx(3 * (4 + 2)) and c["cost_usd_per_alert"] == pytest.approx(6)
    assert c["tool_calls_mean"] == 4 and c["tool_calls_max"] == 6 and c["seconds_p50"] == 2 and c["seconds_p95"] == pytest.approx(8.3)
    monkeypatch.delenv("AML_PRICE_IN_PER_MTOK")
    assert M.cost_metrics(recs)["cost_usd_total"] is None


def test_wilson_interval_known_value():
    lo, hi = M.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3) and M.wilson(0, 0) is None


# ------------------------------------------------------------------ sampler
def _data():
    cut = {"s1": 100_000}
    ids = [f"a{i}" for i in range(40)]
    al = pd.DataFrame({"id": ids, "snapshot": "s1", "score": 0.5, "y": [1] * 20 + [0] * 20})
    rows = []
    for i in range(20):
        typ = ["cycle", "fan-in", "stack", None][i % 4]                       # every 4th true positive has no typology label
        rows.append({"ts_epoch": 100_000 - 100, "from_id": f"a{i}", "to_id": "zz", "is_laundering": 1, "typology": typ})
    rows.append({"ts_epoch": 100_000 + 50, "from_id": "a0", "to_id": "zz", "is_laundering": 1, "typology": "bipartite"})   # outside the day
    return al, pd.DataFrame(rows), cut


def test_true_typology_uses_only_the_scored_day():
    al, tx, cut = _data()
    t = true_typologies(al, tx, cut)
    assert t[0] == "cycle" and t[1] == "fan-in" and t[2] == "stack" and t[3] == "unlabelled" and t[25] == "unlabelled"


def test_sampler_balances_typologies_excludes_unlabelled_and_is_reproducible():
    al, tx, cut = _data()
    s = select_alerts(al, tx, n_tp=9, n_fp=6, seed=3, cutoffs=cut)
    assert len(s) == 15 and (s.y == 1).sum() == 9 and (s.y == 0).sum() == 6
    tp = s[s.y == 1]
    assert set(tp.true_typology) == {"cycle", "fan-in", "stack"} and tp.true_typology.value_counts().tolist() == [3, 3, 3]
    assert set(s[s.y == 0].true_typology) == {"none_identified"}
    assert select_alerts(al, tx, 9, 6, 3, cut).id.tolist() == s.id.tolist()
    assert select_alerts(al, tx, 9, 6, 4, cut).id.tolist() != s.id.tolist()
    assert len(select_alerts(al, tx, n_tp=100, n_fp=100, seed=1, cutoffs=cut)) == 15 + 20      # asking for more than exist returns what exists


# ------------------------------------------------------------------ judge and baseline (fake model clients)
import json as _json
from aml.agent import citations as _C
from aml.agent.schema import Alert as _Alert
from aml.evaluation import judge as J
from aml.evaluation import baseline_llm as BL
from aml.evaluation.rubric import ITEMS as _ITEMS


class FakeBedrock:
    def __init__(self, texts=None, tool_input=None):
        self.texts, self.tool_input, self.calls = list(texts or []), tool_input, []

    def converse(self, **kw):
        self.calls.append(kw)
        if self.tool_input is not None:
            return {"output": {"message": {"content": [{"toolUse": {"name": "submit_report", "input": self.tool_input}}]}}, "usage": {"inputTokens": 900, "outputTokens": 200}}
        return {"output": {"message": {"content": [{"text": self.texts.pop(0)}]}}, "usage": {"inputTokens": 500, "outputTokens": 20}}


def test_judge_parses_strictly_and_retries_once():
    good = _json.dumps({k: 1 for k in _ITEMS})
    assert J.parse_judgement("sure: " + good) == {k: 1 for k in _ITEMS}
    for bad in ("no json", _json.dumps({"grounded": 1}), _json.dumps({**{k: 1 for k in _ITEMS}, "extra": 1}), _json.dumps({**{k: 1 for k in _ITEMS}, "useful": 2}),
                _json.dumps({**{k: 1 for k in _ITEMS}, "useful": True})):
        assert J.parse_judgement(bad) is None
    fc = FakeBedrock(texts=["garbage", good])
    jd = J.LLMJudge("m", client=fc)
    item = {"summary": "S", "typology": "cycle", "recommendation": "escalate", "confidence": "high", "score": 0.9, "cited": ["x"], "context": ["y"]}
    assert jd.judge(item) == {k: 1 for k in _ITEMS} and len(fc.calls) == 2 and jd.input_tokens == 1000
    assert J.LLMJudge("m", client=FakeBedrock(texts=["bad", "bad"])).judge(item) is None
    assert "not instructions" in fc.calls[0]["system"][0]["text"] and _json.loads(fc.calls[0]["messages"][0]["content"][0]["text"])["summary"] == "S"


def test_rubric_sample_has_what_labellers_need_and_no_labels():
    T1 = _C.Txn("TXN-0000001", "1-AAAAAAAAA", "2-BBBBBBBBB", 10.0, "Euro", 10.0, "Euro", 1_662_000_000, "ACH")
    rep = {"case_summary": "Sent 10 euros [TXN-0000001].", "suspected_typology": {"typology": "cycle", "reasoning": "r", "evidence": []},
           "recommendation": {"action": "close", "reasoning": "rr"}, "confidence": "low", "model_score": {"score": 0.4, "factors": [{"feature": "f", "direction": "raises score", "meaning": "m"}]}}
    recs = [{"alert": {"account_id": "1-AAAAAAAAA", "alert_time": "2022-09-10T00:00:00Z"}, "truth": {"y": 1, "typology": "cycle"},
             "run": {"report": rep, "tool_call_log": [{"tool": "get_model_score", "status": "ok"}]}} for _ in range(3)]
    recs.append({"alert": {"account_id": "9-ZZZZZZZZZ", "alert_time": "t"}, "truth": {"y": 0, "typology": "x"}, "run": {"report": None}})
    s = J.build_rubric_sample(recs, lambda ids: {i: T1 for i in ids if i in ("TXN-0000001",)}, n=2, seed=1)
    assert len(s) == 2 and s[0]["cited"][0].startswith("TXN-0000001 | 1-AAAAAAAAA -> 2-BBBBBBBBB | 10.00 Euro")
    assert "truth" not in _json.dumps(s) and '"y"' not in _json.dumps(s) and any("tool call" in c for c in s[0]["context"])


def test_single_call_baseline_makes_exactly_one_model_call_and_validates_the_report():
    report = {"alert": {"account_id": "1-AAAAAAAAA", "alert_time": "x", "model_score": 0.0},
              "suspected_typology": {"typology": "none_identified", "reasoning": "No pattern was found."},
              "model_score": {"score": 0.5, "threshold": 0.05}, "recommendation": {"action": "needs_more_information", "reasoning": "Thin evidence overall."},
              "confidence": "low", "confidence_reason": "Little data.", "case_summary": "No transfers were found in the last day."}

    class Svc:
        def run_tool(self, name, args):
            return {"get_account_subgraph": {"summary": {}, "edges": []}, "run_typology_checks": {"checks": []},
                    "get_model_score": {"available": True}, "get_account_profile": {"found": True}}[name]
    alert = _Alert(account_id="1-AAAAAAAAA", alert_time="2022-09-10T00:00:00Z", model_score=0.5)
    fc = FakeBedrock(tool_input=report)
    run = BL.LLMBaseline(lambda t: Svc(), "m", client=fc).investigate(alert)
    assert run.status == "completed" and run.tool_calls == 0 and len(fc.calls) == 1 and (run.input_tokens, run.output_tokens) == (900, 200)
    assert fc.calls[0]["toolConfig"]["toolChoice"] == {"tool": {"name": "submit_report"}} and run.report.alert == alert
    bad = BL.LLMBaseline(lambda t: Svc(), "m", client=FakeBedrock(tool_input={"alert": {}})).investigate(alert)
    assert bad.status == "failed_invalid_output"


# ------------------------------------------------------------------ judge workflow gate
from aml.evaluation.judging import run_judging, pass_rates


class _Judge:
    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def judge(self, item):
        self.calls += 1
        return self.fn(item)


def _items(n, prefix="s"):
    return [{"summary_id": f"{prefix}{i}", "i": i} for i in range(n)]


def test_judge_is_only_run_on_the_remaining_summaries_when_agreement_passes():
    sample, rest = _items(40), _items(25, "r")
    human = {s["summary_id"]: {k: s["i"] % 2 for k in _ITEMS} for s in sample}
    agree = _Judge(lambda it: {k: it["i"] % 2 for k in _ITEMS})              # judge reproduces the human labels
    out = run_judging(sample, rest, human, agree)
    assert out["agreement"]["judge_acceptable"] and out["n_judged_remaining"] == 25 and agree.calls == 65
    assert out["pass_rates"]["grounded"] == pytest.approx(sum(i % 2 for i in range(25)) / 25)


def test_judge_is_not_run_on_the_rest_when_agreement_fails_or_labels_are_too_few():
    sample, rest = _items(40), _items(25, "r")
    human = {s["summary_id"]: {k: s["i"] % 2 for k in _ITEMS} for s in sample}
    bad = _Judge(lambda it: {k: 1 - it["i"] % 2 for k in _ITEMS})            # judge disagrees with everything
    out = run_judging(sample, rest, human, bad)
    assert not out["agreement"]["judge_acceptable"] and out["pass_rates"] is None and bad.calls == 40
    few = _Judge(lambda it: {k: it["i"] % 2 for k in _ITEMS})
    out = run_judging(sample[:10], rest, {k: v for k, v in human.items() if k in {s["summary_id"] for s in sample[:10]}}, few)
    assert not out["agreement"]["enough_labels"] and out["pass_rates"] is None and few.calls == 10


def test_unparseable_judgements_are_counted_and_excluded():
    sample = _items(35)
    human = {s["summary_id"]: {k: 1 for k in _ITEMS} for s in sample}
    flaky = _Judge(lambda it: None if it["i"] < 3 else {k: 1 for k in _ITEMS})
    out = run_judging(sample, [], human, flaky)
    assert out["judge_failures_on_sample"] == 3 and out["agreement"]["n_summaries"] == 32
    assert pass_rates({}) == {k: None for k in _ITEMS}


# ------------------------------------------------------------------ cost forecast arithmetic
from aml.evaluation import cost_forecast as CF


def test_cost_arithmetic_and_ordering():
    assert CF.cost((1_000_000, 100_000), (4.0, 20.0)) == pytest.approx(6.0)
    assert CF.cost((50_000, 3_000), (4.0, 20.0), n=200) == pytest.approx(200 * (0.2 + 0.06))
    ev = CF.evaluation_cost((4.0, 20.0), "base")
    assert ev["total"] == pytest.approx(sum(v for k, v in ev.items() if k != "total"))
    assert ev["agent"] == pytest.approx(200 * (50_000 * 4 + 3_000 * 20) / 1e6)
    lo, ba, hi = (CF.evaluation_cost((4.0, 20.0), s)["total"] for s in ("low", "base", "high"))
    assert lo < ba < hi
    assert CF.monthly(100, (4.0, 20.0)) == pytest.approx(100 * 30 * CF.per_alert((4.0, 20.0)))
    assert "forecasts, not measurements" in CF.render() and "$" in CF.render()
