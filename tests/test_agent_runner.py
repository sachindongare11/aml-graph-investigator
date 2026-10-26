"""Agent runner without a model: failure states, the 12-call budget, timeouts, and the tool server's environment."""
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from aml.agent import runner as R
from aml.agent.schema import Alert, CaseReport

ALERT = Alert(account_id="10-8000AAAA1", alert_time="2022-09-10T00:00:00Z", model_score=0.9123)


def good_report(**over):
    d = dict(
        alert=dict(account_id="99-8000FFFF9", alert_time="wrong", model_score=0.1),          # the model restates the alert wrongly
        suspected_typology=dict(typology="none_identified", reasoning="No pattern was returned by the checks."),
        model_score=dict(score=0.9123, threshold=0.0539, factors=[]),
        recommendation=dict(action="needs_more_information", reasoning="Only two transfers were visible."),
        confidence="low", confidence_reason="Very little activity to examine.",
        case_summary="The account made two transfers in the last day [TXN-0000001, TXN-0000002].")
    d.update(over)
    return CaseReport.model_validate(d)


class FakeAgent:
    def __init__(self, behaviour, hook=None):
        self.behaviour, self.hook, self.cancelled = behaviour, hook, False

    def __call__(self, prompt):
        self.prompt = prompt
        return self.behaviour(self)

    def cancel(self):
        self.cancelled = True


def opener_for(behaviour, holder=None):
    @contextmanager
    def opener(alert, hook, cfg):
        a = FakeAgent(behaviour, hook)
        if holder is not None:
            holder.append(a)
        yield a
    return opener


def result(report, usage=None):
    return SimpleNamespace(structured_output=report, metrics=SimpleNamespace(accumulated_usage=usage or {"inputTokens": 1200, "outputTokens": 340}))


# ------------------------------------------------------------------ outcomes
def test_success_returns_a_validated_report_with_our_alert_and_token_counts():
    run = R.investigate(ALERT, R.AgentConfig(timeout_s=5), opener_for(lambda a: result(good_report())))
    assert run.status == "completed" and run.failure_detail is None
    assert run.report.alert == ALERT                                                    # overwritten with the real alert
    assert (run.input_tokens, run.output_tokens) == (1200, 340) and run.seconds >= 0


def test_the_conversation_is_kept_even_when_the_run_fails():
    msgs = [{"role": "user", "content": [{"text": "Alert"}]}, {"role": "assistant", "content": [{"toolUse": {"name": "get_model_score"}}]}]

    def boom(a):
        a.messages = msgs
        raise RuntimeError("model went away")
    run = R.investigate(ALERT, R.AgentConfig(), opener_for(boom))
    assert run.status == "failed_model_error" and run.trace == msgs


def test_the_prompt_carries_the_alert_but_not_labels():
    holder = []
    R.investigate(ALERT, R.AgentConfig(), opener_for(lambda a: result(good_report()), holder))
    p = holder[0].prompt
    assert ALERT.account_id in p and "2022-09-10T00:00:00Z" in p and "0.9123" in p
    assert "launder" not in p.lower()


def test_timeout_cancels_the_agent_and_reports_a_timeout():
    holder = []
    t0 = time.time()
    run = R.investigate(ALERT, R.AgentConfig(timeout_s=0.3), opener_for(lambda a: time.sleep(2) or result(good_report()), holder))
    assert run.status == "failed_timeout" and holder[0].cancelled and time.time() - t0 < 1.5 and run.report is None


def test_no_structured_output_is_an_invalid_output_failure():
    run = R.investigate(ALERT, R.AgentConfig(), opener_for(lambda a: result(None)))
    assert run.status == "failed_invalid_output"


def test_an_invalid_report_is_rejected_with_the_reason():
    bad = SimpleNamespace(model_dump=lambda: {"alert": ALERT.model_dump(), "case_summary": "short"})
    run = R.investigate(ALERT, R.AgentConfig(), opener_for(lambda a: result(bad)))
    assert run.status == "failed_invalid_output" and "validation error" in run.failure_detail


def test_a_model_error_becomes_a_status_not_an_exception():
    def boom(a):
        raise RuntimeError("AccessDeniedException: Your account is currently being verified")
    run = R.investigate(ALERT, R.AgentConfig(), opener_for(boom))
    assert run.status == "failed_model_error" and "being verified" in run.failure_detail


def test_failure_to_start_the_tool_server_is_a_status_too():
    @contextmanager
    def broken(alert, hook, cfg):
        raise ConnectionError("MCP server did not start")
        yield
    run = R.investigate(ALERT, R.AgentConfig(), broken)
    assert run.status == "failed_tool_error" and "MCP" in run.failure_detail


def test_budget_exhaustion_without_a_report_is_its_own_failure_state():
    def spend_then_fail(agent):
        for i in range(15):
            agent.hook.before(SimpleNamespace(tool_use={"name": "get_transactions", "input": {}, "toolUseId": str(i)}, cancel_tool=None))
        return result(None)
    run = R.investigate(ALERT, R.AgentConfig(), opener_for(spend_then_fail))
    assert run.status == "failed_tool_budget" and run.tool_calls == 12
    assert sum(e["status"] == "refused_over_budget" for e in run.tool_call_log) == 3


def test_budget_exhaustion_followed_by_a_valid_report_still_completes_within_the_cap():
    def spend_then_answer(agent):
        for i in range(13):
            agent.hook.before(SimpleNamespace(tool_use={"name": "get_account_profile", "input": {}, "toolUseId": str(i)}, cancel_tool=None))
        return result(good_report())
    run = R.investigate(ALERT, R.AgentConfig(), opener_for(spend_then_answer))
    assert run.status == "completed" and run.tool_calls == 12


# ------------------------------------------------------------------ the budget hook
def event(name, i, **kw):
    return SimpleNamespace(tool_use={"name": name, "input": {"n": i}, "toolUseId": str(i)}, cancel_tool=None, exception=None, result={}, **kw)


def test_hook_allows_exactly_twelve_calls_then_refuses_with_a_message():
    hook = R.ToolBudgetHook(12)
    evs = [event("get_transactions", i) for i in range(14)]
    for e in evs:
        hook.before(e)
    assert [e.cancel_tool is None for e in evs] == [True] * 12 + [False] * 2
    assert "budget" in evs[12].cancel_tool.lower() and hook.executed == 12 and hook.refused == 2


def test_hook_records_status_and_latency_per_call():
    hook = R.ToolBudgetHook(3)
    ok, bad = event("get_model_score", 1), event("get_account_profile", 2)
    hook.before(ok); hook.before(bad)
    hook.after(ok)
    bad.exception = RuntimeError("x")
    hook.after(bad)
    assert [(l["tool"], l["status"]) for l in hook.log] == [("get_model_score", "ok"), ("get_account_profile", "error")]
    assert all(l["seconds"] is not None for l in hook.log)


# ------------------------------------------------------------------ tool server environment and prompt
def test_tool_server_gets_only_the_read_only_credential(monkeypatch):
    for k, v in {"AGENT_READER_PASSWORD": "reader", "PIPELINE_USER_PASSWORD": "pipe", "NEO4J_ADMIN_PASSWORD": "admin",
                 "AWS_ACCESS_KEY_ID": "AKIA", "AWS_SECRET_ACCESS_KEY": "secret", "ANTHROPIC_API_KEY": "k"}.items():
        monkeypatch.setenv(k, v)
    env = R.tool_server_env(ALERT, R.AgentConfig(log_path="/tmp/x.jsonl"))
    assert env["AGENT_READER_PASSWORD"] == "reader" and env["AML_AS_OF"] == ALERT.alert_time
    blob = " ".join(f"{k}={v}" for k, v in env.items())
    for secret in ("pipe", "admin", "AKIA", "secret"):
        assert secret not in blob
    assert not [k for k in env if k.startswith(("AWS_", "ANTHROPIC", "PIPELINE", "NEO4J_ADMIN"))]


def test_system_prompt_states_the_rules_the_checker_enforces():
    p = R.SYSTEM_PROMPT
    for phrase in ("at most 12 tool calls", "[TXN-0000123]", "<untrusted_data>", "none_identified", "needs_more_information",
                   "not a probability", "before the alert time"):
        assert phrase in p, phrase
