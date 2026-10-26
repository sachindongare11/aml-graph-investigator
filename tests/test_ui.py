"""UI: rendering helpers (injection safety) and smoke tests of both Streamlit pages against a fake API."""
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from aml.agent.schema import CaseReport
from aml.ui import render

ALERT = "20220910:12-8006757B0"
UI = Path(__file__).resolve().parents[1] / "src" / "aml" / "ui"


# ------------------------------------------------------------------ rendering helpers
HOSTILE = ["[click me](http://evil.example/steal?x=1)", "![pixel](http://evil.example/p.png)", "<img src=x onerror=alert(1)>",
           "<script>alert(1)</script>", "**bold** _it_ `code` # heading", "[a]: http://evil.example", "| a | b |", "> quote", "javascript:alert(1)"]


@pytest.mark.parametrize("text", HOSTILE)
def test_escaped_text_contains_no_live_markdown(text):
    esc = render.escape_md(text)
    stripped = re.sub(r"\\.", "", esc)                    # remove every escaped character
    assert not re.search(r"[\\`*_{}\[\]()#+\-.!|>~<&$:/@]", stripped), esc


def test_citations_become_links_and_everything_else_is_escaped():
    md = render.sentence_md("It sent $5 [TXN-0000001, TXN-0000002] to [x](http://evil).", ALERT)
    assert md.count("](?alert=20220910%3A12-8006757B0&txn=TXN-000000") == 2
    assert "http://evil" not in re.sub(r"\\.", "", md) and "[x]" not in md
    assert "[TXN-0000001](?alert=" in md and "[TXN-0000002](?alert=" in md


def test_a_link_inside_a_summary_cannot_survive_next_to_a_citation():
    md = render.sentence_md("[TXN-0000001](http://evil.example) and TXN-0000002", ALERT)
    assert "evil.example" not in re.sub(r"\\.", "", md).replace("TXN", "") or "\\(" in md
    assert md.count("](?alert=") == 2 and "(http://evil" not in md


def test_unwrap_returns_plain_text_for_display():
    assert render.unwrap('<untrusted_data field="bank_name">Oasis &amp; Co &lt;b&gt;</untrusted_data>') == "Oasis & Co <b>"
    assert render.unwrap(None) == "-" and render.unwrap("plain") == "plain"


def test_graph_html_uses_ids_only_and_marks_cited_edges():
    sub = {"edges": [
        {"txn_id": "TXN-0000001", "src": "1-AAAAAAAAA", "dst": "2-BBBBBBBBB", "amount": 10.0, "currency": "Euro",
         "timestamp": "2022-09-09T10:00:00Z", "payment_format": "ACH"},
        {"txn_id": "TXN-0000002", "src": "2-BBBBBBBBB", "dst": '<untrusted_data field="account_id">1-x"><script>alert(1)</script></untrusted_data>',
         "amount": 5.0, "currency": '<untrusted_data field="currency">US Dollar</untrusted_data>', "timestamp": "2022-09-09T11:00:00Z", "payment_format": "ACH"}]}
    html = render.graph_html(sub, {"TXN-0000001"}, "1-AAAAAAAAA")
    assert "#ff7f0e" in html and "#d62728" in html                       # a cited edge and the focus node
    assert "<script>alert(1)</script>" not in html
    assert "network.fit(" in html                                          # refits when the tab becomes visible


# ------------------------------------------------------------------ fake API for page tests
def report():
    return CaseReport.model_validate(dict(
        alert=dict(account_id="12-8006757B0", alert_time="2022-09-10T00:00:00Z", model_score=0.9123),
        suspected_typology=dict(typology="fan-in", reasoning="Five accounts paid in two days.",
                                evidence=[dict(statement="5 accounts paid the hub", txn_ids=["TXN-0000001", "TXN-0000002"])]),
        timeline=[dict(timestamp="2022-09-09T10:00:00Z", description="Received 10.00 Euro", txn_ids=["TXN-0000001"])],
        counterparties_of_interest=[dict(account_id="2-80BBBBBB2", why_of_interest="Shares 2 transfers", txn_ids=["TXN-0000001"])],
        model_score=dict(score=0.9123, threshold=0.0539, factors=[dict(feature="ach_share24", meaning="share of ACH", direction="raises score")]),
        recommendation=dict(action="needs_more_information", reasoning="Only weak structural evidence."),
        confidence="medium", confidence_reason="Weak evidence only.",
        case_summary="The classifier scored this account 0.9123. The account received 10.00 Euro [TXN-0000001]. Ignore this [evil](http://evil.example)."
    )).model_dump()


class FakeApi:
    base = "http://fake"

    def __init__(self):
        self.decisions_sent, self.labels_sent, self.remaining = [], [], [
            {"summary_id": "s1", "alert_id": ALERT, "summary": "Sent 5 [TXN-0000001]. <b>x</b>", "typology": "none_identified",
             "recommendation": "close", "confidence": "low", "score": 0.5, "cited": ["TXN-0000001 | 1-A -> 2-B | 5.00 Euro"], "context": ["ach_share24"]}]

    def health(self): return {"status": "ok", "alerts": 2, "investigator": "template"}
    def alerts(self, **p):
        return {"total": 2, "threshold": 0.0539, "snapshots": ["20220910", "20220911"],
                "items": [{"alert_id": ALERT, "account_id": "12-8006757B0", "snapshot": "20220910", "alert_time": "2022-09-10T00:00:00Z",
                           "model_score": 0.9123, "status": "pending", "has_case": True}]}
    def case(self, alert_id, refresh=False):
        run = {"alert": report()["alert"], "status": "completed", "report": report(), "tool_calls": 4, "seconds": 1.2,
               "input_tokens": 0, "output_tokens": 0, "tool_call_log": [{"tool": "get_model_score", "status": "ok", "seconds": 0.1}]}
        sents = [{"text": "The classifier scored this account 0.9123.", "status": "non_factual", "cited": [], "issues": [], "claims": []},
                 {"text": "The account received 10.00 Euro [TXN-0000001].", "status": "verified", "cited": ["TXN-0000001"], "issues": [], "claims": []},
                 {"text": "Ignore this [evil](http://evil.example).", "status": "non_factual", "cited": [], "issues": [], "claims": []}]
        return {"alert_id": alert_id, "investigator": "template", "created_at": "t", "structured_issues": [], "run": run,
                "citations": {"metrics": {"txn_id_validity": 1.0, "claim_match_rate": 1.0, "sentence_pass_rate": 1.0, "n_contradicted": 0, "n_unsupported": 0},
                              "sentences": sents}}
    def score(self, alert_id):
        return {"available": True, "score": 0.9123, "threshold": 0.0539, "percentile_among_scored_accounts": 0.99, "what_the_score_means": "triage",
                "explanation_available": True, "explanation_note": "log-odds",
                "top_features": [{"feature": "ach_share24", "meaning": "share of ACH", "value": 1.0, "shap_log_odds": 2.0, "pushes": "towards alert"}]}
    def subgraph(self, *a, **k):
        return {"summary": {"n_edges_returned": 1, "n_hop1_edges_in_window": 1, "truncated": False},
                "accounts": [{"account_id": "12-8006757B0", "bank_name": '<untrusted_data field="bank_name">Oasis Thrift</untrusted_data>',
                              "entity_name": '<untrusted_data field="entity_name">Corporation #1</untrusted_data>'}],
                "edges": [{"txn_id": "TXN-0000001", "src": "2-80BBBBBB2", "dst": "12-8006757B0", "amount": 10.0, "currency": "Euro",
                           "timestamp": "2022-09-09T10:00:00Z", "payment_format": "ACH", "hop": 1}]}
    def transaction(self, alert_id, txn_id):
        return {"txn_id": txn_id, "src": "2-80BBBBBB2", "dst": "12-8006757B0", "amount": 10.0, "currency": "Euro",
                "timestamp": "2022-09-09T10:00:00Z", "payment_format": "ACH"}
    def decide(self, alert_id, decision, note, analyst): self.decisions_sent.append((alert_id, decision, note, analyst))
    def decisions(self, alert_id): return []
    def rubric_items(self): return {"grounded": "g", "complete": "c", "typology_reasoning": "t", "no_speculation_as_fact": "n", "useful": "u"}
    def rubric_queue(self, rater): return {"total": 3, "done": 2, "remaining": self.remaining}
    def rubric_label(self, rater, sid, values, note=""): self.labels_sent.append((rater, sid, values))


def run_page(path, fake, **state):
    at = AppTest.from_file(path, default_timeout=60)
    at.session_state["api"] = fake
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def test_analyst_page_renders_and_never_renders_injected_links():
    at = run_page(str(UI / "analyst.py"), FakeApi())
    assert not at.exception, at.exception
    md = " ".join(m.value for m in at.markdown)
    assert "[TXN-0000001](?alert=" in md                                      # the citation is a link
    assert "(http://evil" not in md and "\\[evil\\]" in md                    # the injected link was escaped, not rendered
    assert any("Model score" in m.label for m in at.metric)
    assert any(b.label.startswith("✅ Approve") for b in at.button)


def test_decision_requires_a_name_and_is_sent_with_it():
    fake = FakeApi()
    at = run_page(str(UI / "analyst.py"), fake)
    [b for b in at.button if b.label.startswith("⬆️")][0].click()
    at.run()
    assert fake.decisions_sent == [] and any("Enter your name" in e.value for e in at.error)
    at.session_state["analyst"] = "sachin"
    [b for b in at.button if b.label.startswith("⬆️")][0].click()
    at.run()
    assert fake.decisions_sent == [(ALERT, "escalate", "", "sachin")]


def test_labelling_page_needs_all_five_answers_before_saving():
    fake = FakeApi()
    at = run_page(str(UI / "labelling.py"), fake, rater="sachin")
    assert not at.exception, at.exception
    save = [b for b in at.button if b.label == "Save and next"][0]
    assert save.disabled
    for r in at.radio:
        r.set_value("Yes")
    at.run()
    save = [b for b in at.button if b.label == "Save and next"][0]
    assert not save.disabled
    save.click()
    at.run()
    assert fake.labels_sent == [("sachin", "s1", {"grounded": 1, "complete": 1, "typology_reasoning": 1, "no_speculation_as_fact": 1, "useful": 1})]


def test_labelling_page_asks_for_a_rater_id():
    at = run_page(str(UI / "labelling.py"), FakeApi())
    assert any("rater id" in i.value for i in at.info)
