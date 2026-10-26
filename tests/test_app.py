"""Investigator rules, case service, API, store, rubric and kappa. Neo4j-backed tests use the `amlmcp` scratch graph."""
import json
import os

import pytest
from fastapi.testclient import TestClient

from aml.app.api import create_app
from aml.app.service import AppConfig, CaseService
from aml.app.store import Store
from aml.evaluation import rubric
from aml.investigator import template as T
from test_mcp_tools import artifacts, graph, T0, DAY   # noqa: F401  (fixtures)


# ------------------------------------------------------------------ investigator rules (no database)
def m(size):
    return {"size": size, "txn_ids": ["TXN-0000001"], "accounts": ["1-A"]}


@pytest.mark.parametrize("matches,expected", [
    ({}, (None, "none")),
    ({"scatter_gather": m(5)}, ("scatter_gather", "strong")),
    ({"scatter_gather": m(4)}, ("scatter_gather", "weak")),
    ({"gather_scatter": m(8)}, ("gather_scatter", "strong")),
    ({"gather_scatter": m(6)}, ("gather_scatter", "weak")),
    ({"cycle": m(4)}, ("cycle", "strong")),
    ({"cycle": m(3)}, ("cycle", "weak")),
    ({"cycle": m(2)}, (None, "none")),                                   # 2-account round trips are common and ignored
    ({"fan_in": m(11)}, ("fan_in", "weak")),
    ({"fan_in": m(10)}, (None, "none")),
    ({"fan_out": m(16)}, ("fan_out", "weak")),
    ({"fan_in": m(30), "cycle": m(4)}, ("cycle", "strong")),             # strong beats a bigger weak match
    ({"scatter_gather": m(5), "cycle": m(5)}, ("scatter_gather", "strong")),
])
def test_typology_classification_rules(matches, expected):
    assert T.classify(matches) == expected


@pytest.mark.parametrize("strength,score,expected", [
    ("strong", 0.1, ("escalate", "high")), ("weak", 0.99, ("needs_more_information", "medium")),
    ("none", 0.1, ("close", "low")), ("none", 0.2499, ("close", "low")),
    ("none", 0.25, ("needs_more_information", "low")), ("none", 0.99, ("needs_more_information", "low")),
])
def test_recommendation_rules(strength, score, expected):
    assert T.recommend(strength, score) == expected


def test_amount_formatting_keeps_small_bitcoin_amounts_exact():
    assert T.fmt_amount(2848.96) == "2,848.96" and T.fmt_amount(0.00012345) == "0.00012345" and T.fmt_amount(5000.0) == "5,000.00"


# ------------------------------------------------------------------ service and API on the scratch graph
@pytest.fixture
def svc(graph, artifacts, tmp_path):
    cfg = AppConfig(uri="bolt://localhost:7687", database="amlmcp", reader_password=os.environ["AGENT_READER_PASSWORD"],
                    artifacts=artifacts, db_path=tmp_path / "app.db", audit_path=None, investigator="template")
    s = CaseService(cfg)
    yield s
    s.close()


@pytest.fixture
def client(svc, tmp_path):
    return TestClient(create_app(svc, rubric_sample=tmp_path / "rubric.json"))


A1 = "20220905:1-CTR"


def test_queue_is_sorted_filtered_and_paginated(client):
    r = client.get("/alerts").json()
    scores = [i["model_score"] for i in r["items"]]
    assert scores == sorted(scores, reverse=True) and r["threshold"] == 0.05 and r["total"] == len(client.get("/alerts?limit=200").json()["items"])
    assert {i["snapshot"] for i in client.get("/alerts?snapshot=20220908").json()["items"]} == {"20220908"}
    assert all(i["model_score"] >= 0.9 for i in client.get("/alerts?min_score=0.9").json()["items"])
    page1, page2 = client.get("/alerts?limit=5").json()["items"], client.get("/alerts?limit=5&offset=5").json()["items"]
    assert not {i["alert_id"] for i in page1} & {i["alert_id"] for i in page2}


@pytest.mark.parametrize("path,code", [("/alerts/nope", 422), ("/alerts/20220905:1-NOPE", 404), ("/alerts/20220905:1-CTR/transactions/TXN-1", 422),
                                       ("/alerts?limit=0", 422), ("/alerts?limit=1000", 422), ("/alerts?snapshot=abc", 422),
                                       ("/alerts?min_score=2", 422), ("/alerts?status=maybe", 422),
                                       (f"/alerts/{A1}/subgraph?hops=3", 422), (f"/alerts/{A1}/subgraph?max_edges=500", 422)])
def test_bad_requests_are_rejected(client, path, code):
    assert client.get(path).status_code == code


def test_case_is_built_once_cached_and_checked(client):
    c1 = client.get(f"/alerts/{A1}/case").json()
    assert c1["run"]["status"] == "completed" and c1["investigator"] == "template"
    rep = c1["run"]["report"]
    assert rep["alert"]["account_id"] == "1-CTR" and rep["recommendation"]["action"] in ("escalate", "close", "needs_more_information")
    assert c1["citations"]["metrics"]["n_contradicted"] == 0 and c1["structured_issues"] == []
    assert client.get(f"/alerts/{A1}/case").json()["created_at"] == c1["created_at"]          # served from the cache
    assert client.get(f"/alerts/{A1}/case?refresh=true").status_code == 200
    assert client.get("/alerts").json()["items"][0]["has_case"] in (True, False)


def test_case_never_uses_data_after_the_alert_time(client, graph):
    horizon = "2022-09-05T00:00:00Z"
    c = client.get(f"/alerts/{A1}/case").json()
    assert all(t["timestamp"] < horizon for t in c["run"]["report"]["timeline"])
    assert "No transfers involving the account" in c["run"]["report"]["case_summary"]      # nothing in the last 24 hours before Sep 5
    sub = client.get(f"/alerts/{A1}/subgraph?hours=200").json()
    assert sub["edges"] and all(e["timestamp"] < horizon for e in sub["edges"])
    assert graph["late"] not in {e["txn_id"] for e in sub["edges"]}
    # a later alert for the same account does see the later transfers
    later = client.get("/alerts/20220908:1-CTR/case").json()["run"]["report"]
    seen = {t for ev in later["timeline"] for t in ev["txn_ids"]}
    assert seen & {graph["late"], graph["late_in"]}


def test_transaction_lookup_respects_the_alert_time(client, graph):
    ok = client.get(f"/alerts/{A1}/transactions/{graph['out0']}")
    assert ok.status_code == 200 and ok.json()["src"] == "1-CTR"
    assert client.get(f"/alerts/{A1}/transactions/{graph['late']}").status_code == 404          # dated after the alert


def test_decisions_are_recorded_with_the_system_recommendation(client):
    client.get(f"/alerts/{A1}/case")
    r = client.post(f"/alerts/{A1}/decision", json={"decision": "escalate", "note": "looks odd", "analyst": "sachin"})
    assert r.status_code == 200 and r.json()["system_recommendation"] is not None
    client.post(f"/alerts/{A1}/decision", json={"decision": "reject", "note": "", "analyst": "sachin"})
    hist = client.get(f"/alerts/{A1}/decisions").json()
    assert [h["decision"] for h in hist] == ["escalate", "reject"]
    st = {i["alert_id"]: i["status"] for i in client.get("/alerts?limit=200").json()["items"]}
    assert st[A1] == "rejected"                                                                   # the latest decision wins
    assert [i["alert_id"] for i in client.get("/alerts?status=rejected").json()["items"]] == [A1]


@pytest.mark.parametrize("body", [{"decision": "delete", "note": "", "analyst": "a"}, {"decision": "approve", "analyst": ""},
                                  {"decision": "approve", "note": "x" * 2001, "analyst": "a"}, {"decision": "approve", "note": "", "analyst": "a; DROP"},
                                  {"decision": "approve", "note": "", "analyst": "a", "extra": 1}])
def test_invalid_decisions_are_rejected(client, body):
    assert client.post(f"/alerts/{A1}/decision", json=body).status_code == 422


def test_no_ground_truth_leaves_the_api(client):
    texts = [client.get("/alerts?limit=50").text, client.get(f"/alerts/{A1}").text, client.get(f"/alerts/{A1}/case").text,
             client.get(f"/alerts/{A1}/score").text, client.get(f"/alerts/{A1}/subgraph").text]
    for t in texts:
        for k in ('"is_laundering"', '"label"', '"y"', '"true_typology"', '"attempt_id"'):
            assert k not in t


def test_hostile_database_text_stays_wrapped_in_api_responses(client):
    sub = client.get(f"/alerts/{A1}/subgraph?hours=200").json()
    for card in sub["accounts"]:
        for k in ("bank_name", "entity_name", "entity_id", "bank_id"):
            assert card[k] is None or card[k].startswith("<untrusted_data")


# ------------------------------------------------------------------ rubric endpoints
def test_rubric_queue_and_labels(client, tmp_path):
    assert client.get("/rubric/queue?rater=sachin").json()["total"] == 0
    (tmp_path / "rubric.json").write_text(json.dumps([{"summary_id": f"s{i}", "summary": "x"} for i in range(3)]))
    assert client.get("/rubric/queue?rater=sachin").json()["done"] == 0
    full = {k: 1 for k in rubric.ITEMS}
    assert client.post("/rubric/labels", json={"rater": "sachin", "summary_id": "s0", "values": full}).status_code == 200
    q = client.get("/rubric/queue?rater=sachin").json()
    assert q["done"] == 1 and [s["summary_id"] for s in q["remaining"]] == ["s1", "s2"]
    assert client.get("/rubric/queue?rater=someone_else").json()["done"] == 0
    real_id = "1292-80AE68D00@2022-09-11"                         # the format the evaluation produces
    assert client.post("/rubric/labels", json={"rater": "sachin", "summary_id": real_id, "values": full}).status_code == 200
    for bad_id in ("x y", "a;b", "../x", "<script>"):
        assert client.post("/rubric/labels", json={"rater": "sachin", "summary_id": bad_id, "values": full}).status_code == 422
    for bad in ({k: 1 for k in rubric.ITEMS[:-1]}, {**full, "extra": 1}, {**full, "useful": 2}):
        assert client.post("/rubric/labels", json={"rater": "sachin", "summary_id": "s1", "values": bad}).status_code == 422


# ------------------------------------------------------------------ store
def test_store_round_trips_and_upserts_labels():
    s = Store(":memory:")
    s.put_case("a:1-X", "template", {"k": 1}, {"m": 2}, ["issue"])
    assert s.get_case("a:1-X")["run"] == {"k": 1} and s.get_case("zzz") is None
    s.put_labels("r", "s1", {"grounded": 1, "useful": 0})
    s.put_labels("r", "s1", {"grounded": 0})
    assert {l["item"]: l["value"] for l in s.labels("r")} == {"grounded": 0, "useful": 0}
    with pytest.raises(Exception):
        s.put_labels("r", "s1", {"grounded": 5})


# ------------------------------------------------------------------ kappa and the judge gate
def test_cohen_kappa_known_values():
    assert rubric.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert rubric.cohen_kappa([1, 1, 0, 0, 1, 0, 1, 0], [1, 0, 0, 0, 1, 0, 1, 1]) == pytest.approx(0.5)
    assert rubric.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)
    assert rubric.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == pytest.approx(-1.0)
    assert rubric.cohen_kappa([1, 1, 1], [1, 1, 1]) is None and rubric.cohen_kappa([], []) is None
    with pytest.raises(ValueError):
        rubric.cohen_kappa([1], [1, 0])


def _labels(n, flip_every=None):
    h = {f"s{i}": {k: i % 2 for k in rubric.ITEMS} for i in range(n)}
    j = {s: {k: (v if not flip_every or int(s[1:]) % flip_every else 1 - v) for k, v in d.items()} for s, d in h.items()}
    return h, j


def test_judge_gate():
    ok = rubric.agreement(*_labels(40))
    assert ok["judge_acceptable"] and all(v["kappa"] == 1.0 for v in ok["per_item"].values())
    bad = rubric.agreement(*_labels(40, flip_every=2))
    assert not bad["judge_acceptable"] and "NOT used" in bad["verdict"]
    few = rubric.agreement(*_labels(10))
    assert not few["enough_labels"] and "not enough" in few["verdict"]
    assert rubric.KAPPA_THRESHOLD == 0.6
