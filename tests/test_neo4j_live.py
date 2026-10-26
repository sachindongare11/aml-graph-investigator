"""Needs the Neo4j container from `make up load users indexes`. Skipped when it is unreachable."""
import os
from pathlib import Path

import pandas as pd
import pytest
from neo4j.exceptions import Neo4jError

from aml.graph.db import session_for

pytestmark = pytest.mark.neo4j


def _available():
    try:
        with session_for("reader") as s:
            s.run("RETURN 1").consume()
        return True
    except Exception:
        return False


if not _available():
    pytest.skip("Neo4j not reachable or credentials unset", allow_module_level=True)

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def test_counts_match_source():
    meta = pd.read_json(PROCESSED / "meta.json", typ="series")
    with session_for("reader") as s:
        n = s.run("MATCH (a:Account) RETURN count(a) AS n").single()["n"]
        m = s.run("MATCH ()-[t:TRANSFER]->() RETURN count(t) AS n").single()["n"]
    assert n == meta["n_accounts"] and m == meta["n_txn"]


def test_random_transactions_match_parquet():
    tx = pd.read_parquet(PROCESSED / "transactions.parquet").sample(200, random_state=0)
    with session_for("reader") as s:
        rows = s.run("""UNWIND $ids AS id MATCH (a)-[t:TRANSFER {txn_id: id}]->(b)
                        RETURN t.txn_id AS id, a.id AS src, b.id AS dst, t.amount AS amount, t.currency AS cur,
                               t.payment_format AS fmt, t.ts_epoch AS ts, toString(t.timestamp) AS tstr""",
                     ids=tx["txn_id"].tolist()).data()
    got = {r["id"]: r for r in rows}
    assert len(got) == 200
    for r in tx.itertuples():
        g = got[r.txn_id]
        assert (g["src"], g["dst"], g["cur"], g["fmt"], g["ts"]) == (r.from_id, r.to_id, r.payment_currency, r.payment_format, r.ts_epoch)
        assert g["amount"] == pytest.approx(r.amount_paid)
        assert g["tstr"].startswith(r.ts.strftime("%Y-%m-%dT%H:%M"))


def test_no_ground_truth_in_graph():
    with session_for("pipeline") as s:
        rel_keys = {r["k"] for r in s.run("CALL db.propertyKeys() YIELD propertyKey AS k")}
    assert not ({"is_laundering", "label", "typology", "attempt_id"} & rel_keys)


def test_indexes_online():
    with session_for("pipeline") as s:
        names = {r["name"]: r["state"] for r in s.run("SHOW INDEXES YIELD name, state")}
    for n in ("account_id", "transfer_txn_id", "transfer_timestamp"):
        assert names[n] == "ONLINE"


WRITE_ATTEMPTS = [
    "CREATE (:Evil {x: 1})",
    "MATCH (a:Account) WITH a LIMIT 1 SET a.hacked = true",
    "MATCH ()-[t:TRANSFER]->() WITH t LIMIT 1 SET t.amount = 0",
    "MATCH (a:Account) WITH a LIMIT 1 DETACH DELETE a",
    "CREATE INDEX evil FOR (a:Account) ON (a.hacked)",
    "CALL gds.version()",
    "CALL gds.graph.list()",
]
METADATA_PROBES = ["CALL db.labels()", "CALL db.schema.visualization()", "CALL dbms.components()",
                   "CALL dbms.listConnections()", "CALL dbms.showCurrentUser()"]


@pytest.mark.parametrize("stmt", METADATA_PROBES)
def test_agent_reader_cannot_call_any_procedure(stmt):
    with session_for("reader", read_only=False) as s:
        with pytest.raises(Neo4jError):
            s.run(stmt).consume()



@pytest.mark.parametrize("stmt", WRITE_ATTEMPTS)
@pytest.mark.parametrize("read_only_session", [True, False])
def test_agent_reader_cannot_write_even_without_read_session(stmt, read_only_session):
    """The database role must hold on its own, so the second parametrisation opens a WRITE-mode session."""
    with session_for("reader", read_only=read_only_session) as s:
        with pytest.raises(Neo4jError):
            s.run(stmt).consume()


@pytest.mark.parametrize("stmt", ["SHOW USERS", "CREATE USER x SET PASSWORD 'abcdefghijk1'", "SHOW ROLES"])
def test_agent_reader_cannot_administer(stmt):
    with session_for("reader", database="system", read_only=False) as s:
        with pytest.raises(Neo4jError):
            s.run(stmt).consume()


def test_pipeline_user_can_run_gds_but_not_admin():
    with session_for("pipeline") as s:
        assert s.run("RETURN gds.version() AS v").single()["v"].startswith("2.")
    with session_for("pipeline", database="system", read_only=False) as s:
        with pytest.raises(Neo4jError):
            s.run("SHOW USERS").consume()
