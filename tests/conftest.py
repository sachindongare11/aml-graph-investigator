import os
import pytest

from aml.graph.db import driver_for, session_for


def neo4j_available() -> bool:
    try:
        with session_for("reader") as s:
            s.run("RETURN 1").consume()
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def toy_db():
    """Loads the handcrafted graph into the scratch database `amltest` (as pipeline_user)."""
    if not neo4j_available():
        pytest.skip("Neo4j not reachable or credentials unset")
    from toygraph import build
    g = build()
    drv = driver_for("pipeline")
    with drv.session(database="amltest") as s:
        s.run("MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS").consume()
        s.run("CREATE CONSTRAINT account_id IF NOT EXISTS FOR (a:Account) REQUIRE a.id IS UNIQUE").consume()
        s.run("CREATE CONSTRAINT transfer_txn_id IF NOT EXISTS FOR ()-[t:TRANSFER]-() REQUIRE t.txn_id IS UNIQUE").consume()
        s.run("CREATE RANGE INDEX transfer_ts_epoch IF NOT EXISTS FOR ()-[t:TRANSFER]-() ON (t.ts_epoch)").consume()
        s.run("""UNWIND $edges AS e
                 MERGE (a:Account {id: e.s}) MERGE (b:Account {id: e.d})
                 CREATE (a)-[:TRANSFER {txn_id: e.id, ts_epoch: e.ts, timestamp: datetime({epochSeconds: e.ts}),
                                        amount: e.amt, currency: 'US Dollar', payment_format: 'ACH'}]->(b)""",
              edges=g.edges).consume()
    drv.close()
    return g
