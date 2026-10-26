"""Create roles/users (as the admin) or constraints/indexes (as pipeline_user).

  python -I scripts/setup_db.py users     # needs NEO4J_ADMIN_PASSWORD, PIPELINE_USER_PASSWORD, AGENT_READER_PASSWORD
  python -I scripts/setup_db.py indexes
"""
import sys
from aml.graph.db import driver_for, DATABASE

DB = DATABASE  # database names cannot be parameterised in admin commands; validated below
assert DB.isidentifier(), "unexpected database name"
TEST_DB = "amltest"   # scratch database for handcrafted typology graphs; same roles, no real data
LEAK_DB = "amlleak"   # scratch database for the leakage tests
MCP_DB = "amlmcp"     # scratch database for the MCP tool tests (includes hostile text fields)
DATABASES = [DB, TEST_DB, LEAK_DB, MCP_DB]


def _role_statements(db: str) -> list[str]:
    return [
        # pipeline_writer: loads data, builds indexes, runs GDS and writes features.
        f"GRANT ACCESS ON DATABASE {db} TO pipeline_writer",
        f"GRANT MATCH {{*}} ON GRAPH {db} TO pipeline_writer",
        f"GRANT WRITE ON GRAPH {db} TO pipeline_writer",
        f"GRANT NAME MANAGEMENT ON DATABASE {db} TO pipeline_writer",
        f"GRANT INDEX MANAGEMENT ON DATABASE {db} TO pipeline_writer",
        f"GRANT CONSTRAINT MANAGEMENT ON DATABASE {db} TO pipeline_writer",
        # agent_read: can read nodes/relationships and nothing else. Explicit DENYs beat any later GRANT.
        f"GRANT ACCESS ON DATABASE {db} TO agent_read",
        f"GRANT MATCH {{*}} ON GRAPH {db} TO agent_read",
        f"DENY WRITE ON GRAPH {db} TO agent_read",
        f"DENY NAME MANAGEMENT ON DATABASE {db} TO agent_read",
        f"DENY INDEX MANAGEMENT ON DATABASE {db} TO agent_read",
        f"DENY CONSTRAINT MANAGEMENT ON DATABASE {db} TO agent_read",
    ]


ROLE_STATEMENTS = [
    "CREATE ROLE pipeline_writer IF NOT EXISTS",
    "GRANT EXECUTE PROCEDURE gds.* ON DBMS TO pipeline_writer",
    "GRANT EXECUTE FUNCTION gds.* ON DBMS TO pipeline_writer",
    "GRANT EXECUTE BOOSTED PROCEDURE gds.* ON DBMS TO pipeline_writer",
    "CREATE ROLE agent_read IF NOT EXISTS",
    # The MCP server only runs MATCH queries, so it needs no procedures at all (blocks db.*, dbms.*, gds.*).
    "DENY EXECUTE PROCEDURE * ON DBMS TO agent_read",
    "DENY EXECUTE BOOSTED PROCEDURE * ON DBMS TO agent_read",
    "DENY EXECUTE FUNCTION gds.* ON DBMS TO agent_read",
    *[st for d in DATABASES for st in _role_statements(d)],
]


def users():
    import os
    drv = driver_for("admin")
    with drv.session(database="system") as s:
        for d in (TEST_DB, LEAK_DB, MCP_DB):
            s.run(f"CREATE DATABASE {d} IF NOT EXISTS WAIT").consume()
        for stmt in ROLE_STATEMENTS:
            s.run(stmt).consume()
        for user, env, role in (("pipeline_user", "PIPELINE_USER_PASSWORD", "pipeline_writer"),
                                ("agent_reader", "AGENT_READER_PASSWORD", "agent_read")):
            pw = os.environ[env]
            s.run(f"CREATE USER {user} IF NOT EXISTS SET PASSWORD $pw CHANGE NOT REQUIRED", pw=pw).consume()
            s.run(f"GRANT ROLE {role} TO {user}").consume()
        for r in s.run("SHOW USERS YIELD user, roles RETURN user, roles"):
            print(r["user"], r["roles"])
    drv.close()


INDEX_STATEMENTS = [
    "CREATE CONSTRAINT account_id IF NOT EXISTS FOR (a:Account) REQUIRE a.id IS UNIQUE",
    "CREATE CONSTRAINT transfer_txn_id IF NOT EXISTS FOR ()-[t:TRANSFER]-() REQUIRE t.txn_id IS UNIQUE",
    "CREATE RANGE INDEX transfer_timestamp IF NOT EXISTS FOR ()-[t:TRANSFER]-() ON (t.timestamp)",
    "CREATE RANGE INDEX transfer_ts_epoch IF NOT EXISTS FOR ()-[t:TRANSFER]-() ON (t.ts_epoch)",
]


def indexes():
    drv = driver_for("pipeline")
    with drv.session(database=DB) as s:
        for stmt in INDEX_STATEMENTS:
            s.run(stmt).consume()
        s.run("CALL db.awaitIndexes(1800)").consume()
        for r in s.run("SHOW INDEXES YIELD name, type, state, populationPercent RETURN *"):
            print(dict(r))
    drv.close()


if __name__ == "__main__":
    {"users": users, "indexes": indexes}[sys.argv[1]]()
