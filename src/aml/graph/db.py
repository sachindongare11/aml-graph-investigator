"""Neo4j connection helpers. Credentials come from the environment, never from code."""
from __future__ import annotations

import os
from contextlib import contextmanager

from neo4j import GraphDatabase, READ_ACCESS, WRITE_ACCESS

URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

_USERS = {
    "admin": ("neo4j", "NEO4J_ADMIN_PASSWORD"),
    "pipeline": ("pipeline_user", "PIPELINE_USER_PASSWORD"),
    "reader": ("agent_reader", "AGENT_READER_PASSWORD"),
}


def driver_for(who: str):
    user, env = _USERS[who]
    pw = os.environ.get(env)
    if not pw:
        raise RuntimeError(f"{env} is not set")
    return GraphDatabase.driver(URI, auth=(user, pw))


@contextmanager
def session_for(who: str, database: str | None = None, read_only: bool | None = None):
    """read_only defaults to True for the reader. This is a second layer on top of the database role."""
    drv = driver_for(who)
    mode = READ_ACCESS if (read_only if read_only is not None else who == "reader") else WRITE_ACCESS
    try:
        with drv.session(database=database or DATABASE, default_access_mode=mode) as s:
            yield s
    finally:
        drv.close()
