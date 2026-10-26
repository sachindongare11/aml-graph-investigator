"""Graph Data Science features, rebuilt from scratch at every snapshot.

The projection Cypher is the only place edges enter GDS, and it filters on `t.ts_epoch < $cutoff`.
After projecting, the node and relationship counts are compared with an independent count from the
edge table; a mismatch raises, so a projection that saw extra edges cannot go unnoticed.

Features (all as of the cutoff):
  g_wcc_size           size of the weakly connected component
  g_comm_size          size of the Louvain community (undirected, weighted by transfer count)
  g_pagerank           PageRank on the directed graph
  g_deg_in/out         distinct counterparties
  g_comm_known_others  other community members with a laundering transaction at least LABEL_LAG_H old
  g_comm_known_share   that count divided by community size ('laundering-free history' is one minus this)
  emb_0..emb_31        FastRP embedding of the undirected graph
Accounts with no non-self edge before the cutoff get the defaults in DEFAULTS.
"""
from __future__ import annotations

import uuid
from typing import Callable

import numpy as np
import pandas as pd

from aml.splits import LABEL_LAG_H

EMB_DIM = 32
EMB_COLS = [f"emb_{i}" for i in range(EMB_DIM)]
GRAPH_SCALARS = ["g_wcc_size", "g_comm_size", "g_pagerank", "g_deg_in", "g_deg_out",
                 "g_comm_known_others", "g_comm_known_share"]
LABEL_DERIVED = ["g_comm_known_others", "g_comm_known_share"]
DEFAULTS = {"g_wcc_size": 1, "g_comm_size": 1, "g_pagerank": 0.15, "g_deg_in": 0, "g_deg_out": 0,
            "g_comm_known_others": 0, "g_comm_known_share": 0.0, **{c: 0.0 for c in EMB_COLS}}

_PROJECT = """
MATCH (s:Account)-[t:TRANSFER]->(d:Account)
WHERE t.ts_epoch < $cutoff AND s <> d
WITH s, d, count(t) AS w
RETURN gds.graph.project($graph, s, d, {relationshipType: 'TRANSFER', relationshipProperties: {w: toFloat(w)}}@CONFIG) AS g
"""
PROJECT_DIRECTED = _PROJECT.replace("@CONFIG", "")
PROJECT_UNDIRECTED = _PROJECT.replace("@CONFIG", ", {undirectedRelationshipTypes: ['*']}")

_STREAMS = {
    "wcc": "CALL gds.wcc.stream($g) YIELD nodeId, componentId "
           "RETURN gds.util.asNode(nodeId).id AS id, componentId AS v",
    "louvain": "CALL gds.louvain.stream($g, {relationshipWeightProperty: 'w', concurrency: 1, maxLevels: 10}) "
               "YIELD nodeId, communityId RETURN gds.util.asNode(nodeId).id AS id, communityId AS v",
    "pagerank": "CALL gds.pageRank.stream($g, {maxIterations: 20, dampingFactor: 0.85}) "
                "YIELD nodeId, score RETURN gds.util.asNode(nodeId).id AS id, score AS v",
    "deg_out": "CALL gds.degree.stream($g, {orientation: 'NATURAL'}) YIELD nodeId, score "
               "RETURN gds.util.asNode(nodeId).id AS id, score AS v",
    "deg_in": "CALL gds.degree.stream($g, {orientation: 'REVERSE'}) YIELD nodeId, score "
              "RETURN gds.util.asNode(nodeId).id AS id, score AS v",
    "fastrp": f"CALL gds.fastRP.stream($g, {{embeddingDimension: {EMB_DIM}, randomSeed: 42, concurrency: 1}}) "
              "YIELD nodeId, embedding RETURN gds.util.asNode(nodeId).id AS id, embedding AS v",
}


def known_launderer_ids(tx: pd.DataFrame, cutoff: int) -> set[str]:
    """Accounts with a laundering transaction old enough to be confirmed by the cutoff.

    `tx` needs ts_epoch, from_id, to_id, is_laundering. Only rows with ts < cutoff - LABEL_LAG_H are read.
    """
    old = tx[(tx["ts_epoch"] < cutoff - LABEL_LAG_H * 3600) & (tx["is_laundering"] == 1)]
    return set(old["from_id"]) | set(old["to_id"])


def expected_projection_size(edges: pd.DataFrame, cutoff: int) -> tuple[int, int]:
    """(nodes, directed distinct pairs) an honest projection must have. `edges` has string from_id/to_id."""
    e = edges[(edges["ts_epoch"] < cutoff) & (edges["from_id"] != edges["to_id"])]
    pairs = e[["from_id", "to_id"]].drop_duplicates()
    nodes = pd.concat([pairs["from_id"], pairs["to_id"]]).nunique()
    return int(nodes), int(len(pairs))


def compute_graph_features(session_factory: Callable, cutoff: int, known_ids: set[str],
                           expected: tuple[int, int] | None = None, with_embeddings: bool = True) -> pd.DataFrame:
    """Build projections from edges before `cutoff`, run the algorithms, return a frame indexed by account id."""
    gname = f"snap_{cutoff}_{uuid.uuid4().hex[:8]}"
    gdir, gund = gname + "_d", gname + "_u"
    with session_factory() as s:
        try:
            d = s.run(PROJECT_DIRECTED, graph=gdir, cutoff=cutoff).single()["g"]
            u = s.run(PROJECT_UNDIRECTED, graph=gund, cutoff=cutoff).single()["g"]
            if expected is not None:
                n_nodes, n_pairs = expected
                if (d["nodeCount"], d["relationshipCount"]) != (n_nodes, n_pairs):
                    raise AssertionError(f"directed projection has {d['nodeCount']} nodes / {d['relationshipCount']} rels, "
                                         f"expected {n_nodes} / {n_pairs}: edges outside the cutoff may have leaked in")
                if (u["nodeCount"], u["relationshipCount"]) != (n_nodes, 2 * n_pairs):
                    raise AssertionError("undirected projection size mismatch")

            def stream(key, g):
                return pd.DataFrame(s.run(_STREAMS[key], g=g).data()).set_index("id")["v"]

            wcc, lou = stream("wcc", gund), stream("louvain", gund)
            cols = {
                "g_wcc_size": wcc.map(wcc.value_counts()),
                "g_comm_size": lou.map(lou.value_counts()),
                "g_pagerank": stream("pagerank", gdir),
                "g_deg_in": stream("deg_in", gdir), "g_deg_out": stream("deg_out", gdir),
            }
            known = lou.index.isin(known_ids)
            comm_known = pd.Series(known.astype(int), index=lou.index).groupby(lou).transform("sum")
            others = comm_known - known.astype(int)
            cols["g_comm_known_others"] = others
            cols["g_comm_known_share"] = others / cols["g_comm_size"]
            df = pd.DataFrame(cols)
            if with_embeddings:
                emb = stream("fastrp", gund)
                df[EMB_COLS] = pd.DataFrame(emb.tolist(), index=emb.index, columns=EMB_COLS).reindex(df.index)
            return df
        finally:
            for g in (gdir, gund):
                s.run("CALL gds.graph.drop($g, false) YIELD graphName RETURN graphName", g=g).consume()


def fill_defaults(df: pd.DataFrame, ids: pd.Index) -> pd.DataFrame:
    out = df.reindex(ids)
    for c, v in DEFAULTS.items():
        if c in out:
            out[c] = out[c].fillna(v)
    return out
