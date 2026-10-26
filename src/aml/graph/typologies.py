"""Typology detection queries.

Every query is a fixed, parameterised Cypher string built at import time from the templates below.
Nothing here is built from caller input: callers supply values for named parameters only, after
validation by `TypologyParams`.

Shared parameters
  $ids            account ids to start from (always a list, so the unique index is always used)
  $scan_all       true for a global scan (cycles are then found once, from their earliest hop);
                  false when `ids` are specific anchors (any member of a cycle may be the anchor)
  $start, $end    epoch seconds; only edges with start <= ts_epoch < end are considered
  $window         maximum span of one pattern in seconds (inclusive)
  $min_degree     minimum number of distinct counterparties / intermediates
  $max_hub_edges  edges examined per hub; hubs above it are flagged `truncated`
  $max_txns       txn_ids returned per match
  $max_paths      two-hop paths examined per anchor (scatter-gather)
  $max_cycle_degree  cycles skip accounts with more outgoing edges than this (keeps the search tractable)
  $limit          maximum rows returned

Every query returns the same columns:
  typology, anchor, score, first_ts, last_ts, txn_ids, accounts, n_txns, truncated

Definitions (self-transfers are always excluded)
  fan_in          hub receives from >= min_degree distinct senders inside one window
  fan_out         hub sends to >= min_degree distinct receivers inside one window
  cycle           closed walk (accounts with more than $max_cycle_degree outgoing edges are skipped) of 2..6 distinct accounts; hops are in time order (as a rotation, so the
                  anchor can be any member); all hops within one window
  scatter_gather  origin A -> >= min_degree distinct intermediates B -> collector C. Each B is paid before it
                  forwards, and the whole structure fits in one window. Anchor may be A or C.
  gather_scatter  hub receives from >= min_degree distinct senders inside one window, then sends to
                  >= min_degree distinct receivers; the sending starts after the first receipt and
                  everything falls inside two windows.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from typing import Any

from neo4j import Query
from neo4j.exceptions import Neo4jError
from pydantic import BaseModel, Field, field_validator, model_validator

ACCOUNT_ID_RE = re.compile(r"^[0-9]{1,7}-[0-9A-Za-z]{1,12}$")
HOUR = 3600
DEFAULT_WINDOW_S = 96 * HOUR

class TypologyTimeout(RuntimeError):
    """The database stopped a query that ran past its time limit."""


TYPOLOGIES = ("fan_in", "fan_out", "cycle", "scatter_gather", "gather_scatter")


class TypologyParams(BaseModel):
    """Validated parameters. Datetimes are interpreted as UTC when naive."""
    anchors: list[str] | None = Field(default=None, max_length=500)
    start: datetime
    end: datetime
    window_hours: int = Field(default=96, ge=1, le=24 * 14)
    min_degree: int = Field(default=5, ge=2, le=100)
    max_hub_edges: int = Field(default=2000, ge=10, le=20000)
    max_txns: int = Field(default=50, ge=1, le=500)
    max_paths: int = Field(default=20000, ge=100, le=200000)
    max_cycle_degree: int = Field(default=200, ge=10, le=2000)
    limit: int = Field(default=100, ge=1, le=1_000_000)

    @field_validator("anchors")
    @classmethod
    def _anchors_ok(cls, v):
        if v is None:
            return v
        if not v:
            raise ValueError("anchors must be null or non-empty")
        for a in v:
            if not ACCOUNT_ID_RE.match(a):
                raise ValueError(f"bad account id format: {a!r}")
        return v

    @model_validator(mode="after")
    def _range_ok(self):
        s, e = _utc(self.start), _utc(self.end)
        if e <= s:
            raise ValueError("end must be after start")
        return self

    def cypher_params(self, ids: list[str], scan_all: bool) -> dict[str, Any]:
        return {
            "ids": ids,
            "scan_all": scan_all,
            "start": int(_utc(self.start).timestamp()),
            "end": int(_utc(self.end).timestamp()),
            "window": self.window_hours * HOUR,
            "min_degree": self.min_degree,
            "max_hub_edges": self.max_hub_edges,
            "max_txns": self.max_txns,
            "max_paths": self.max_paths,
            "max_cycle_degree": self.max_cycle_degree,
            "limit": self.limit,
        }


def _utc(d: datetime) -> datetime:
    return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc)



# Picks the window with the most distinct counterparties from a list of {i, n} maps; earliest start wins ties.
_PICK = "reduce(acc = {i: -1, n: -1}, q IN pairs | CASE WHEN q.n > acc.n OR (q.n = acc.n AND q.i < acc.i) THEN q ELSE acc END)"


_RETURN = """RETURN '{name}' AS typology, {anchor} AS anchor, {score} AS score, {first} AS first_ts, {last} AS last_ts,
       {txns} AS txn_ids, {accts} AS accounts, {ntx} AS n_txns, {trunc} AS truncated"""

# ---------------------------------------------------------------- fan-in / fan-out
_FAN = """
MATCH (h:Account)
WHERE h.id IN $ids
  AND COUNT { @DEG } >= $min_degree
CALL (h) {
  MATCH @EDGE
  WHERE s <> h AND t.ts_epoch >= $start AND t.ts_epoch < $end
  WITH t, s ORDER BY t.ts_epoch, t.txn_id LIMIT $max_hub_edges
  RETURN collect({id: t.txn_id, ts: t.ts_epoch, cp: s.id}) AS es
}
WITH h, es, COUNT { @DEG } > $max_hub_edges AS truncated
CALL (es) { UNWIND es AS e RETURN count(DISTINCT e.cp) AS d_all }
WITH h, es, truncated WHERE d_all >= $min_degree
CALL (es) {
  UNWIND range(0, size(es) - 1) AS i
  CALL (es, i) {
    UNWIND [e IN es WHERE e.ts >= es[i].ts AND e.ts <= es[i].ts + $window] AS e
    RETURN count(DISTINCT e.cp) AS n
  }
  RETURN collect({i: i, n: n}) AS pairs
}
WITH h, es, truncated, @PICK AS bw WHERE bw.n >= $min_degree
WITH h, truncated, bw.n AS n, [e IN es WHERE e.ts >= es[bw.i].ts AND e.ts <= es[bw.i].ts + $window] AS w
CALL (w) { UNWIND w AS e RETURN collect(DISTINCT e.cp) AS cps }
WITH h, truncated, {n: n, w: w, cps: cps} AS best
""".replace("@PICK", _PICK) + _RETURN.format(
    name="@NAME", anchor="h.id", score="best.n", first="best.w[0].ts", last="best.w[-1].ts",
    txns="[e IN best.w[..$max_txns] | e.id]", accts="best.cps[..20]", ntx="size(best.w)", trunc="truncated",
) + """
ORDER BY score DESC, first_ts ASC LIMIT $limit
"""

FAN_IN = (_FAN.replace("@DEG", "(h)<-[:TRANSFER]-()").replace("@EDGE", "(s:Account)-[t:TRANSFER]->(h)")
          .replace("@NAME", "fan_in"))
FAN_OUT = (_FAN.replace("@DEG", "(h)-[:TRANSFER]->()").replace("@EDGE", "(h)-[t:TRANSFER]->(s:Account)")
           .replace("@NAME", "fan_out"))

# ---------------------------------------------------------------- cycles of length 2..6
_BARRIER = "LIMIT 2000000000"   # never reached; stops the planner reordering hops so pruning applies hop by hop


def _cycle_branch(n: int) -> str:
    """Cycle of exactly n hops, expanded forward one hop at a time from the anchor a0."""
    nodes = [f"a{i}" for i in range(n)]
    rels = [f"t{i + 1}" for i in range(n)]
    in_range = lambda r: f"{r}.ts_epoch >= $start AND {r}.ts_epoch < $end"
    # Scan mode: times never go backwards from the first hop and stay inside the window of the first hop, so each
    # cycle is found from its earliest hop. Anchored mode: any member may be the anchor, so only the window
    # around the first hop bounds the search; the exact rotation test happens at the end.
    prune = lambda i: (f"(($scan_all AND {rels[i]}.ts_epoch >= {rels[i - 1]}.ts_epoch "
                       f"AND {rels[i]}.ts_epoch <= t1.ts_epoch + $window) OR "
                       f"(NOT $scan_all AND abs({rels[i]}.ts_epoch - t1.ts_epoch) <= $window))")
    q = ["MATCH (a0:Account) WHERE a0.id IN $ids AND COUNT { (a0)-[:TRANSFER]->() } <= $max_cycle_degree"]
    for i in range(n - 1):
        carried = ", ".join(nodes[: i + 1] + rels[:i])
        if i > 0:
            q.append(f"WITH {carried} {_BARRIER}")
        distinct = " AND ".join(f"a{i + 1} <> {nodes[j]}" for j in range(i + 1))
        cond = [in_range(rels[i]), distinct, f"COUNT {{ (a{i + 1})-[:TRANSFER]->() }} <= $max_cycle_degree"]
        if i > 0:
            cond.append(prune(i))
        q.append(f"MATCH ({nodes[i]})-[{rels[i]}:TRANSFER]->(a{i + 1}:Account) WHERE " + " AND ".join(cond))
    q.append(f"WITH {', '.join(nodes + rels[:-1])} {_BARRIER}")
    q.append(f"MATCH (a{n - 1})-[{rels[-1]}:TRANSFER]->(a0) WHERE {in_range(rels[-1])} AND {prune(n - 1)}")
    L = "[" + ", ".join(f"{r}.ts_epoch" for r in rels) + "]"
    q.append(f"WITH a0, [{', '.join(x + '.id' for x in nodes)}] AS accts, "
             f"[{', '.join(r + '.txn_id' for r in rels)}] AS txns, {L} AS L")
    q.append(f"WITH a0, accts, txns, L, [i IN range(0, {n - 2}) WHERE L[i] > L[i + 1]] AS descents")
    q.append(f"WHERE (size(descents) = 0 OR (size(descents) = 1 AND L[{n - 1}] <= L[0]))\n"
             "  AND reduce(mx = L[0], x IN L | CASE WHEN x > mx THEN x ELSE mx END)\n"
             "    - reduce(mn = L[0], x IN L | CASE WHEN x < mn THEN x ELSE mn END) <= $window")
    q.append(_RETURN.format(
        name="cycle", anchor="a0.id", score=str(n),
        first="reduce(mn = L[0], x IN L | CASE WHEN x < mn THEN x ELSE mn END)",
        last="reduce(mx = L[0], x IN L | CASE WHEN x > mx THEN x ELSE mx END)",
        txns="txns", accts="accts", ntx=str(n), trunc="null"))
    q.append("LIMIT $limit")
    return "\n" + "\n".join(q) + "\n"


CYCLE = "\nUNION ALL\n".join(_cycle_branch(n) for n in range(2, 7))

# ---------------------------------------------------------------- scatter-gather
# x is the anchor. In the origin variant x sends to the intermediates; in the collector variant x receives.
_SG = """
MATCH (x:Account)
WHERE x.id IN $ids
  AND COUNT { @XDEG } >= $min_degree
CALL (x) {
  MATCH @PATH
  WHERE x <> b AND b <> o AND x <> o
    AND t1.ts_epoch >= $start AND t1.ts_epoch < $end
    AND t2.ts_epoch >= t1.ts_epoch AND t2.ts_epoch < $end AND t2.ts_epoch <= t1.ts_epoch + $window
    AND COUNT { (b)-[:TRANSFER]->() } <= $max_hub_edges
  WITH o, b, t1, t2 LIMIT $max_paths
  RETURN collect({o: o.id, b: b.id, i1: t1.txn_id, i2: t2.txn_id, s1: t1.ts_epoch, s2: t2.ts_epoch}) AS paths
}
WITH x, paths, size(paths) >= $max_paths AS truncated
UNWIND paths AS p
WITH x, truncated, p.o AS o, collect(p) AS ps
WHERE size(ps) >= $min_degree
CALL (ps) { UNWIND ps AS e RETURN count(DISTINCT e.b) AS d_all }
WITH x, truncated, o, ps WHERE d_all >= $min_degree
CALL (ps) {
  UNWIND range(0, size(ps) - 1) AS i
  CALL (ps, i) {
    UNWIND [e IN ps WHERE e.s1 >= ps[i].s1 AND e.s1 <= ps[i].s1 + $window AND e.s2 <= ps[i].s1 + $window] AS e
    RETURN count(DISTINCT e.b) AS n
  }
  RETURN collect({i: i, n: n}) AS pairs
}
WITH x, truncated, o, ps, reduce(acc = {i: -1, n: -1}, q IN pairs | CASE WHEN q.n > acc.n OR (q.n = acc.n AND q.i < acc.i) THEN q ELSE acc END) AS bw WHERE bw.n >= $min_degree
WITH x, truncated, o, bw.n AS n,
     [e IN ps WHERE e.s1 >= ps[bw.i].s1 AND e.s1 <= ps[bw.i].s1 + $window AND e.s2 <= ps[bw.i].s1 + $window] AS w
CALL (w) { UNWIND w AS e RETURN collect(DISTINCT e.b) AS bs }
WITH x, truncated, o, {n: n, w: w, bs: bs} AS best
WITH x, truncated, o, best,
     reduce(ids = [], p IN best.w | ids + [q IN [p.i1, p.i2] WHERE NOT q IN ids]) AS allids
""" + _RETURN.format(
    name="scatter_gather", anchor="x.id", score="best.n",
    first="reduce(mn = best.w[0].s1, p IN best.w | CASE WHEN p.s1 < mn THEN p.s1 ELSE mn END)",
    last="reduce(mx = best.w[0].s2, p IN best.w | CASE WHEN p.s2 > mx THEN p.s2 ELSE mx END)",
    txns="allids[..$max_txns]",
    accts="@ENDS + best.bs[..18]", ntx="size(allids)", trunc="truncated",
) + """
ORDER BY score DESC, first_ts ASC LIMIT $limit
"""

SCATTER_GATHER_ORIGIN = (_SG.replace("@XDEG", "(x)-[:TRANSFER]->()")
                         .replace("@PATH", "(x)-[t1:TRANSFER]->(b:Account)-[t2:TRANSFER]->(o:Account)")
                         .replace("@ENDS", "[x.id, o]"))
SCATTER_GATHER_COLLECTOR = (_SG.replace("@XDEG", "(x)<-[:TRANSFER]-()")
                            .replace("@PATH", "(o:Account)-[t1:TRANSFER]->(b:Account)-[t2:TRANSFER]->(x)")
                            .replace("@ENDS", "[o, x.id]"))

# ---------------------------------------------------------------- gather-scatter
GATHER_SCATTER = """
MATCH (h:Account)
WHERE h.id IN $ids
  AND COUNT { (h)<-[:TRANSFER]-() } >= $min_degree AND COUNT { (h)-[:TRANSFER]->() } >= $min_degree
CALL (h) {
  MATCH (s:Account)-[t:TRANSFER]->(h)
  WHERE s <> h AND t.ts_epoch >= $start AND t.ts_epoch < $end
  WITH t, s ORDER BY t.ts_epoch, t.txn_id LIMIT $max_hub_edges
  RETURN collect({id: t.txn_id, ts: t.ts_epoch, cp: s.id}) AS ins
}
CALL (h) {
  MATCH (h)-[t:TRANSFER]->(d:Account)
  WHERE d <> h AND t.ts_epoch >= $start AND t.ts_epoch < $end
  WITH t, d ORDER BY t.ts_epoch, t.txn_id LIMIT $max_hub_edges
  RETURN collect({id: t.txn_id, ts: t.ts_epoch, cp: d.id}) AS outs
}
WITH h, ins, outs,
     (COUNT { (h)<-[:TRANSFER]-() } > $max_hub_edges OR COUNT { (h)-[:TRANSFER]->() } > $max_hub_edges) AS truncated
CALL (ins) { UNWIND ins AS e RETURN count(DISTINCT e.cp) AS d_in }
CALL (outs) { UNWIND outs AS e RETURN count(DISTINCT e.cp) AS d_out }
WITH h, ins, outs, truncated WHERE d_in >= $min_degree AND d_out >= $min_degree
CALL (ins, outs) {
  UNWIND range(0, size(ins) - 1) AS i
  CALL (ins, i) {
    UNWIND [e IN ins WHERE e.ts >= ins[i].ts AND e.ts <= ins[i].ts + $window] AS e
    RETURN count(DISTINCT e.cp) AS n_in
  }
  CALL (outs, ins, i) {
    UNWIND [e IN outs WHERE e.ts >= ins[i].ts AND e.ts <= ins[i].ts + 2 * $window] AS e
    RETURN count(DISTINCT e.cp) AS n_out
  }
  RETURN collect({i: i, n: CASE WHEN n_in < n_out THEN n_in ELSE n_out END}) AS pairs
}
WITH h, ins, outs, truncated, reduce(acc = {i: -1, n: -1}, q IN pairs | CASE WHEN q.n > acc.n OR (q.n = acc.n AND q.i < acc.i) THEN q ELSE acc END) AS bw WHERE bw.n >= $min_degree
WITH h, truncated, bw.n AS n,
     [e IN ins WHERE e.ts >= ins[bw.i].ts AND e.ts <= ins[bw.i].ts + $window] AS gi,
     [e IN outs WHERE e.ts >= ins[bw.i].ts AND e.ts <= ins[bw.i].ts + 2 * $window] AS so
CALL (gi) { UNWIND gi AS e RETURN collect(DISTINCT e.cp) AS srcs }
CALL (so) { UNWIND so AS e RETURN collect(DISTINCT e.cp) AS dsts }
WITH h, truncated, {n: n, gi: gi, so: so, srcs: srcs, dsts: dsts} AS best
""" + _RETURN.format(
    name="gather_scatter", anchor="h.id", score="best.n", first="best.gi[0].ts",
    last="reduce(mx = best.gi[0].ts, e IN best.gi + best.so | CASE WHEN e.ts > mx THEN e.ts ELSE mx END)",
    txns="[e IN best.gi[..($max_txns / 2)] + best.so[..($max_txns / 2)] | e.id]",
    accts="[h.id] + best.srcs[..9] + best.dsts[..9]", ntx="size(best.gi) + size(best.so)", trunc="truncated",
) + """
ORDER BY score DESC, first_ts ASC LIMIT $limit
"""

# Queries run in order; later variants only run when specific anchors are supplied
# (a global scan finds each scatter-gather from its origin, so the collector variant would only duplicate it).
QUERIES: dict[str, list[tuple[str, str, bool]]] = {
    "fan_in": [("hub", FAN_IN, False)],
    "fan_out": [("hub", FAN_OUT, False)],
    "cycle": [("any_member", CYCLE, False)],
    "scatter_gather": [("origin", SCATTER_GATHER_ORIGIN, False), ("collector", SCATTER_GATHER_COLLECTOR, True)],
    "gather_scatter": [("hub", GATHER_SCATTER, False)],
}

# Default parameters. Windows come from the data profile (see README); min_degree is set from the
# training-period sweep in docs/typology_eval.md.
DEFAULT_MIN_DEGREE = {"fan_in": 5, "fan_out": 5, "cycle": 2, "scatter_gather": 3, "gather_scatter": 3}


# Degree-only candidate selection for global scans (uses the degree store, no edge traversal).
CANDIDATES = {
    "fan_in": "MATCH (h:Account) WHERE COUNT { (h)<-[:TRANSFER]-() } >= $min_degree "
              "RETURN h.id AS id, COUNT { (h)<-[:TRANSFER]-() } AS d_in, COUNT { (h)-[:TRANSFER]->() } AS d_out",
    "fan_out": "MATCH (h:Account) WHERE COUNT { (h)-[:TRANSFER]->() } >= $min_degree "
               "RETURN h.id AS id, COUNT { (h)<-[:TRANSFER]-() } AS d_in, COUNT { (h)-[:TRANSFER]->() } AS d_out",
    "gather_scatter": ("MATCH (h:Account) WHERE COUNT { (h)<-[:TRANSFER]-() } >= $min_degree "
                       "AND COUNT { (h)-[:TRANSFER]->() } >= $min_degree "
                       "RETURN h.id AS id, COUNT { (h)<-[:TRANSFER]-() } AS d_in, COUNT { (h)-[:TRANSFER]->() } AS d_out"),
    "scatter_gather": "MATCH (h:Account) WHERE COUNT { (h)-[:TRANSFER]->() } >= $min_degree "
                      "RETURN h.id AS id, COUNT { (h)<-[:TRANSFER]-() } AS d_in, COUNT { (h)-[:TRANSFER]->() } AS d_out",
    "cycle": ("MATCH (h:Account) WHERE COUNT { (h)<-[:TRANSFER]-() } >= 1 AND COUNT { (h)-[:TRANSFER]->() } >= 1 "
              "RETURN h.id AS id, COUNT { (h)<-[:TRANSFER]-() } AS d_in, COUNT { (h)-[:TRANSFER]->() } AS d_out"),
}

CHUNK_SIZE = {"fan_in": 1000, "fan_out": 1000, "gather_scatter": 200, "scatter_gather": 100, "cycle": 2000}


def run_typology(session, name: str, params: TypologyParams, chunk_size: int | None = None,
                 workers: int = 1, session_factory=None, scan_ids: list[str] | None = None,
                 timeout_s: float | None = None) -> dict[str, Any]:
    """Run one typology. Returns {'rows', 'runtime_s', 'variants', 'n_start_accounts', 'n_skipped'}.

    With specific anchors the query runs once. Without anchors it scans every account that passes the
    degree test, `chunk_size` start accounts per transaction so memory stays bounded. `workers` > 1 runs
    chunks in parallel and needs `session_factory` (a callable returning a context manager that yields a session).
    `scan_ids` restricts a global scan to those start accounts (used for sampled evaluation).
    `timeout_s` is enforced by the database per query; on expiry TypologyTimeout is raised.
    """
    if name not in QUERIES:
        raise ValueError(f"unknown typology {name!r}")
    t0 = time.perf_counter()
    chunk_size = chunk_size or CHUNK_SIZE[name]
    scan_all = params.anchors is None
    n_skipped = 0
    if scan_all:
        cands = session.run(CANDIDATES[name], min_degree=params.min_degree).data()
        if scan_ids is not None:
            keep = set(scan_ids)
            cands = [c for c in cands if c["id"] in keep]
        ids = [c["id"] for c in cands]
        if name == "cycle":
            normal = [c["id"] for c in cands if c["d_out"] <= params.max_cycle_degree]
            mega = []
            n_skipped = len(cands) - len(normal)
        else:
            # Accounts above the edge cap run alone: batching them with other hubs exhausts transaction memory.
            normal = [c["id"] for c in cands if max(c["d_in"], c["d_out"]) <= params.max_hub_edges]
            mega = [[c["id"]] for c in cands if max(c["d_in"], c["d_out"]) > params.max_hub_edges]
        chunks = [normal[i:i + chunk_size] for i in range(0, len(normal), chunk_size)] + mega
    else:
        ids, chunks = params.anchors, [params.anchors]
    variants = [(v, q) for v, q, anchored_only in QUERIES[name] if not (anchored_only and scan_all)]

    def work(job):
        cypher, chunk = job
        cp = params.cypher_params(chunk, scan_all)
        q = Query(cypher, timeout=timeout_s) if timeout_s else cypher
        try:
            if workers > 1:
                with session_factory() as s:
                    return [r.data() for r in s.run(q, **cp)]
            return [r.data() for r in session.run(q, **cp)]
        except Neo4jError as e:
            if "TimedOut" in (e.code or ""):
                raise TypologyTimeout(f"{name} exceeded {timeout_s}s") from e
            raise

    jobs = [(q, c) for _, q in variants for c in chunks]
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(work, jobs))
    else:
        results = [work(j) for j in jobs]
    rows: list[dict] = []
    seen: set[tuple] = set()
    for res in results:
        for d in res:
            key = (d["typology"], tuple(sorted(d["txn_ids"])))
            if key not in seen:
                seen.add(key)
                rows.append(d)
    rows.sort(key=lambda d: (-d["score"], d["first_ts"]))
    return {"rows": rows[: params.limit], "runtime_s": time.perf_counter() - t0, "variants": [v for v, _ in variants],
            "n_start_accounts": len(ids), "n_skipped": n_skipped}
