"""The five tools, independent of the MCP transport so they can be tested directly.

Guarantees, each covered by tests:
  * connects as agent_reader only; no code path here uses another database user
  * no tool takes Cypher or free text: arguments are validated by the models in `inputs.py`
  * all Cypher is a constant from `queries.py` or `aml.graph.typologies`, parameterised
  * every query is bounded by the as-of time set when the server starts; the model cannot change it
  * every string that came from the database is validated or wrapped as untrusted data (`safety.py`)
  * every call is written to the audit log with its arguments, row counts and latency
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from neo4j import READ_ACCESS, GraphDatabase, Query
from neo4j.exceptions import Neo4jError
from pydantic import ValidationError

from aml.graph.typologies import TypologyParams, TypologyTimeout, run_typology
from aml.mcp_server import inputs, queries, safety
from aml.mcp_server.safety import DATA_NOTICE, untrusted
from aml.splits import DATA_END

ROOT = Path(os.environ.get("AML_HOME") or Path(__file__).resolve().parents[3])
log = logging.getLogger("aml.mcp")
QUERY_TIMEOUT_S = 10
TYPOLOGY_TIMEOUT_S = 8
MAX_NEIGHBOURS = 20
MAX_NEIGHBOUR_DEGREE = 1000
TOP_COUNTERPARTIES = 8

# Floors used for investigation. They are lower than the evaluation defaults so an analyst sees weaker evidence too;
# `historical_precision` tells the reader how much each kind of match has meant in the past.
TYPOLOGY_FLOORS = {"fan_in": 5, "fan_out": 5, "cycle": 2, "scatter_gather": 3, "gather_scatter": 3}
EVIDENCE_NOTE = {
    "fan_in": "Common in ordinary traffic. Weak evidence on its own.",
    "fan_out": "Common in ordinary traffic. Weak evidence on its own.",
    "cycle": "Two-account round trips are common and weak. Cycles of four or more accounts are rarer and stronger.",
    "scatter_gather": "Rare in ordinary traffic. Strong evidence when the number of intermediates is high.",
    "gather_scatter": "Rare in ordinary traffic at high degree. Moderate to strong evidence.",
}


class ToolInputError(ValueError):
    """The caller's arguments were rejected before anything reached the database."""


class AuditLog:
    def __init__(self, path: Path | None):
        self.path = path
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        line = json.dumps(record, default=str)
        log.info(line)
        if self.path:
            with open(self.path, "a") as f:
                f.write(line + "\n")


class ScoreStore:
    """Model C scores and SHAP factors from data/artifacts. Contains no labels."""

    def __init__(self, artifacts: Path):
        self.meta = json.loads((artifacts / "model_c_meta.json").read_text())
        scores = pd.read_parquet(artifacts / "model_c_scores.parquet")
        self.scores = scores.set_index(["id", "snapshot"]).sort_index()
        self.sorted = {s: np.sort(g.score.to_numpy()) for s, g in scores.groupby("snapshot")}
        shap = pd.read_parquet(artifacts / "model_c_shap.parquet")
        self.shap = shap.set_index(["id", "snapshot"]).sort_index()
        ref = artifacts / "typology_reference.json"
        self.typology_reference = json.loads(ref.read_text()) if ref.exists() else {}

    def lookup(self, account_id: str, as_of: int) -> dict:
        snaps = [(n, c) for n, c in self.meta["snapshots"].items() if c <= as_of]
        history = []
        for name, cutoff in sorted(snaps, key=lambda x: x[1]):
            if (account_id, name) in self.scores.index:
                row = self.scores.loc[(account_id, name)]
                pct = float(np.searchsorted(self.sorted[name], row["score"], side="right") / len(self.sorted[name]))
                history.append({"name": name, "cutoff": cutoff, "score": float(row["score"]), "percentile": pct})
        return {"history": history}

    def explanation(self, account_id: str, snapshot: str) -> dict | None:
        if (account_id, snapshot) not in self.shap.index:
            return None
        r = self.shap.loc[(account_id, snapshot)]
        docs = self.meta["feature_doc"]
        feats = []
        for f in json.loads(r["top_features"]):
            feats.append({"feature": f["feature"], "meaning": docs.get(f["feature"]), "value": f["value"],
                          "shap_log_odds": f["shap"], "pushes": "towards alert" if f["shap"] > 0 else "away from alert"})
        return {"base_value_log_odds": float(r["base_value"]), "top_features": feats}


class ToolService:
    def __init__(self, uri: str, password: str, database: str = "neo4j", as_of: int | None = None,
                 artifacts: Path | None = None, audit_path: Path | None = None, user: str = "agent_reader"):
        if user != "agent_reader":
            raise ValueError("the MCP server must connect as agent_reader")
        self.database = database
        self.as_of = int(as_of if as_of is not None else DATA_END)
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.artifacts = artifacts or ROOT / "data" / "artifacts"
        self.scores = ScoreStore(self.artifacts) if (self.artifacts / "model_c_meta.json").exists() else None
        self.audit = AuditLog(audit_path)
        self.session_id = uuid.uuid4().hex[:8]
        self._tools: dict[str, Callable[[dict], tuple[dict, dict]]] = {
            "get_account_subgraph": self._subgraph, "run_typology_checks": self._typologies,
            "get_model_score": self._score, "get_transactions": self._transactions, "get_account_profile": self._profile}

    # ------------------------------------------------------------------ plumbing
    def close(self):
        self.driver.close()

    def check_connection(self) -> dict:
        """Refuse to start unless the connection really is the read-only user."""
        with self.driver.session(database="system", default_access_mode=READ_ACCESS) as s:
            rec = s.run("SHOW CURRENT USER YIELD user, roles RETURN user, roles").single()
        if rec["user"] != "agent_reader" or set(rec["roles"]) - {"agent_read", "PUBLIC"}:
            raise RuntimeError(f"unexpected database identity {rec['user']} {rec['roles']}")
        return {"user": rec["user"], "roles": rec["roles"]}

    def _read(self, cypher: str, **params) -> list[dict]:
        if cypher not in queries.ALL.values():          # belt and braces: only constants from queries.py run
            raise RuntimeError("refusing to run a query that is not a registered constant")
        with self.driver.session(database=self.database, default_access_mode=READ_ACCESS) as s:
            return [r.data() for r in s.run(Query(cypher, timeout=QUERY_TIMEOUT_S), as_of=self.as_of, **params)]

    def run_tool(self, name: str, raw_args: dict) -> dict:
        """Validate, execute, log. Raises ToolInputError for bad input."""
        t0 = time.perf_counter()
        rec: dict[str, Any] = {"ts": datetime.now(timezone.utc).isoformat(), "session": self.session_id, "tool": name,
                               "args": raw_args, "as_of": safety.iso(self.as_of)}
        try:
            if name not in self._tools:
                raise ToolInputError(f"unknown tool {name!r}")
            payload, stats = self._tools[name](raw_args)
            rec.update(status="ok", **stats)
            return payload
        except ToolInputError as e:
            rec.update(status="invalid_input", error=str(e)[:300])
            raise
        except TypologyTimeout as e:
            rec.update(status="timeout", error=str(e))
            raise ToolInputError(f"query timed out: {e}") from e
        except Neo4jError as e:
            rec.update(status="database_error", error=(e.code or type(e).__name__))
            raise RuntimeError("the database could not answer this request") from e
        finally:
            rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            self.audit.write(rec)

    @staticmethod
    def _validate(model, raw: dict):
        try:
            return model(**raw)
        except ValidationError as e:
            msg = "; ".join(f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()[:5])
            raise ToolInputError(msg) from None

    def _clamp(self, a) -> tuple[int, int, bool]:
        end = min(a.end_epoch, self.as_of)
        return a.start_epoch, end, end < a.end_epoch

    def _edge(self, r: dict, hop: int | None = None) -> dict:
        e = {"txn_id": safety.txn_id(r["txn_id"]), "src": safety.account_id(r["src"]), "dst": safety.account_id(r["dst"]),
             "amount": safety.number(r["amount"]), "currency": safety.enum("currency", r["currency"], safety.CURRENCIES),
             "amount_received": safety.number(r["amount_received"]),
             "receiving_currency": safety.enum("receiving_currency", r["receiving_currency"], safety.CURRENCIES),
             "timestamp": safety.iso(r["ts"]), "payment_format": safety.enum("payment_format", r["payment_format"], safety.PAYMENT_FORMATS)}
        if hop is not None:
            e["hop"] = hop
        return e

    def _account_cards(self, ids: list[str]) -> list[dict]:
        out = []
        for r in self._read(queries.ACCOUNTS_INFO, ids=ids):
            out.append({"account_id": safety.account_id(r["id"]), "bank_id": untrusted("bank_id", r["bank_id"]),
                        "bank_name": untrusted("bank_name", r["bank_name"]),
                        "entity_type": safety.entity_type(r["entity_name"]),
                        "entity_name": untrusted("entity_name", r["entity_name"]),
                        "entity_id": untrusted("entity_id", r["entity_id"])})
        return out

    # ------------------------------------------------------------------ tools
    def _subgraph(self, raw: dict):
        a = self._validate(inputs.SubgraphArgs, raw)
        start, end, clamped = self._clamp(a)
        base = {"_data_notice": DATA_NOTICE, "account_id": a.account_id, "window": {"start": safety.iso(start), "end": safety.iso(end)},
                "as_of": safety.iso(self.as_of), "end_clamped_to_as_of": clamped, "hops": a.hops}
        if start >= end:
            return {**base, "summary": {"n_edges_returned": 0, "note": "the window is entirely after the as-of time"}, "edges": [], "accounts": []}, {"rows": 0}
        win = dict(id=a.account_id, start=start, end=end)
        counts = self._read(queries.SUBGRAPH_HOP1_COUNTS, **win)[0]
        hop1 = self._read(queries.SUBGRAPH_HOP1, limit=a.max_edges, **win)
        edges = {r["txn_id"]: self._edge(r, hop=1) for r in hop1}
        truncated = counts["n_edges"] > len(hop1)
        # counterparties ranked by how many transfers they share with the account
        tally: dict[str, int] = {}
        for r in hop1:
            other = r["dst"] if r["src"] == a.account_id else r["src"]
            tally[other] = tally.get(other, 0) + 1
        top = sorted(tally, key=lambda k: -tally[k])
        skipped_hubs = 0
        if a.hops == 2 and len(edges) < a.max_edges and top:
            nbrs = top[:MAX_NEIGHBOURS]
            deg = {r["id"]: r["degree"] for r in self._read(queries.NEIGHBOUR_DEGREES, ids=nbrs)}
            expandable = [n for n in nbrs if deg.get(n, 0) <= MAX_NEIGHBOUR_DEGREE]
            skipped_hubs = len(nbrs) - len(expandable)
            if expandable:
                per = max(1, (a.max_edges - len(edges)) // len(expandable))
                for r in self._read(queries.SUBGRAPH_HOP2, ids=expandable, per_neighbour=per, **win):
                    if len(edges) >= a.max_edges:
                        truncated = True
                        break
                    edges.setdefault(r["txn_id"], self._edge(r, hop=2))
        flows: dict[str, dict[str, float]] = {}
        for r in hop1:
            d = "sent" if r["src"] == a.account_id else "received"
            cur = safety.enum("currency", r["currency"], safety.CURRENCIES)
            flows.setdefault(cur, {"sent": 0.0, "received": 0.0})[d] += r["amount"] or 0.0
        ordered = sorted(edges.values(), key=lambda e: (e["timestamp"] or "", str(e["txn_id"])))
        cards = self._account_cards([a.account_id] + top[:TOP_COUNTERPARTIES])
        summary = {"n_edges_returned": len(ordered), "n_hop1_edges_in_window": counts["n_edges"], "truncated": bool(truncated),
                   "truncation_note": "oldest edges were dropped first" if truncated else None,
                   "hubs_not_expanded": skipped_hubs, "n_counterparties_in_window": counts["n_counterparties"],
                   "n_out": counts["n_out"], "n_in": counts["n_in"],
                   "first_transfer": safety.iso(counts["first_ts"]), "last_transfer": safety.iso(counts["last_ts"]),
                   "totals_in_returned_hop1_edges_by_currency": flows,
                   "top_counterparties": [{"account_id": safety.account_id(k), "n_transfers": tally[k]} for k in top[:TOP_COUNTERPARTIES]]}
        return {**base, "summary": summary, "accounts": cards, "edges": ordered}, {"rows": len(ordered)}

    def _typologies(self, raw: dict):
        a = self._validate(inputs.TypologyArgs, raw)
        start, end, clamped = self._clamp(a)
        out = {"_data_notice": DATA_NOTICE, "account_id": a.account_id, "window": {"start": safety.iso(start), "end": safety.iso(end)},
               "as_of": safety.iso(self.as_of), "end_clamped_to_as_of": clamped, "pattern_window_hours": 96, "checks": []}
        if start >= end:
            return out, {"rows": 0}
        ref = self.scores.typology_reference if self.scores else {}
        n = 0
        for name, floor in TYPOLOGY_FLOORS.items():
            params = TypologyParams(anchors=[a.account_id], start=datetime.fromtimestamp(start, timezone.utc),
                                    end=datetime.fromtimestamp(end, timezone.utc), window_hours=96, min_degree=floor,
                                    max_txns=50, limit=5)
            check: dict[str, Any] = {"typology": name, "minimum_size_checked": floor if name != "cycle" else "2 to 6 accounts",
                                     "evidence_note": EVIDENCE_NOTE[name], "matches": []}
            r = ref.get(name)
            if r:
                check["historical_precision_at_default_threshold"] = {
                    "share_of_matches_that_were_this_typology": r["match_precision_typology"],
                    "share_that_were_any_laundering": r["match_precision_any_laundering"],
                    "default_threshold": r["default_min_degree"] if name != "cycle" else None,
                    "by_cycle_length": r.get("precision_by_length"),
                    "caveat": "measured on synthetic data; lower thresholds than the default are less precise"}
            try:
                with self.driver.session(database=self.database, default_access_mode=READ_ACCESS) as s:
                    res = run_typology(s, name, params, timeout_s=TYPOLOGY_TIMEOUT_S)
                for m in res["rows"]:
                    check["matches"].append({"size": m["score"], "first_transfer": safety.iso(m["first_ts"]),
                                             "last_transfer": safety.iso(m["last_ts"]),
                                             "txn_ids": [safety.txn_id(t) for t in dict.fromkeys(m["txn_ids"])],
                                             "accounts": [safety.account_id(x) for x in m["accounts"]],
                                             "n_txns": m["n_txns"], "hub_truncated": bool(m["truncated"]) if m["truncated"] is not None else None})
                    n += 1
                check["status"] = "ok"
            except TypologyTimeout:
                check["status"] = "timed_out"
            out["checks"].append(check)
        return out, {"rows": n}

    def _score(self, raw: dict):
        a = self._validate(inputs.ScoreArgs, raw)
        base = {"_data_notice": DATA_NOTICE, "account_id": a.account_id, "model": "C", "as_of": safety.iso(self.as_of),
                "what_the_score_means": "Model C's estimate that the account was involved in laundering during the 24 hours "
                                        "before the snapshot time. It is a triage score, not a probability and not a finding."}
        if self.scores is None:
            return {**base, "available": False, "reason": "no model artifacts loaded"}, {"rows": 0}
        hist = self.scores.lookup(a.account_id, self.as_of)["history"]
        if not hist:
            return {**base, "available": False, "reason": "the account was not scored at or before the as-of time "
                                                           "(it had no activity in the scored 24 hours)"}, {"rows": 0}
        latest = hist[-1]
        thr = self.scores.meta["threshold"]
        out = {**base, "available": True, "snapshot_time": safety.iso(latest["cutoff"]), "score": round(latest["score"], 5),
               "threshold": round(thr, 5), "above_threshold": latest["score"] >= thr,
               "percentile_among_scored_accounts": round(latest["percentile"], 4),
               "threshold_rule": self.scores.meta["threshold_rule"],
               "earlier_scores": [{"snapshot_time": safety.iso(h["cutoff"]), "score": round(h["score"], 5)} for h in hist[:-1]]}
        ex = self.scores.explanation(a.account_id, latest["name"])
        if ex:
            out.update(explanation_available=True, **ex,
                       explanation_note="shap_log_odds: positive values raised the score. Values are in log-odds, not probability.")
        else:
            out.update(explanation_available=False,
                       explanation_note="Per-account explanations are stored for the top 3% of scores and a random sample only.")
        return out, {"rows": 1 + (len(ex["top_features"]) if ex else 0)}

    def _transactions(self, raw: dict):
        a = self._validate(inputs.TransactionsArgs, raw)
        rows = self._read(queries.TRANSACTIONS_BY_ID, ids=a.txn_ids)
        found = {r["txn_id"]: self._edge(r) for r in rows}
        ordered = [found[t] for t in a.txn_ids if t in found]
        return ({"_data_notice": DATA_NOTICE, "as_of": safety.iso(self.as_of), "transactions": ordered,
                 "not_found": [t for t in a.txn_ids if t not in found],
                 "note": "not_found covers ids that do not exist and ids dated after the as-of time"}, {"rows": len(ordered)})

    def _profile(self, raw: dict):
        a = self._validate(inputs.ProfileArgs, raw)
        card = self._account_cards([a.account_id])
        if not card:
            return {"_data_notice": DATA_NOTICE, "account_id": a.account_id, "found": False}, {"rows": 0}
        st = self._read(queries.PROFILE_STATS, id=a.account_id)[0]
        selfs = self._read(queries.PROFILE_SELF, id=a.account_id)[0]["n_self_transfers"]
        flows = self._read(queries.PROFILE_FLOWS, id=a.account_id)
        fmts = self._read(queries.PROFILE_FORMATS, id=a.account_id)
        out = {"_data_notice": DATA_NOTICE, "found": True, "as_of": safety.iso(self.as_of), **card[0],
               "activity_before_as_of": {"n_transfers": st["n_txns"], "n_out": st["n_out"], "n_in": st["n_in"],
                                         "distinct_payees": st["counterparties_out"], "distinct_payers": st["counterparties_in"],
                                         "n_self_transfers": selfs, "first_transfer": safety.iso(st["first_ts"]),
                                         "last_transfer": safety.iso(st["last_ts"])},
               "flows_by_currency": [{"currency": safety.enum("currency", f["currency"], safety.CURRENCIES),
                                      "direction": "sent" if f["outgoing"] else "received", "n": f["n"], "total": safety.number(f["total"])}
                                     for f in flows],
               "payment_formats": [{"payment_format": safety.enum("payment_format", f["payment_format"], safety.PAYMENT_FORMATS), "n": f["n"]}
                                   for f in fmts]}
        return out, {"rows": 1 + len(flows) + len(fmts)}
