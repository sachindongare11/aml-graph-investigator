"""Case service: alert queue, investigation (+ citation check), subgraph for display, decisions.

The alert queue is built from the label-free Model C artifacts: an alert is an (account, snapshot) with score >= threshold.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from aml.agent import citations as C
from aml.agent.schema import Alert, AgentRun
from aml.app.store import Store
from aml.graph.db import driver_for
from aml.mcp_server.service import ROOT, ToolInputError, ToolService

ALERT_ID_RE = re.compile(r"^[0-9]{8}:[0-9]{1,7}-[0-9A-Za-z]{1,12}$")


def alert_id_for(snapshot: str, account_id: str) -> str:
    return f"{snapshot}:{account_id}"


@dataclass
class AppConfig:
    uri: str = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    database: str = os.environ.get("NEO4J_DATABASE", "neo4j")
    reader_password: str = os.environ.get("AGENT_READER_PASSWORD", "")
    artifacts: Path = ROOT / "data" / "artifacts"
    db_path: Path = ROOT / "data" / "app" / "app.db"
    investigator: str = os.environ.get("AML_INVESTIGATOR", "template")      # template | llm
    audit_path: Path | None = ROOT / "logs" / "mcp_calls_app.jsonl"


class CaseService:
    def __init__(self, cfg: AppConfig | None = None, investigator=None):
        self.cfg = cfg or AppConfig()
        self.store = Store(self.cfg.db_path)
        meta = json.loads((self.cfg.artifacts / "model_c_meta.json").read_text())
        self.threshold = meta["threshold"]
        scores = pd.read_parquet(self.cfg.artifacts / "model_c_scores.parquet")
        a = scores[scores.score >= self.threshold].sort_values("score", ascending=False).reset_index(drop=True)
        a["alert_id"] = a["snapshot"] + ":" + a["id"]
        a["alert_time"] = pd.to_datetime(a["cutoff"], unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        self.alerts = a.set_index("alert_id", drop=False)
        self._svcs: dict[int, ToolService] = {}
        self._driver = None
        self.investigator = investigator or self._default_investigator()

    # ------------------------------------------------------------------ wiring
    def tools(self, as_of: int) -> ToolService:
        if as_of not in self._svcs:
            self._svcs[as_of] = ToolService(self.cfg.uri, self.cfg.reader_password, self.cfg.database, as_of=as_of,
                                            artifacts=self.cfg.artifacts, audit_path=self.cfg.audit_path)
        return self._svcs[as_of]

    def _default_investigator(self):
        if self.cfg.investigator == "llm":
            from aml.agent.runner import investigate
            return type("LLM", (), {"name": "llm", "investigate": staticmethod(investigate)})()
        from aml.investigator.template import TemplateInvestigator
        inv = TemplateInvestigator(self.tools)
        inv.name = "template"
        return inv

    @property
    def fetch(self) -> C.Fetch:
        if self._driver is None:
            self._driver = driver_for("reader")
        return C.db_fetch(self._driver, self.cfg.database)

    def close(self) -> None:
        for s in self._svcs.values():
            s.close()
        if self._driver:
            self._driver.close()

    # ------------------------------------------------------------------ queue
    def _row(self, alert_id: str) -> pd.Series:
        if not ALERT_ID_RE.match(alert_id) or alert_id not in self.alerts.index:
            raise KeyError(alert_id)
        return self.alerts.loc[alert_id]

    def list_alerts(self, snapshot: str | None = None, min_score: float | None = None, status: str | None = None,
                    limit: int = 50, offset: int = 0) -> dict:
        df = self.alerts
        if snapshot:
            df = df[df.snapshot == snapshot]
        if min_score is not None:
            df = df[df.score >= min_score]
        decided, cases = self.store.latest_decisions(), self.store.case_ids()
        st = df["alert_id"].map(lambda i: {"approve": "approved", "reject": "rejected", "escalate": "escalated"}.get(decided.get(i), "pending"))
        if status:
            df, st = df[st == status], st[st == status]
        page = df.iloc[offset: offset + limit]
        items = [{"alert_id": r.alert_id, "account_id": r.id, "snapshot": r.snapshot, "alert_time": r.alert_time,
                  "model_score": round(float(r.score), 5), "status": st[r.alert_id], "has_case": r.alert_id in cases}
                 for r in page.itertuples()]
        return {"total": int(len(df)), "threshold": self.threshold, "snapshots": sorted(self.alerts.snapshot.unique().tolist()), "items": items}

    def alert(self, alert_id: str) -> Alert:
        r = self._row(alert_id)
        return Alert(account_id=r["id"], alert_time=r["alert_time"], model_score=float(r["score"]))

    # ------------------------------------------------------------------ cases
    def get_case(self, alert_id: str, refresh: bool = False) -> dict:
        self._row(alert_id)
        if not refresh and (c := self.store.get_case(alert_id)):
            return c
        alert = self.alert(alert_id)
        run = self.investigator.investigate(alert)
        citations, issues = None, []
        if run.report:
            as_of = int(datetime.fromisoformat(alert.alert_time.replace("Z", "+00:00")).timestamp())
            cr = C.check_summary(run.report.case_summary, self.fetch, as_of, None)
            citations = cr.as_dict()
            issues = C.check_structured(run.report, self.fetch, as_of)
        self.store.put_case(alert_id, getattr(self.investigator, "name", "custom"), run.model_dump(), citations, issues)
        return self.store.get_case(alert_id)

    # ------------------------------------------------------------------ display helpers (always bounded by the alert time)
    def subgraph(self, alert_id: str, hours: int = 72, hops: int = 1, max_edges: int = 120) -> dict:
        alert = self.alert(alert_id)
        t = int(datetime.fromisoformat(alert.alert_time.replace("Z", "+00:00")).timestamp())
        iso = lambda e: datetime.fromtimestamp(e, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return self.tools(t).run_tool("get_account_subgraph", {"account_id": alert.account_id, "start": iso(t - hours * 3600),
                                                               "end": iso(t), "hops": hops, "max_edges": max_edges})

    def transaction(self, alert_id: str, txn_id: str) -> dict | None:
        alert = self.alert(alert_id)
        t = int(datetime.fromisoformat(alert.alert_time.replace("Z", "+00:00")).timestamp())
        out = self.tools(t).run_tool("get_transactions", {"txn_ids": [txn_id]})
        return out["transactions"][0] if out["transactions"] else None

    def score(self, alert_id: str) -> dict:
        alert = self.alert(alert_id)
        t = int(datetime.fromisoformat(alert.alert_time.replace("Z", "+00:00")).timestamp())
        return self.tools(t).run_tool("get_model_score", {"account_id": alert.account_id})

    # ------------------------------------------------------------------ decisions
    def decide(self, alert_id: str, decision: str, note: str, analyst: str) -> dict:
        case = self.store.get_case(alert_id)
        rec = case["run"]["report"]["recommendation"]["action"] if case and case["run"].get("report") else None
        self._row(alert_id)
        did = self.store.add_decision(alert_id, decision, note, analyst, rec)
        return {"id": did, "alert_id": alert_id, "decision": decision, "system_recommendation": rec}
