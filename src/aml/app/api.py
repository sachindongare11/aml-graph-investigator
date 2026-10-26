"""HTTP API for the analyst UI. Read-only except for analyst decisions and rubric labels. Never returns ground-truth labels."""
from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from aml.app.service import ALERT_ID_RE, AppConfig, CaseService
from aml.evaluation.rubric import ITEMS, RUBRIC
from aml.mcp_server.inputs import TxnId
from aml.mcp_server.service import ROOT, ToolInputError

RUBRIC_SAMPLE = ROOT / "data" / "app" / "rubric_sample.json"
TXN_RE = re.compile(r"^TXN-[0-9]{7}$")


class DecisionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "reject", "escalate"]
    note: str = Field(default="", max_length=2000)
    analyst: str = Field(min_length=1, max_length=60, pattern=r"^[A-Za-z0-9 ._@-]+$")


class LabelIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rater: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9._-]+$")
    summary_id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9:._@-]+$")   # e.g. 1292-80AE68D00@2022-09-11
    values: dict[str, Literal[0, 1]]
    note: str = Field(default="", max_length=1000)


def create_app(service: CaseService | None = None, rubric_sample: Path = RUBRIC_SAMPLE) -> FastAPI:
    holder: dict = {"svc": service}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if holder["svc"] is None:
            holder["svc"] = CaseService(AppConfig())
        yield
        if service is None:
            holder["svc"].close()

    app = FastAPI(title="AML investigator API", version="0.1", lifespan=lifespan)
    svc = lambda: holder["svc"]

    def alert_or_404(alert_id: str):
        if not ALERT_ID_RE.match(alert_id):
            raise HTTPException(422, "alert_id must look like 20220910:12345-80ABCDEF1")
        try:
            return svc()._row(alert_id)
        except KeyError:
            raise HTTPException(404, "no such alert")

    @app.get("/health")
    def health():
        return {"status": "ok", "alerts": int(len(svc().alerts)), "investigator": getattr(svc().investigator, "name", "custom")}

    @app.get("/alerts")
    def alerts(snapshot: str | None = Query(None, pattern=r"^[0-9]{8}$"), min_score: float | None = Query(None, ge=0, le=1),
               status: Literal["pending", "approved", "rejected", "escalated"] | None = None,
               limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
        return svc().list_alerts(snapshot, min_score, status, limit, offset)

    @app.get("/alerts/{alert_id}")
    def alert(alert_id: str):
        alert_or_404(alert_id)
        return svc().alert(alert_id).model_dump() | {"alert_id": alert_id, "threshold": svc().threshold}

    @app.get("/alerts/{alert_id}/case")
    def case(alert_id: str, refresh: bool = False):
        alert_or_404(alert_id)
        return svc().get_case(alert_id, refresh=refresh)

    @app.get("/alerts/{alert_id}/score")
    def score(alert_id: str):
        alert_or_404(alert_id)
        return svc().score(alert_id)

    @app.get("/alerts/{alert_id}/subgraph")
    def subgraph(alert_id: str, hours: int = Query(72, ge=1, le=336), hops: int = Query(1, ge=1, le=2), max_edges: int = Query(120, ge=1, le=200)):
        alert_or_404(alert_id)
        try:
            return svc().subgraph(alert_id, hours, hops, max_edges)
        except ToolInputError as e:
            raise HTTPException(422, str(e))

    @app.get("/alerts/{alert_id}/transactions/{txn_id}")
    def transaction(alert_id: str, txn_id: str):
        alert_or_404(alert_id)
        if not TXN_RE.match(txn_id):
            raise HTTPException(422, "txn_id must look like TXN-0000123")
        t = svc().transaction(alert_id, txn_id)
        if t is None:
            raise HTTPException(404, "no such transaction at the alert time")
        return t

    @app.post("/alerts/{alert_id}/decision")
    def decide(alert_id: str, body: DecisionIn):
        alert_or_404(alert_id)
        return svc().decide(alert_id, body.decision, body.note, body.analyst)

    @app.get("/alerts/{alert_id}/decisions")
    def decisions(alert_id: str):
        alert_or_404(alert_id)
        return svc().store.decisions(alert_id)

    # ---- rubric labelling (summaries come from an evaluation run)
    @app.get("/rubric/items")
    def rubric_items():
        return RUBRIC

    @app.get("/rubric/queue")
    def rubric_queue(rater: str = Query(..., pattern=r"^[A-Za-z0-9._-]{1,40}$")):
        if not rubric_sample.exists():
            return {"total": 0, "remaining": [], "done": 0}
        sample = json.loads(rubric_sample.read_text())
        done = svc().store.labelled_summaries(rater)
        return {"total": len(sample), "done": len(done), "remaining": [s for s in sample if s["summary_id"] not in done]}

    @app.post("/rubric/labels")
    def rubric_label(body: LabelIn):
        if set(body.values) != set(ITEMS):
            raise HTTPException(422, f"values must contain exactly {ITEMS}")
        svc().store.put_labels(body.rater, body.summary_id, dict(body.values), body.note)
        return {"saved": True}

    return app




def get_app() -> FastAPI:
    """uvicorn aml.app.api:get_app --factory"""
    return create_app()
