"""Thin HTTP client for the API. All UI data comes through here."""
from __future__ import annotations

import os

import requests


class ApiError(RuntimeError):
    pass


class ApiClient:
    def __init__(self, base: str | None = None, timeout: float = 120):
        self.base = (base or os.environ.get("AML_API_URL", "http://localhost:8000")).rstrip("/")
        self.timeout = timeout
        self.s = requests.Session()

    def _req(self, method: str, path: str, **kw):
        r = self.s.request(method, self.base + path, timeout=self.timeout, **kw)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise ApiError(f"{r.status_code}: {detail}")
        return r.json()

    def health(self): return self._req("GET", "/health")
    def alerts(self, **params): return self._req("GET", "/alerts", params={k: v for k, v in params.items() if v not in (None, "")})
    def alert(self, alert_id): return self._req("GET", f"/alerts/{alert_id}")
    def case(self, alert_id, refresh=False): return self._req("GET", f"/alerts/{alert_id}/case", params={"refresh": refresh})
    def score(self, alert_id): return self._req("GET", f"/alerts/{alert_id}/score")
    def subgraph(self, alert_id, hours=72, hops=1, max_edges=120):
        return self._req("GET", f"/alerts/{alert_id}/subgraph", params={"hours": hours, "hops": hops, "max_edges": max_edges})
    def transaction(self, alert_id, txn_id): return self._req("GET", f"/alerts/{alert_id}/transactions/{txn_id}")
    def decide(self, alert_id, decision, note, analyst):
        return self._req("POST", f"/alerts/{alert_id}/decision", json={"decision": decision, "note": note, "analyst": analyst})
    def decisions(self, alert_id): return self._req("GET", f"/alerts/{alert_id}/decisions")
    def rubric_items(self): return self._req("GET", "/rubric/items")
    def rubric_queue(self, rater): return self._req("GET", "/rubric/queue", params={"rater": rater})
    def rubric_label(self, rater, summary_id, values, note=""):
        return self._req("POST", "/rubric/labels", json={"rater": rater, "summary_id": summary_id, "values": values, "note": note})
