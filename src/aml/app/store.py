"""SQLite store for cached cases, analyst decisions and rubric labels. Nothing here holds ground-truth labels."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
  alert_id TEXT PRIMARY KEY, investigator TEXT NOT NULL, run_json TEXT NOT NULL,
  citations_json TEXT, structured_issues_json TEXT, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, alert_id TEXT NOT NULL,
  decision TEXT NOT NULL CHECK (decision IN ('approve','reject','escalate')),
  note TEXT NOT NULL DEFAULT '', analyst TEXT NOT NULL, system_recommendation TEXT, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS decisions_alert ON decisions(alert_id);
CREATE TABLE IF NOT EXISTS rubric_labels (
  rater TEXT NOT NULL, summary_id TEXT NOT NULL, item TEXT NOT NULL, value INTEGER NOT NULL CHECK (value IN (0,1)),
  note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, PRIMARY KEY (rater, summary_id, item));
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Store:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)

    def _run(self, sql: str, args: tuple = (), many: bool = False):
        with self._lock:
            cur = self._db.execute(sql, args)
            self._db.commit()
            return cur.fetchall() if many else cur

    # ---- cases
    def get_case(self, alert_id: str) -> dict | None:
        r = self._run("SELECT * FROM cases WHERE alert_id=?", (alert_id,), many=True)
        if not r:
            return None
        r = r[0]
        return {"alert_id": alert_id, "investigator": r["investigator"], "run": json.loads(r["run_json"]),
                "citations": json.loads(r["citations_json"]) if r["citations_json"] else None,
                "structured_issues": json.loads(r["structured_issues_json"] or "[]"), "created_at": r["created_at"]}

    def put_case(self, alert_id: str, investigator: str, run: dict, citations: dict | None, structured_issues: list[str]) -> None:
        self._run("INSERT OR REPLACE INTO cases VALUES (?,?,?,?,?,?)",
                  (alert_id, investigator, json.dumps(run, default=str), json.dumps(citations, default=str) if citations else None,
                   json.dumps(structured_issues), now()))

    def case_ids(self) -> set[str]:
        return {r[0] for r in self._run("SELECT alert_id FROM cases", many=True)}

    # ---- decisions
    def add_decision(self, alert_id: str, decision: str, note: str, analyst: str, system_recommendation: str | None) -> int:
        cur = self._run("INSERT INTO decisions (alert_id, decision, note, analyst, system_recommendation, created_at) VALUES (?,?,?,?,?,?)",
                        (alert_id, decision, note, analyst, system_recommendation, now()))
        return cur.lastrowid

    def decisions(self, alert_id: str) -> list[dict]:
        return [dict(r) for r in self._run("SELECT * FROM decisions WHERE alert_id=? ORDER BY id", (alert_id,), many=True)]

    def latest_decisions(self) -> dict[str, str]:
        rows = self._run("SELECT alert_id, decision FROM decisions WHERE id IN (SELECT MAX(id) FROM decisions GROUP BY alert_id)", many=True)
        return {r["alert_id"]: r["decision"] for r in rows}

    # ---- rubric labels
    def put_labels(self, rater: str, summary_id: str, values: dict[str, int], note: str = "") -> None:
        for item, v in values.items():
            self._run("INSERT OR REPLACE INTO rubric_labels VALUES (?,?,?,?,?,?)", (rater, summary_id, item, int(v), note, now()))

    def labels(self, rater: str | None = None) -> list[dict]:
        if rater:
            return [dict(r) for r in self._run("SELECT * FROM rubric_labels WHERE rater=?", (rater,), many=True)]
        return [dict(r) for r in self._run("SELECT * FROM rubric_labels", many=True)]

    def labelled_summaries(self, rater: str) -> set[str]:
        return {r[0] for r in self._run("SELECT DISTINCT summary_id FROM rubric_labels WHERE rater=?", (rater,), many=True)}
