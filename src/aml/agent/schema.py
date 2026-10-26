"""What the investigator agent must return, and the envelope that records how a run ended."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from aml.mcp_server.inputs import AccountId, TxnId

Typology = Literal["fan-in", "fan-out", "cycle", "scatter-gather", "gather-scatter", "bipartite", "stack", "random",
                   "none_identified"]
CITATION_RE = re.compile(r"\[(TXN-\d{7}(?:\s*,\s*TXN-\d{7})*)\]")
TXN_RE = re.compile(r"TXN-\d{7}")


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Alert(_M):
    account_id: AccountId
    alert_time: str = Field(description="ISO 8601 UTC; also the data horizon of the tools")
    model_score: float = Field(ge=0, le=1)


class Evidence(_M):
    statement: str = Field(min_length=3, max_length=400)
    txn_ids: list[TxnId] = Field(min_length=1, max_length=30)


class SuspectedTypology(_M):
    typology: Typology
    reasoning: str = Field(min_length=3, max_length=800, description="Why this typology fits, or why none was identified")
    evidence: list[Evidence] = Field(default_factory=list, max_length=8)


class TimelineEvent(_M):
    timestamp: str = Field(description="ISO 8601 UTC taken from a tool result")
    description: str = Field(min_length=3, max_length=300)
    txn_ids: list[TxnId] = Field(min_length=1, max_length=10)


class Counterparty(_M):
    account_id: AccountId
    why_of_interest: str = Field(min_length=3, max_length=300)
    txn_ids: list[TxnId] = Field(min_length=1, max_length=10)


class ScoreFactor(_M):
    feature: str = Field(max_length=60)
    meaning: str = Field(max_length=200)
    direction: Literal["raises score", "lowers score"]


class ModelScoreSection(_M):
    score: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    factors: list[ScoreFactor] = Field(default_factory=list, max_length=8)
    comment: str = Field(default="", max_length=400)


class Recommendation(_M):
    action: Literal["escalate", "close", "needs_more_information"]
    reasoning: str = Field(min_length=10, max_length=800)


class CaseReport(_M):
    alert: Alert
    suspected_typology: SuspectedTypology
    timeline: list[TimelineEvent] = Field(default_factory=list, max_length=15)
    counterparties_of_interest: list[Counterparty] = Field(default_factory=list, max_length=8)
    model_score: ModelScoreSection
    recommendation: Recommendation
    confidence: Literal["low", "medium", "high"]
    confidence_reason: str = Field(min_length=3, max_length=400)
    case_summary: str = Field(min_length=20, max_length=3500,
                              description="Plain English. Every sentence stating a fact about transfers ends with a citation like [TXN-0000123] or [TXN-0000123, TXN-0000456].")

    @field_validator("case_summary")
    @classmethod
    def _citations_wellformed(cls, v: str) -> str:
        # any bracket that mentions TXN must be a well-formed citation list
        for m in re.finditer(r"\[[^\]]*TXN[^\]]*\]", v):
            if not CITATION_RE.fullmatch(m.group(0)):
                raise ValueError(f"malformed citation {m.group(0)!r}; use [TXN-0000123] or [TXN-0000123, TXN-0000456]")
        return v


RunStatus = Literal["completed", "failed_tool_budget", "failed_timeout", "failed_invalid_output", "failed_model_error",
                    "failed_tool_error"]


class AgentRun(BaseModel):
    """Envelope stored for every alert, successful or not."""
    model_config = ConfigDict(extra="forbid")
    alert: Alert
    status: RunStatus
    failure_detail: str | None = None
    report: CaseReport | None = None
    tool_calls: int = 0
    tool_call_log: list[dict] = Field(default_factory=list)
    trace: list[dict] = Field(default_factory=list, description="the full conversation: model text, tool calls and tool results")
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    model_id: str | None = None


def all_cited_ids(report: CaseReport) -> set[str]:
    """Every txn_id the report cites anywhere (structured fields and summary)."""
    ids = set(TXN_RE.findall(report.case_summary))
    for e in report.suspected_typology.evidence:
        ids.update(e.txn_ids)
    for t in report.timeline:
        ids.update(t.txn_ids)
    for c in report.counterparties_of_interest:
        ids.update(c.txn_ids)
    return ids
