"""Input models for the five tools. Every field is constrained; unknown fields are rejected.

No field accepts free text: identifiers match a fixed pattern, dates are datetimes, counts are bounded integers.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

MAX_RANGE_DAYS = 14
MAX_TXN_IDS = 50
MAX_EDGES = 200

AccountId = Annotated[str, StringConstraints(pattern=r"^[0-9]{1,7}-[0-9A-Za-z]{1,12}$", max_length=20)]
TxnId = Annotated[str, StringConstraints(pattern=r"^TXN-[0-9]{7}$", max_length=11)]


def _utc(d: datetime) -> datetime:
    return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc)


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _Window(_Base):
    start: datetime
    end: datetime

    @model_validator(mode="after")
    def _window_ok(self):
        s, e = _utc(self.start), _utc(self.end)
        if e <= s:
            raise ValueError("end must be after start")
        if (e - s).days > MAX_RANGE_DAYS or (e - s).total_seconds() > MAX_RANGE_DAYS * 86400:
            raise ValueError(f"date range must not exceed {MAX_RANGE_DAYS} days")
        return self

    @property
    def start_epoch(self) -> int:
        return int(_utc(self.start).timestamp())

    @property
    def end_epoch(self) -> int:
        return int(_utc(self.end).timestamp())


class SubgraphArgs(_Window):
    account_id: AccountId
    hops: int = Field(default=1, ge=1, le=2)
    max_edges: int = Field(default=100, ge=1, le=MAX_EDGES)


class TypologyArgs(_Window):
    account_id: AccountId


class ScoreArgs(_Base):
    account_id: AccountId


class ProfileArgs(_Base):
    account_id: AccountId


class TransactionsArgs(_Base):
    txn_ids: list[TxnId] = Field(min_length=1, max_length=MAX_TXN_IDS)

    @field_validator("txn_ids")
    @classmethod
    def _unique(cls, v):
        if len(set(v)) != len(v):
            raise ValueError("txn_ids must be unique")
        return v
