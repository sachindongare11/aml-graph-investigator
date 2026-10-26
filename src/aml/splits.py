"""Snapshot and split definitions. Everything time-related lives here so tests can check it.

A snapshot is a scoring time T (00:00 UTC). At T we score every account that was active in [T-24h, T).
  features : only edges with ts < T are visible (graph features are rebuilt from those edges)
  label    : 1 if the account sent or received a laundering transaction in [T-24h, T)
  label lag: laundering labels become usable as *features* LABEL_LAG_H hours after the transaction
             (assumed confirmation delay); the community 'known launderers' feature uses only those
Train T = Sep 2..7, validation T = Sep 8..9, test T = Sep 10..11. Data after Sep 11 00:00 is never read.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

DAY = 86400
LABEL_LAG_H = 72
LOOKBACKS_H = (24, 72)


def epoch(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").timestamp())


@dataclass(frozen=True)
class Snapshot:
    split: str
    cutoff: int            # T, epoch seconds
    label_start: int       # T - 24h

    @property
    def name(self) -> str:
        return pd.Timestamp(self.cutoff, unit="s", tz="UTC").strftime("%Y%m%d")

    @property
    def label_end(self) -> int:
        return self.cutoff


def _mk(split: str, days: list[str]) -> list[Snapshot]:
    return [Snapshot(split, epoch(d), epoch(d) - DAY) for d in days]


SNAPSHOTS: list[Snapshot] = (
    _mk("train", [f"2022-09-0{d}" for d in range(2, 8)])
    + _mk("val", ["2022-09-08", "2022-09-09"])
    + _mk("test", ["2022-09-10", "2022-09-11"])
)
DATA_END = epoch("2022-09-11")   # last second any snapshot may read (exclusive)


def by_split(split: str) -> list[Snapshot]:
    return [s for s in SNAPSHOTS if s.split == split]
