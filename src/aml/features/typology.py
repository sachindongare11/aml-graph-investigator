"""Typology-match features (Model D only): the Cypher typology queries run over [cutoff-96h, cutoff)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

import pandas as pd

from aml.graph.typologies import TypologyParams, run_typology

TY_COLS = ["ty_fan_in", "ty_fan_out", "ty_gather_scatter", "ty_sg_origin", "ty_sg_member"]
WINDOW_H = 96
MIN_DEGREE = 3


def typology_features(session_factory: Callable, cutoff: int, workers: int = 4) -> pd.DataFrame:
    start = datetime.fromtimestamp(cutoff - WINDOW_H * 3600, timezone.utc)
    end = datetime.fromtimestamp(cutoff, timezone.utc)      # exclusive: nothing at or after the cutoff is read
    base = dict(start=start, end=end, window_hours=WINDOW_H, min_degree=MIN_DEGREE, limit=1_000_000, max_txns=1)
    out: dict[str, dict[str, float]] = {c: {} for c in TY_COLS}
    with session_factory() as s:
        for name, col in (("fan_in", "ty_fan_in"), ("fan_out", "ty_fan_out"), ("gather_scatter", "ty_gather_scatter")):
            for r in run_typology(s, name, TypologyParams(**base), workers=workers, session_factory=session_factory)["rows"]:
                out[col][r["anchor"]] = max(out[col].get(r["anchor"], 0), r["score"])
        rows = run_typology(s, "scatter_gather", TypologyParams(**base), workers=workers,
                            session_factory=session_factory)["rows"]
    for r in rows:
        out["ty_sg_origin"][r["anchor"]] = max(out["ty_sg_origin"].get(r["anchor"], 0), r["score"])
        for a in r["accounts"]:
            out["ty_sg_member"][a] = max(out["ty_sg_member"].get(a, 0), r["score"])
    return pd.DataFrame({c: pd.Series(v, dtype="float32") for c, v in out.items()})
