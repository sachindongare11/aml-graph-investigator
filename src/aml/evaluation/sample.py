"""Alert sampling for evaluation. Labels are read here and only here; they never reach a prompt, a tool or the UI."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from aml.splits import SNAPSHOTS

ROOT = Path(__file__).resolve().parents[3]
KNOWN = ["bipartite", "cycle", "fan-in", "fan-out", "gather-scatter", "random", "scatter-gather", "stack"]


def true_typologies(alerts: pd.DataFrame, tx: pd.DataFrame, cutoffs: dict[str, int]) -> pd.Series:
    """Typology of a true-positive alert: the most common typology among the account's laundering transactions in the scored day.
    Accounts whose laundering transactions carry no typology label get 'unlabelled'. Index = alerts.index."""
    tx = tx[tx.is_laundering == 1]
    out = pd.Series("unlabelled", index=alerts.index, dtype=object)
    for snap, g in alerts[alerts.y == 1].groupby("snapshot"):
        c = cutoffs[snap]
        w = tx[(tx.ts_epoch >= c - 86400) & (tx.ts_epoch < c)]
        long = pd.concat([w.assign(id=w.from_id), w.assign(id=w.to_id)])
        long = long[long.typology.notna()]
        if len(long):
            mode = long.groupby("id")["typology"].agg(lambda s: s.value_counts().index[0])
            out.loc[g.index] = g["id"].map(mode).fillna("unlabelled")
    return out


def select_alerts(alerts: pd.DataFrame, tx: pd.DataFrame, n_tp: int, n_fp: int, seed: int,
                  cutoffs: dict[str, int] | None = None, known_only: bool = True) -> pd.DataFrame:
    """alerts: id, snapshot, score, y. Returns the sample with true_typology; true positives are spread round-robin over
    typologies, false positives are a simple random sample of the false-positive alerts."""
    cutoffs = cutoffs or {s.name: s.cutoff for s in SNAPSHOTS}
    al = alerts.reset_index(drop=True).copy()
    al["cutoff"] = al["snapshot"].map(cutoffs)
    al["true_typology"] = true_typologies(al, tx, cutoffs)
    tp = al[al.y == 1]
    if known_only:
        tp = tp[tp.true_typology.isin(KNOWN)]
    pools = {t: g.sample(frac=1, random_state=seed) for t, g in tp.groupby("true_typology")}
    picks = []
    while len(picks) < n_tp and any(len(p) for p in pools.values()):
        for t in sorted(pools):
            if len(pools[t]) and len(picks) < n_tp:
                picks.append(pools[t].iloc[0])
                pools[t] = pools[t].iloc[1:]
    fp = al[al.y == 0].sample(n=min(n_fp, int((al.y == 0).sum())), random_state=seed).assign(true_typology="none_identified")
    out = pd.concat([pd.DataFrame(picks), fp]).sample(frac=1, random_state=seed).reset_index(drop=True)
    return out
