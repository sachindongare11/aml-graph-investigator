"""Transaction and account features (Model A). Pure functions of (edges, cutoff): an edge with
ts_epoch >= cutoff is never read, which tests/test_leakage.py checks by tampering with such edges.

`edges` columns: ts_epoch, src, dst (integer account codes), amount, cur_paid, cur_recv, fmt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

H = 3600


def _side(e: pd.DataFrame, key: str, other: str, prefix: str, with_cp: bool = True) -> pd.DataFrame:
    g = e.groupby(key, sort=False)
    out = pd.DataFrame({
        f"{prefix}_cnt": g.size(),
        f"{prefix}_amt_sum": np.log1p(g["amount"].sum()),
        f"{prefix}_amt_max": np.log1p(g["amount"].max()),
        f"{prefix}_amt_mean": np.log1p(g["amount"].mean()),
    })
    if with_cp:
        out[f"{prefix}_cp"] = g[other].nunique()
    return out


def tabular_features(edges: pd.DataFrame, cutoff: int, accounts: np.ndarray) -> pd.DataFrame:
    """One row per account code in `accounts`, indexed by account code."""
    e = edges[edges["ts_epoch"] < cutoff]          # the only place edges are selected
    ns = e[e["src"] != e["dst"]]
    parts = []

    # ---- last 24h: the activity being scored
    w = ns[ns["ts_epoch"] >= cutoff - 24 * H]
    parts += [_side(w, "src", "dst", "o24"), _side(w, "dst", "src", "i24")]
    allw = e[e["ts_epoch"] >= cutoff - 24 * H]
    long = pd.concat([allw.assign(acct=allw["src"]), allw.assign(acct=allw["dst"])], ignore_index=True)
    long = long[long["src"] != long["dst"]].assign(
        hour=lambda d: d["ts_epoch"] // H,
        tod=lambda d: (d["ts_epoch"] % 86400) // H,
        rnd=lambda d: (d["amount"] % 100 == 0).astype(np.int8),
        xcur=lambda d: (d["cur_paid"] != d["cur_recv"]).astype(np.int8),
        ach=lambda d: (d["fmt"] == "ACH").astype(np.int8),
    )
    long["night"] = (long["tod"] < 6).astype(np.int8)
    lg = long.groupby("acct", sort=False)
    parts.append(pd.DataFrame({
        "n24": lg.size(), "round_share24": lg["rnd"].mean(), "xcur_share24": lg["xcur"].mean(),
        "night_share24": lg["night"].mean(), "ach_share24": lg["ach"].mean(),
        "n_formats24": lg["fmt"].nunique(), "n_cur24": lg["cur_paid"].nunique(),
        "peak_hour_cnt24": long.groupby(["acct", "hour"], sort=False).size().groupby("acct", sort=False).max(),
        "tod_mean24": lg["tod"].mean(),
    }))
    selfw = allw[allw["src"] == allw["dst"]]
    parts.append(pd.DataFrame({"self24": selfw.groupby("src", sort=False).size()}))

    # ---- last 72h
    w72 = ns[ns["ts_epoch"] >= cutoff - 72 * H]
    parts += [_side(w72, "src", "dst", "o72").drop(columns=["o72_amt_max", "o72_amt_mean"]),
              _side(w72, "dst", "src", "i72").drop(columns=["i72_amt_max", "i72_amt_mean"])]

    # ---- all history before the cutoff
    g_o, g_i = ns.groupby("src", sort=False), ns.groupby("dst", sort=False)
    first = pd.concat([g_o["ts_epoch"].min(), g_i["ts_epoch"].min()], axis=1).min(axis=1)
    days = pd.concat([ns[["src", "ts_epoch"]].rename(columns={"src": "acct"}),
                      ns[["dst", "ts_epoch"]].rename(columns={"dst": "acct"})]).assign(d=lambda d: d["ts_epoch"] // 86400)
    parts.append(pd.DataFrame({
        "oall_cnt": g_o.size(), "iall_cnt": g_i.size(),
        "oall_amt_sum": np.log1p(g_o["amount"].sum()), "iall_amt_sum": np.log1p(g_i["amount"].sum()),
        "age_h": (cutoff - first) / H,
        "active_days": days.groupby("acct", sort=False)["d"].nunique(),
    }))

    df = pd.concat(parts, axis=1).reindex(accounts)
    zero_fill = [c for c in df.columns if c.endswith(("_cnt", "_cp", "_amt_sum")) or c in
                 ("n24", "self24", "peak_hour_cnt24", "active_days")]
    df[zero_fill] = df[zero_fill].fillna(0)
    df["o24_cp_ratio"] = df["o24_cp"] / df["o24_cnt"].clip(lower=1)
    df["i24_cp_ratio"] = df["i24_cp"] / df["i24_cnt"].clip(lower=1)
    o_amt, i_amt = np.expm1(df["o24_amt_sum"]), np.expm1(df["i24_amt_sum"])
    df["net_flow24"] = (i_amt - o_amt) / (o_amt + i_amt + 1)
    lo, hi = np.minimum(o_amt, i_amt), np.maximum(o_amt, i_amt)
    df["pass_through24"] = np.where(hi > 0, lo / hi.where(hi > 0, 1), 0)
    df["out_in_ratio24"] = df["o24_cnt"] / (df["i24_cnt"] + 1)
    return df[FEATURES_TABULAR].astype("float32")


FEATURES_TABULAR = [
    "o24_cnt", "o24_amt_sum", "o24_amt_max", "o24_amt_mean", "o24_cp",
    "i24_cnt", "i24_amt_sum", "i24_amt_max", "i24_amt_mean", "i24_cp",
    "n24", "round_share24", "xcur_share24", "night_share24", "ach_share24", "n_formats24", "n_cur24",
    "peak_hour_cnt24", "tod_mean24", "self24",
    "o72_cnt", "o72_amt_sum", "o72_cp", "i72_cnt", "i72_amt_sum", "i72_cp",
    "oall_cnt", "iall_cnt", "oall_amt_sum", "iall_amt_sum", "age_h", "active_days",
    "o24_cp_ratio", "i24_cp_ratio", "net_flow24", "pass_through24", "out_in_ratio24",
]
