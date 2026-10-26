"""Shared model definitions and the assembled snapshot dataset (used by training and explanation scripts)."""
from pathlib import Path

import pandas as pd

from aml.features.graph import DEFAULTS, EMB_COLS, GRAPH_SCALARS, LABEL_DERIVED
from aml.features.tabular import FEATURES_TABULAR
from aml.features.typology import TY_COLS
from aml.splits import SNAPSHOTS

ROOT = Path(__file__).resolve().parents[3]
FEAT = ROOT / "data" / "processed" / "features"
DOCS = ROOT / "docs"
SEEDS = [0, 1, 2]
N_BOOT = 1000
BUDGETS = [0.001, 0.005, 0.01]
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=50, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, n_estimators=800, n_jobs=4, verbose=-1)

MODELS = {
    "A": FEATURES_TABULAR,
    "C": FEATURES_TABULAR + GRAPH_SCALARS,
    "B": FEATURES_TABULAR + GRAPH_SCALARS + EMB_COLS,
    "D": FEATURES_TABULAR + GRAPH_SCALARS + EMB_COLS + TY_COLS,
    "B-nolabel": FEATURES_TABULAR + [c for c in GRAPH_SCALARS if c not in LABEL_DERIVED] + EMB_COLS,
}


def load() -> pd.DataFrame:
    parts = []
    for s in SNAPSHOTS:
        n = s.name
        lab = pd.read_parquet(FEAT / f"labels_{n}.parquet").set_index("id")
        tab = pd.read_parquet(FEAT / f"tab_{n}.parquet")
        g = pd.read_parquet(FEAT / f"graph_{n}.parquet").reindex(lab.index)
        for c, v in DEFAULTS.items():
            g[c] = g[c].fillna(v)
        ty = pd.read_parquet(FEAT / f"ty_{n}.parquet").reindex(lab.index).fillna(0)
        parts.append(pd.concat([lab, tab.reindex(lab.index), g.astype("float32"), ty.astype("float32")], axis=1).reset_index())
    df = pd.concat(parts, ignore_index=True)
    df["acct"] = pd.factorize(df["id"])[0]
    return df




FEATURE_DOC = {
    "o24_cnt": "number of outgoing transfers in the 24h before the alert time (self-transfers excluded)",
    "i24_cnt": "number of incoming transfers in the last 24h",
    "o24_amt_sum": "log of total amount sent in the last 24h", "i24_amt_sum": "log of total amount received in the last 24h",
    "o24_amt_max": "log of the largest amount sent in the last 24h", "i24_amt_max": "log of the largest amount received in the last 24h",
    "o24_amt_mean": "log of the mean amount sent in the last 24h", "i24_amt_mean": "log of the mean amount received in the last 24h",
    "o24_cp": "distinct accounts paid in the last 24h", "i24_cp": "distinct accounts that paid this account in the last 24h",
    "n24": "all transfers in the last 24h, either direction",
    "round_share24": "share of last-24h transfers whose amount is a multiple of 100",
    "xcur_share24": "share of last-24h transfers where sent and received currencies differ",
    "night_share24": "share of last-24h transfers made between 00:00 and 06:00",
    "ach_share24": "share of last-24h transfers paid by ACH",
    "n_formats24": "number of different payment formats used in the last 24h",
    "n_cur24": "number of different currencies used in the last 24h",
    "peak_hour_cnt24": "most transfers in any single hour of the last 24h",
    "tod_mean24": "average hour of day of last-24h transfers",
    "self24": "self-transfers (reinvestments) in the last 24h",
    "o72_cnt": "outgoing transfers in the last 72h", "i72_cnt": "incoming transfers in the last 72h",
    "o72_amt_sum": "log of total sent in the last 72h", "i72_amt_sum": "log of total received in the last 72h",
    "o72_cp": "distinct accounts paid in the last 72h", "i72_cp": "distinct payers in the last 72h",
    "oall_cnt": "all outgoing transfers since the data starts", "iall_cnt": "all incoming transfers since the data starts",
    "oall_amt_sum": "log of all amount ever sent", "iall_amt_sum": "log of all amount ever received",
    "age_h": "hours since the account's first transfer", "active_days": "number of distinct days with activity",
    "o24_cp_ratio": "distinct payees divided by outgoing transfers in the last 24h",
    "i24_cp_ratio": "distinct payers divided by incoming transfers in the last 24h",
    "net_flow24": "net inflow share in the last 24h: (in - out) / (in + out)",
    "pass_through24": "how closely money in matches money out in the last 24h (1 = identical)",
    "out_in_ratio24": "outgoing divided by incoming transfer count in the last 24h",
    "g_wcc_size": "size of the connected group of accounts this account belongs to",
    "g_comm_size": "size of its Louvain community (tightly linked group of accounts)",
    "g_pagerank": "PageRank: how much money flow routes through this account relative to the network",
    "g_deg_in": "distinct accounts that have ever paid it", "g_deg_out": "distinct accounts it has ever paid",
    "g_comm_known_others": "other accounts in its community with a confirmed laundering transaction at least 72h old",
    "g_comm_known_share": "that count divided by community size",
}
