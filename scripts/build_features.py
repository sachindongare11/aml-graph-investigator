"""Build per-snapshot feature tables. Resumable: finished pieces are skipped.

  python -I scripts/build_features.py [--only tab|graph|typology]

Outputs data/processed/features/{tab,graph,ty}_<snapshot>.parquet and labels_<snapshot>.parquet
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from aml.features.graph import compute_graph_features, expected_projection_size, known_launderer_ids
from aml.features.tabular import tabular_features
from aml.features.typology import typology_features
from aml.graph.db import session_for
from aml.splits import DATA_END, SNAPSHOTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "features"
OUT.mkdir(parents=True, exist_ok=True)
only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None

tx = pd.read_parquet(ROOT / "data/processed/transactions.parquet",
                     columns=["ts_epoch", "from_id", "to_id", "amount_paid", "payment_currency",
                              "receiving_currency", "payment_format", "is_laundering"])
tx = tx[tx["ts_epoch"] < DATA_END].reset_index(drop=True)      # the tail after Sep 11 is never loaded
ids = pd.Index(pd.concat([tx["from_id"], tx["to_id"]]).unique())
edges = pd.DataFrame({
    "ts_epoch": tx["ts_epoch"].to_numpy(), "src": ids.get_indexer(tx["from_id"]), "dst": ids.get_indexer(tx["to_id"]),
    "amount": tx["amount_paid"].to_numpy(), "cur_paid": tx["payment_currency"].astype("category"),
    "cur_recv": tx["receiving_currency"].astype("category"), "fmt": tx["payment_format"].astype("category")})
reader = lambda: session_for("reader")
pipeline = lambda: session_for("pipeline")

for snap in SNAPSHOTS:
    n = snap.name
    t0 = time.time()
    in_label = (tx["ts_epoch"] >= snap.label_start) & (tx["ts_epoch"] < snap.label_end)
    active = np.unique(np.concatenate([edges.src[in_label], edges.dst[in_label]]))
    lab = tx[in_label & (tx["is_laundering"] == 1)]
    pos = set(lab["from_id"]) | set(lab["to_id"])
    labels = pd.DataFrame({"id": ids[active]}).assign(y=lambda d: d["id"].isin(pos).astype("int8"), snapshot=n, split=snap.split)
    labels.to_parquet(OUT / f"labels_{n}.parquet", index=False)
    if only in (None, "tab") and not (OUT / f"tab_{n}.parquet").exists():
        f = tabular_features(edges, snap.cutoff, active)
        f.index = ids[active]
        f.to_parquet(OUT / f"tab_{n}.parquet")
        print(n, "tabular", f.shape, round(time.time() - t0), "s", flush=True)
    if only in (None, "graph") and not (OUT / f"graph_{n}.parquet").exists():
        known = known_launderer_ids(tx, snap.cutoff)
        exp = expected_projection_size(tx[["ts_epoch", "from_id", "to_id"]], snap.cutoff)
        g = compute_graph_features(pipeline, snap.cutoff, known, expected=exp)
        g.to_parquet(OUT / f"graph_{n}.parquet")
        print(n, "graph", g.shape, "projection", exp, round(time.time() - t0), "s", flush=True)
    if only in (None, "typology") and not (OUT / f"ty_{n}.parquet").exists():
        ty = typology_features(reader, snap.cutoff)
        ty.to_parquet(OUT / f"ty_{n}.parquet")
        print(n, "typology", ty.shape, round(time.time() - t0), "s", flush=True)
print("done")
