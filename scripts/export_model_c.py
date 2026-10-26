"""Export Model C artifacts for the MCP server: labels-free scores, threshold, SHAP top features.

  python -I scripts/export_model_c.py

Writes into data/artifacts/ (the only model data the MCP server reads):
  model_c_scores.parquet  id, snapshot, cutoff, score          (test snapshots, every scored account)
  model_c_shap.parquet    id, snapshot, score, base_value, top_features (JSON text)
  model_c_meta.json       threshold + rule, feature docs, snapshot cutoffs
Labels never enter this directory. The evaluation labels live in data/processed/.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from aml.models.common import FEATURE_DOC, MODELS, ROOT, load
from aml.splits import SNAPSHOTS

spec = importlib.util.spec_from_file_location("train_models", ROOT / "scripts" / "train_models.py")
tm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tm)

OUT = ROOT / "data" / "artifacts"
OUT.mkdir(parents=True, exist_ok=True)
cols = MODELS["C"]
df = load()
model = tm.train(df, cols, 0, "C")                           # cached; trained earlier with identical settings
cut = {s.name: s.cutoff for s in SNAPSHOTS}

va = df[df.split == "val"]
thr = float(np.quantile(model.predict_proba(va[cols])[:, 1], 0.99))
te = df[df.split == "test"].reset_index(drop=True)
te["score"] = model.predict_proba(te[cols])[:, 1]
te["cutoff"] = te["snapshot"].map(cut)
te[["id", "snapshot", "cutoff", "score"]].to_parquet(OUT / "model_c_scores.parquet", index=False)

explainer = shap.TreeExplainer(model)
rng = np.random.default_rng(0)
keep = set()
for _, idx in te.groupby("snapshot").indices.items():
    keep |= set(idx[np.argsort(-te.score.to_numpy()[idx])[: int(0.03 * len(idx))]])
keep |= set(rng.choice(len(te), 3000, replace=False))
keep = np.array(sorted(keep))
sub = te.iloc[keep]
sv = explainer.shap_values(sub[cols])
sv = sv[1] if isinstance(sv, list) else sv
base = float(np.ravel(explainer.expected_value)[-1])
rows = []
for r in range(len(sub)):
    order = np.argsort(-np.abs(sv[r]))[:8]
    rows.append({"id": sub.iloc[r]["id"], "snapshot": sub.iloc[r]["snapshot"], "score": float(sub.iloc[r]["score"]), "base_value": base,
                 "top_features": json.dumps([{"feature": cols[i], "value": float(sub.iloc[r][cols[i]]), "shap": float(sv[r, i])}
                                             for i in order])})
pd.DataFrame(rows).to_parquet(OUT / "model_c_shap.parquet", index=False)
(OUT / "model_c_meta.json").write_text(json.dumps({
    "model": "C", "description": "LightGBM on transaction/account features plus graph scalars (no embeddings)",
    "threshold": thr, "threshold_rule": "99th percentile of Model C scores on the validation snapshots",
    "snapshots": cut, "shap_base_value_is_log_odds": True, "shap_rows": len(rows),
    "feature_doc": {c: FEATURE_DOC[c] for c in cols}}, indent=1))
alerts = te[te.score >= thr]
print("threshold", round(thr, 4), "| test rows", len(te), "| alerts", len(alerts), alerts.groupby("snapshot").size().to_dict(),
      "| true positives among alerts", int(alerts.y.sum()), "| shap rows", len(rows))
te[te.score >= thr][["id", "snapshot", "score", "y"]].to_parquet(ROOT / "data/processed/alerts_model_c_test.parquet", index=False)
missing = [c for c in cols if c not in FEATURE_DOC]
assert not missing, missing
