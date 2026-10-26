"""Train Models A, B, C (and the extra comparison D), evaluate on the test period, and explain Model B.

  python -I scripts/train_models.py

A  transaction/account features only
C  A + graph scalars (component, community, PageRank, degree, community known-launderer share)
B  C + FastRP embeddings                         <- headline comparison is A vs B
D  B + typology-match features (extra, not in the original spec)
B-nolabel  B without the two label-derived community features (sensitivity check)

Training uses train snapshots, early stopping uses validation snapshots, and the test snapshots are scored once.
Same hyperparameters for every model. Bootstrap = cluster bootstrap over accounts (an account that appears in both
test snapshots is resampled as one unit), with the same draws for every model so differences are paired.
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score

from aml.features.graph import EMB_COLS

ROOT = Path(__file__).resolve().parents[1]
from aml.models.common import (BUDGETS, DOCS, FEAT, MODELS, N_BOOT, PARAMS, SEEDS, load)  # noqa: E402

CACHE = ROOT / "data" / "processed" / "models"


def train(df, cols, seed, name):
    """Trains one model, or loads it if this exact (name, seed, feature list, params) was trained before."""
    import hashlib
    import pickle
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(json.dumps([cols, PARAMS, seed, len(df)], sort_keys=True).encode()).hexdigest()[:10]
    path = CACHE / f"{name}_seed{seed}_{key}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    tr, va = df[df.split == "train"], df[df.split == "val"]
    m = lgb.LGBMClassifier(**PARAMS, random_state=seed)
    m.fit(tr[cols], tr.y, eval_set=[(va[cols], va.y)], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(60, verbose=False)])
    path.write_bytes(pickle.dumps(m))
    return m


def weighted_ap(y_sorted, w_sorted):
    wy = w_sorted * y_sorted
    tp, seen = np.cumsum(wy), np.cumsum(w_sorted)
    tot = wy.sum()
    prec = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)     # leading rows can carry zero weight in a draw
    return float((prec * wy).sum() / tot) if tot > 0 else float("nan")


class Bootstrap:
    """Cluster bootstrap over accounts. Draw i is regenerated from seed + i on demand (a stored copy of every
    draw would need gigabytes), so every statistic and every model sees identical draws and differences are paired."""

    def __init__(self, acct, n=N_BOOT, seed=123):
        self.acct, self.n_acct, self.n, self.seed = acct, int(acct.max()) + 1, n, seed

    def draws(self):
        for i in range(self.n):
            rng = np.random.default_rng(self.seed + i)
            yield np.bincount(rng.integers(0, self.n_acct, self.n_acct), minlength=self.n_acct)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def topk_mask(df, score, frac):
    """Top `frac` of rows by score within each snapshot (the alert budget is per scoring run)."""
    m = np.zeros(len(df), bool)
    for _, idx in df.groupby("snapshot").indices.items():
        k = max(1, int(round(frac * len(idx))))
        m[idx[np.argsort(-score[idx])[:k]]] = True
    return m


def evaluate(df, scores, boot, label):
    """df/scores for one evaluation set. Returns metrics with bootstrap CIs and the per-draw arrays for deltas."""
    y = df.y.to_numpy()
    order = np.argsort(-scores)
    ys = y[order]
    acct_sorted = df.acct.to_numpy()[order]
    out = {"n_rows": int(len(df)), "n_pos": int(y.sum()), "prevalence": float(y.mean())}
    out["pr_auc"] = float(average_precision_score(y, scores))
    draws = {}
    draws["pr_auc"] = np.array([weighted_ap(ys, c[acct_sorted].astype(np.float64)) for c in boot.draws()])
    out["pr_auc_ci"] = ci(draws["pr_auc"])
    for f in BUDGETS:
        sel = topk_mask(df, scores, f)
        tp = (sel & (y == 1))
        r = lambda w, tp=tp: (w * tp).sum() / (w * y).sum()
        p = lambda w, tp=tp, sel=sel: (w * tp).sum() / (w * sel).sum()
        acct = df.acct.to_numpy()
        for name, fn in (("recall", r), ("precision", p)):
            draws[f"{name}@{f}"] = np.array([fn(c[acct].astype(np.float64)) for c in boot.draws()])
            out[f"{name}@{f}"] = float(fn(np.ones(len(df))))
            out[f"{name}@{f}_ci"] = ci(draws[f"{name}@{f}"])
        out[f"alerts@{f}"] = int(sel.sum())
    return out, draws


def main():
    t0 = time.time()
    df = load()
    print("rows", df.groupby("split").size().to_dict(), "positives", df.groupby("split").y.sum().to_dict(), flush=True)
    results, preds, models = {}, {}, {}
    for name, cols in MODELS.items():
        per_seed = []
        for seed in SEEDS:
            m = train(df, cols, seed, name)
            te = df[df.split == "test"]
            per_seed.append({"seed": seed, "best_iteration": int(m.best_iteration_ or m.n_estimators),
                             "test_pr_auc": float(average_precision_score(te.y, m.predict_proba(te[cols])[:, 1])),
                             "val_pr_auc": float(m.best_score_["valid_0"]["average_precision"])})
            if seed == SEEDS[0]:
                models[name] = m
        results[name] = {"n_features": len(cols), "seeds": per_seed}
        print(name, [round(s["test_pr_auc"], 4) for s in per_seed], round(time.time() - t0), "s", flush=True)

    # ---- primary models (seed 0) on val and test
    out = {"params": PARAMS, "seeds": SEEDS, "n_bootstrap": N_BOOT, "budgets": BUDGETS, "models": results, "evaluation": {}}
    draws_all = {}
    for split in ("val", "test"):
        d = df[df.split == split].reset_index(drop=True)
        boot = Bootstrap(d.acct.to_numpy())
        score = {}
        for name, cols in MODELS.items():
            score[name] = models[name].predict_proba(d[cols])[:, 1]
            preds.setdefault(name, []).append(pd.Series(score[name], index=d.index))
        out["evaluation"][split] = {}
        draws_all[split] = {}
        for name in MODELS:
            out["evaluation"][split][name], draws_all[split][name] = evaluate(d, score[name], boot, f"{split}/{name}")
        # paired differences against A
        out["evaluation"][split]["deltas_vs_A"] = {}
        for name in MODELS:
            if name == "A":
                continue
            delta = {}
            for k in draws_all[split]["A"]:
                dd = draws_all[split][name][k] - draws_all[split]["A"][k]
                est = out["evaluation"][split][name][k] - out["evaluation"][split]["A"][k]
                delta[k] = {"delta": float(est), "ci": ci(dd), "p_improve": float((dd > 0).mean())}
            out["evaluation"][split]["deltas_vs_A"][name] = delta
        # B vs C and D vs B
        for a, b in (("C", "B"), ("B", "D"), ("B-nolabel", "B")):
            dd = draws_all[split][b]["pr_auc"] - draws_all[split][a]["pr_auc"]
            out["evaluation"][split][f"delta_{b}_minus_{a}"] = {
                "delta": float(out["evaluation"][split][b]["pr_auc"] - out["evaluation"][split][a]["pr_auc"]), "ci": ci(dd)}
        print(split, {n: round(out["evaluation"][split][n]["pr_auc"], 4) for n in MODELS}, flush=True)
        if split == "test":
            d_test, score_test = d, score

    # ---- sensitivity: test rows whose account was never positive in an earlier snapshot
    seen_pos = set(df[(df.split != "test") & (df.y == 1)].id)
    d = d_test
    fresh = ~d.id.isin(seen_pos)
    out["evaluation"]["test_unseen_accounts"] = {"n_pos": int(d.y[fresh].sum()), "n_rows": int(fresh.sum()),
                                                 "share_of_test_positives": float(d.y[fresh].sum() / d.y.sum())}
    for name in ("A", "C", "B", "D"):
        sub = d[fresh].reset_index(drop=True)
        sub["acct"] = pd.factorize(sub.id)[0]
        bt = Bootstrap(sub.acct.to_numpy())
        out["evaluation"]["test_unseen_accounts"][name], _ = evaluate(sub, score_test[name][fresh.to_numpy()], bt, name)

    # ---- save predictions and the production threshold (99th percentile of validation scores of Model B)
    va = df[df.split == "val"].reset_index(drop=True)
    thr = float(np.quantile(models["B"].predict_proba(va[MODELS["B"]])[:, 1], 0.99))
    out["model_b_threshold"] = {"rule": "99th percentile of Model B scores on the validation snapshots", "value": thr}
    pred = pd.concat([df[df.split == "test"][["id", "snapshot", "split", "y"]].reset_index(drop=True),
                      pd.DataFrame({f"score_{n}": score_test[n] for n in MODELS})], axis=1)
    pred.to_parquet(ROOT / "data/processed/predictions_test.parquet", index=False)

    # ---- SHAP for Model B (TreeExplainer)
    cols = MODELS["B"]
    explainer = shap.TreeExplainer(models["B"])
    rng = np.random.default_rng(0)
    samp = d_test.iloc[rng.choice(len(d_test), 60000, replace=False)]
    sv = explainer.shap_values(samp[cols])
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(0), index=cols)
    emb_total = imp[EMB_COLS].sum()
    glob = imp.drop(EMB_COLS).sort_values(ascending=False)
    glob["fastrp_embedding (32 dims, summed)"] = emb_total
    out["shap_global_model_b"] = {k: float(v) for k, v in glob.sort_values(ascending=False).head(25).items()}
    # per-account explanations for the alert set: top 3% by score in each test snapshot plus 3,000 random others
    sc = pd.Series(score_test["B"], index=d_test.index)
    keep = set()
    for _, idx in d_test.groupby("snapshot").indices.items():
        keep |= set(idx[np.argsort(-sc.to_numpy()[idx])[: int(0.03 * len(idx))]])
    keep |= set(rng.choice(len(d_test), 3000, replace=False))
    keep = np.array(sorted(keep))
    sub = d_test.iloc[keep]
    sv2 = explainer.shap_values(sub[cols])
    sv2 = sv2[1] if isinstance(sv2, list) else sv2
    base = float(np.ravel(explainer.expected_value)[-1])
    emb_idx = [cols.index(c) for c in EMB_COLS]
    rows = []
    non_emb = [i for i in range(len(cols)) if i not in set(emb_idx)]
    for r in range(len(sub)):
        contrib = [(cols[i], float(sub.iloc[r][cols[i]]), float(sv2[r, i])) for i in non_emb]
        contrib.append(("fastrp_embedding", float("nan"), float(sv2[r, emb_idx].sum())))
        contrib.sort(key=lambda t: -abs(t[2]))
        rows.append({"id": sub.iloc[r]["id"], "snapshot": sub.iloc[r]["snapshot"], "score": float(sc.iloc[keep[r]]),
                     "base_value": base, "top_features": [{"feature": f, "value": v, "shap": s} for f, v, s in contrib[:8]]})
    pd.DataFrame(rows).to_parquet(ROOT / "data/processed/shap_top_model_b.parquet", index=False)
    out["shap_rows_saved"] = len(rows)
    models["B"].booster_.save_model(str(ROOT / "data/processed/model_b.txt"))
    models["A"].booster_.save_model(str(ROOT / "data/processed/model_a.txt"))

    DOCS.mkdir(exist_ok=True)
    (DOCS / "model_eval.json").write_text(json.dumps(out, indent=1, default=float))
    (DOCS / "model_eval.md").write_text(render(out))
    print(render(out))
    print("total", round(time.time() - t0), "s")


def f(x, p=3):
    return f"{x:.{p}f}"


def fci(v, c, p=3):
    return f"{v:.{p}f} [{c[0]:.{p}f}, {c[1]:.{p}f}]"


def render(o):
    ev = o["evaluation"]
    L = ["# Classifier evaluation", "",
         "Generated by `scripts/train_models.py`. Snapshots: train T = Sep 2-7, validation Sep 8-9, test Sep 10-11 "
         "(each scores the accounts active in the 24 hours before T). Same LightGBM settings for all models; "
         "cluster bootstrap over accounts, 1,000 draws, 95% intervals; differences are paired.", ""]
    te = ev["test"]
    L += ["## Headline: PR-AUC on the test period", "",
          f"Prevalence {te['A']['prevalence']:.4f} ({te['A']['n_pos']} positive rows of {te['A']['n_rows']:,}).", "",
          "| Model | features | PR-AUC (95% CI) | change vs A (95% CI) |", "|---|---|---|---|"]
    for n in ("A", "C", "B", "D", "B-nolabel"):
        dl = "" if n == "A" else fci(te["deltas_vs_A"][n]["pr_auc"]["delta"], te["deltas_vs_A"][n]["pr_auc"]["ci"])
        L.append(f"| {n} | {o['models'][n]['n_features']} | {fci(te[n]['pr_auc'], te[n]['pr_auc_ci'])} | {dl} |")
    L.append("")
    for a, b, lab in (("C", "B", "What the embeddings add (B minus C)"), ("B-nolabel", "B", "What the community known-launderer features add (B minus B-nolabel)"),
                      ("B", "D", "What typology features add (D minus B)")):
        d = te[f"delta_{b}_minus_{a}"]
        L.append(f"- {lab}: {fci(d['delta'], d['ci'])}")
    L += ["", "## Alert budget", "", "Top x% of accounts by score within each scoring run, pooled over the two test runs.", "",
          "| Model | budget | alerts | recall (95% CI) | precision (95% CI) |", "|---|---|---|---|---|"]
    for n in ("A", "C", "B", "D"):
        for b in o["budgets"]:
            L.append(f"| {n} | {100 * b:g}% | {te[n][f'alerts@{b}']:,} | {fci(te[n][f'recall@{b}'], te[n][f'recall@{b}_ci'])} | "
                     f"{fci(te[n][f'precision@{b}'], te[n][f'precision@{b}_ci'])} |")
    L += ["", "## Validation period", "", "| Model | PR-AUC (95% CI) |", "|---|---|"]
    for n in ("A", "C", "B", "D", "B-nolabel"):
        L.append(f"| {n} | {fci(ev['val'][n]['pr_auc'], ev['val'][n]['pr_auc_ci'])} |")
    u = ev["test_unseen_accounts"]
    L += ["", "## Test rows for accounts never positive before the test period", "",
          f"{u['n_pos']} of the test positives ({100 * u['share_of_test_positives']:.0f}%) are accounts that were never positive in train or validation. "
          "This subset removes any benefit from recognising repeat offenders.", "",
          "| Model | PR-AUC (95% CI) | recall@1% | precision@1% |", "|---|---|---|---|"]
    for n in ("A", "C", "B", "D"):
        L.append(f"| {n} | {fci(u[n]['pr_auc'], u[n]['pr_auc_ci'])} | {f(u[n]['recall@0.01'])} | {f(u[n]['precision@0.01'])} |")
    L += ["", "## Seed variation (test PR-AUC)", "", "| Model | seed 0 | seed 1 | seed 2 |", "|---|---|---|---|"]
    for n in ("A", "C", "B", "D", "B-nolabel"):
        L.append(f"| {n} | " + " | ".join(f(s['test_pr_auc'], 4) for s in o["models"][n]["seeds"]) + " |")
    L += ["", "## Model B: global SHAP importance (mean |SHAP|, 60k test rows)", "", "| feature | mean abs SHAP |", "|---|---|"]
    for k, v in o["shap_global_model_b"].items():
        L.append(f"| {k} | {v:.4f} |")
    L += ["", f"Model B alert threshold: {o['model_b_threshold']['value']:.4f} ({o['model_b_threshold']['rule']}).", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
