"""Build canonical parquet tables and neo4j-admin import CSVs from the raw Kaggle files.
Usage: python -I scripts/prepare_data.py data/raw data/processed data/import
"""
import json, sys
from pathlib import Path
from aml import data

raw, proc, imp = (Path(a) for a in sys.argv[1:4])
proc.mkdir(parents=True, exist_ok=True)
tx = data.read_transactions(raw / "HI-Small_Trans.csv")
pat = data.parse_patterns((raw / "HI-Small_Patterns.txt").read_text())
pmap = data.join_patterns(tx, pat)
tx = tx.merge(pmap, on="txn_id", how="left")
tx["attempt_id"] = tx["attempt_id"].astype("Int64")
acc = data.build_account_table(tx, data.read_accounts(raw / "HI-Small_accounts.csv"))
tx.to_parquet(proc / "transactions.parquet", index=False)
pmap.to_parquet(proc / "pattern_map.parquet", index=False)
acc.to_parquet(proc / "accounts.parquet", index=False)
data.write_import_csvs(tx, acc, imp)
meta = {"source_sha256": data.file_sha256(raw / "HI-Small_Trans.csv"), "n_txn": len(tx), "n_accounts": len(acc),
        "n_pattern_rows": len(pmap), "n_laundering_unlabelled_typology": int(((tx.is_laundering == 1) & tx.typology.isna()).sum())}
(proc / "meta.json").write_text(json.dumps(meta, indent=1))
print(meta)
