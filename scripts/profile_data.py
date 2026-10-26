"""Phase 1: profile IBM AML HI-Small and check the patterns file joins to transactions.
Usage: python -I profile_data.py <raw_dir>
"""
import re, sys, json
from pathlib import Path
import pandas as pd

raw = Path(sys.argv[1])
cols = ["ts","from_bank","from_acct","to_bank","to_acct","amt_recv","cur_recv","amt_paid","cur_paid","fmt","label"]
tx = pd.read_csv(raw/"HI-Small_Trans.csv", skiprows=1, names=cols, dtype={"from_bank":str,"to_bank":str,"from_acct":str,"to_acct":str})
tx["ts"] = pd.to_datetime(tx["ts"], format="%Y/%m/%d %H:%M")
out = {}
out["rows"] = len(tx)
out["ts_min"], out["ts_max"] = str(tx.ts.min()), str(tx.ts.max())
out["days_span"] = (tx.ts.max().normalize() - tx.ts.min().normalize()).days + 1
out["laundering_rows"] = int(tx.label.sum()); out["laundering_rate"] = float(tx.label.mean())
daily = tx.groupby(tx.ts.dt.date).agg(n=("label","size"), laund=("label","sum"))
out["txn_per_day"] = {"min":int(daily.n.min()),"median":float(daily.n.median()),"max":int(daily.n.max()),"n_days":len(daily)}
out["daily"] = {str(k):[int(v.n),int(v.laund)] for k,v in daily.iterrows()}
out["currency_recv"] = tx.cur_recv.value_counts().to_dict()
out["currency_paid"] = tx.cur_paid.value_counts().to_dict()
out["cross_currency_share"] = float((tx.cur_recv!=tx.cur_paid).mean())
out["payment_format"] = tx.fmt.value_counts().to_dict()
out["laundering_by_format"] = tx.groupby("fmt").label.agg(["sum","mean"]).round(5).to_dict("index")
tx["from_id"] = tx.from_bank+"_"+tx.from_acct; tx["to_id"]=tx.to_bank+"_"+tx.to_acct
accts = pd.concat([tx.from_id,tx.to_id]).nunique()
out["distinct_accounts"] = int(accts)
out["distinct_acct_numbers_ignoring_bank"] = int(pd.concat([tx.from_acct,tx.to_acct]).nunique())
out["self_transfers"] = int((tx.from_id==tx.to_id).sum())
out["exact_duplicate_rows"] = int(tx.drop(columns=["from_id","to_id"]).duplicated().sum())
pos = set(tx.loc[tx.label==1,"from_id"])|set(tx.loc[tx.label==1,"to_id"])
out["positive_accounts"] = len(pos); out["positive_account_rate"] = len(pos)/accts
out["nulls"] = tx.isna().sum().to_dict()

# patterns
rows, attempt, typ = [], -1, None
for line in (raw/"HI-Small_Patterns.txt").read_text().splitlines():
    if line.startswith("BEGIN LAUNDERING ATTEMPT"):
        attempt += 1; typ = line.split(" - ")[1].split(":")[0].strip().lower()
    elif line.startswith("END") or not line.strip(): continue
    else:
        f = line.split(","); rows.append([attempt,typ]+f)
pt = pd.DataFrame(rows, columns=["attempt_id","typology"]+cols[:-1]+["label"])
pt["ts"] = pd.to_datetime(pt.ts, format="%Y/%m/%d %H:%M")
for c in ["amt_recv","amt_paid"]: pt[c]=pt[c].astype(float)
out["pattern_attempts"] = int(pt.attempt_id.nunique()); out["pattern_rows"] = len(pt)
out["pattern_label_values"] = pt.label.value_counts().to_dict()
out["attempts_by_typology"] = pt.groupby("typology").attempt_id.nunique().to_dict()
out["pattern_txns_by_typology"] = pt.typology.value_counts().to_dict()
out["pattern_rows_per_attempt"] = pt.groupby("attempt_id").size().describe().round(1).to_dict()

# join on the full natural key
key = ["ts","from_bank","from_acct","to_bank","to_acct","amt_recv","cur_recv","amt_paid","cur_paid","fmt"]
tx["amt_recv"]=tx.amt_recv.astype(float); tx["amt_paid"]=tx.amt_paid.astype(float)
tx = tx.reset_index().rename(columns={"index":"row_id"})
tkeys = tx.groupby(key).agg(n_tx=("row_id","size"), n_laund=("label","sum")).reset_index()
j = pt.merge(tkeys, on=key, how="left")
out["pattern_rows_unmatched"] = int(j.n_tx.isna().sum())
out["pattern_rows_matching_multiple_txns"] = int((j.n_tx>1).sum())
out["pattern_rows_matched_to_nonlaundering_txn"] = int((j.n_laund==0).sum())
out["pattern_txn_in_multiple_attempts"] = int(pt.duplicated(key).sum())
laund_keys = tx[tx.label==1].merge(pt[key].drop_duplicates(), on=key, how="left", indicator=True)
out["laundering_txns_not_in_patterns"] = int((laund_keys._merge=="left_only").sum())
# accounts file
ac = pd.read_csv(raw/"HI-Small_accounts.csv")
out["accounts_file_cols"] = list(ac.columns); out["accounts_file_rows"] = len(ac)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=str))
print(json.dumps({k:v for k,v in out.items() if k!="daily"}, indent=1, default=str))
