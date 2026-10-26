"""Load the IBM AML (HI-Small) files into canonical tables.

Conventions that other modules rely on:
  * txn_id is "TXN-" + 1-based data-row number in the source CSV, zero padded to 7 digits.
    The CSV is NOT sorted by time, so txn_id order is not time order. The id is stable as
    long as the source file is unchanged (the loader records a sha256 of the file).
  * account id is "<bank_id>-<account number>" with bank_id as an unpadded integer, because
    the same account number can appear at more than one bank.
  * Ground-truth labels (is_laundering, attempt_id, typology) live only in the parquet tables.
    They are never written to Neo4j, so the agent cannot read them.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

TX_COLS = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amount_received",
           "receiving_currency", "amount_paid", "payment_currency", "payment_format", "is_laundering"]
NATURAL_KEY = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amount_received",
               "receiving_currency", "amount_paid", "payment_currency", "payment_format"]
TXN_PREFIX = "TXN-"


def make_txn_id(row_number: int) -> str:
    """row_number is 1-based."""
    return f"{TXN_PREFIX}{row_number:07d}"


def account_id(bank: pd.Series, acct: pd.Series) -> pd.Series:
    return bank.astype("int64").astype(str) + "-" + acct.astype(str)


def read_transactions(path: Path) -> pd.DataFrame:
    """Read the transactions CSV. The header repeats 'Account', so names are assigned by position."""
    df = pd.read_csv(path, skiprows=1, names=TX_COLS,
                     dtype={"from_bank": str, "to_bank": str, "from_acct": str, "to_acct": str})
    df["ts"] = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
    df["from_bank"] = df["from_bank"].astype("int64")
    df["to_bank"] = df["to_bank"].astype("int64")
    df.insert(0, "txn_id", [make_txn_id(i) for i in range(1, len(df) + 1)])
    df["from_id"] = account_id(df["from_bank"], df["from_acct"])
    df["to_id"] = account_id(df["to_bank"], df["to_acct"])
    df["ts_epoch"] = (df["ts"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    return df


def parse_patterns(text: str) -> pd.DataFrame:
    """Parse the patterns file into one row per transaction line.

    attempt_id is the 0-based order of 'BEGIN LAUNDERING ATTEMPT' blocks. typology is the
    lower-cased name after the dash. Returns columns attempt_id, typology + the transaction columns.
    """
    rows, attempt, typ = [], -1, None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            attempt += 1
            typ = line.split(" - ", 1)[1].split(":", 1)[0].strip().lower()
        elif not line or line.startswith("END LAUNDERING"):
            continue
        else:
            if typ is None:
                raise ValueError("transaction line before any BEGIN LAUNDERING ATTEMPT header")
            parts = line.split(",")
            if len(parts) != len(TX_COLS):
                raise ValueError(f"expected {len(TX_COLS)} fields, got {len(parts)}: {line!r}")
            rows.append([attempt, typ, *parts])
    df = pd.DataFrame(rows, columns=["attempt_id", "typology", *TX_COLS])
    df["ts"] = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
    df["from_bank"] = df["from_bank"].astype("int64")
    df["to_bank"] = df["to_bank"].astype("int64")
    for c in ("amount_received", "amount_paid"):
        df[c] = df[c].astype(float)
    df["is_laundering"] = df["is_laundering"].astype(int)
    return df


def join_patterns(tx: pd.DataFrame, patterns: pd.DataFrame) -> pd.DataFrame:
    """Return (attempt_id, typology, txn_id). Raises if any pattern row fails to match exactly one transaction."""
    right = tx[["txn_id", *NATURAL_KEY]]
    if right.duplicated(NATURAL_KEY, keep=False).any():
        # Duplicate source rows exist (9 in HI-Small). Only a problem if a pattern row lands on one.
        dup_keys = right[right.duplicated(NATURAL_KEY, keep=False)][NATURAL_KEY].drop_duplicates()
        hit = patterns.merge(dup_keys, on=NATURAL_KEY)
        if len(hit):
            raise ValueError(f"{len(hit)} pattern rows match duplicated transaction rows; join is ambiguous")
    j = patterns.merge(right.drop_duplicates(NATURAL_KEY), on=NATURAL_KEY, how="left")
    if j["txn_id"].isna().any():
        raise ValueError(f"{int(j['txn_id'].isna().sum())} pattern rows have no matching transaction")
    if j["txn_id"].duplicated().any():
        raise ValueError("a transaction appears in more than one laundering attempt")
    return j[["attempt_id", "typology", "txn_id"]].reset_index(drop=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_accounts(path: Path) -> pd.DataFrame:
    ac = pd.read_csv(path, dtype=str)
    ac = ac.rename(columns={"Bank Name": "bank_name", "Bank ID": "bank_id", "Account Number": "acct",
                            "Entity ID": "entity_id", "Entity Name": "entity_name"})
    ac["bank_id"] = ac["bank_id"].astype("int64")
    ac["id"] = account_id(ac["bank_id"], ac["acct"])
    return ac.drop_duplicates("id")


def build_account_table(tx: pd.DataFrame, accounts_file: pd.DataFrame) -> pd.DataFrame:
    """One row per account that appears in a transaction, with bank/entity attributes when known."""
    ids = pd.concat([tx["from_id"], tx["to_id"]]).drop_duplicates().rename("id").to_frame()
    out = ids.merge(accounts_file[["id", "bank_id", "bank_name", "entity_id", "entity_name"]], on="id", how="left")
    missing = out["bank_id"].isna()
    out.loc[missing, "bank_id"] = out.loc[missing, "id"].str.split("-").str[0].astype("int64")
    out["bank_id"] = out["bank_id"].astype("int64")
    return out


def account_labels(tx: pd.DataFrame, start=None, end=None) -> pd.Series:
    """Account is positive if it sends or receives a laundering transaction with start <= ts < end."""
    m = tx["is_laundering"] == 1
    if start is not None:
        m &= tx["ts"] >= pd.Timestamp(start)
    if end is not None:
        m &= tx["ts"] < pd.Timestamp(end)
    return pd.Series(sorted(set(tx.loc[m, "from_id"]) | set(tx.loc[m, "to_id"])), name="id")


def write_import_csvs(tx: pd.DataFrame, accounts: pd.DataFrame, out_dir: Path) -> None:
    """Write neo4j-admin import files. Observable fields only: no labels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes = accounts.rename(columns={"id": "id:ID(Account)"})
    nodes[":LABEL"] = "Account"
    nodes.to_csv(out_dir / "accounts.csv", index=False)
    rels = pd.DataFrame({
        ":START_ID(Account)": tx["from_id"], ":END_ID(Account)": tx["to_id"],
        "txn_id": tx["txn_id"],
        "amount:double": tx["amount_paid"], "currency": tx["payment_currency"],
        "amount_received:double": tx["amount_received"], "receiving_currency": tx["receiving_currency"],
        "payment_format": tx["payment_format"],
        "timestamp:datetime": tx["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ts_epoch:long": tx["ts_epoch"],
        ":TYPE": "TRANSFER",
    })
    rels.to_csv(out_dir / "transfers.csv", index=False)
