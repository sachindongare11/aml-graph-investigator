import pandas as pd
import pytest
from aml import data

TX_CSV = """Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering
2022/09/01 10:00,010,AAA,0020,BBB,100.00,US Dollar,100.00,US Dollar,ACH,1
2022/09/01 09:00,0020,BBB,030,CCC,95.50,Euro,100.00,US Dollar,Wire,0
2022/09/01 09:00,0020,BBB,030,CCC,95.50,Euro,100.00,US Dollar,Wire,0
2022/09/02 11:30,030,CCC,010,AAA,50.00,US Dollar,50.00,US Dollar,Cheque,1
"""
PATTERNS = """BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 2 hops
2022/09/01 10:00,010,AAA,020,BBB,100.00,US Dollar,100.00,US Dollar,ACH,1
2022/09/02 11:30,030,CCC,010,AAA,50.00,US Dollar,50.00,US Dollar,Cheque,1
END LAUNDERING ATTEMPT - CYCLE

BEGIN LAUNDERING ATTEMPT - FAN-IN:  Max 3-degree Fan-In
END LAUNDERING ATTEMPT - FAN-IN
"""


@pytest.fixture
def tx(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text(TX_CSV)
    return data.read_transactions(p)


def test_txn_ids_follow_file_order_and_are_unique(tx):
    assert tx["txn_id"].tolist() == ["TXN-0000001", "TXN-0000002", "TXN-0000003", "TXN-0000004"]


def test_duplicate_rows_get_distinct_ids(tx):
    assert tx.loc[1, "txn_id"] != tx.loc[2, "txn_id"]


def test_bank_ids_unpadded_and_account_ids_combine_bank_and_number(tx):
    assert tx.loc[0, "from_id"] == "10-AAA"
    assert tx.loc[0, "to_id"] == "20-BBB"


def test_header_with_repeated_account_column_is_handled(tx):
    assert {"from_acct", "to_acct"} <= set(tx.columns)


def test_csv_is_not_assumed_time_sorted(tx):
    assert not tx["ts"].is_monotonic_increasing


def test_parse_patterns_typology_and_attempt_ids():
    p = data.parse_patterns(PATTERNS)
    assert p["typology"].unique().tolist() == ["cycle"]
    assert p["attempt_id"].tolist() == [0, 0]


def test_join_patterns_matches_on_full_natural_key(tx):
    m = data.join_patterns(tx, data.parse_patterns(PATTERNS))
    assert m["txn_id"].tolist() == ["TXN-0000001", "TXN-0000004"]


def test_join_raises_on_unmatched_pattern_row(tx):
    bad = PATTERNS.replace("100.00,US Dollar,100.00", "101.00,US Dollar,101.00")
    with pytest.raises(ValueError, match="no matching"):
        data.join_patterns(tx, data.parse_patterns(bad))


def test_account_labels_respect_window(tx):
    full = set(data.account_labels(tx))
    assert full == {"10-AAA", "20-BBB", "30-CCC"}
    early = set(data.account_labels(tx, end="2022-09-02"))
    assert early == {"10-AAA", "20-BBB"}


def test_import_csvs_contain_no_labels(tx, tmp_path):
    no_attrs = pd.DataFrame({"id": [], "bank_id": [], "bank_name": [], "entity_id": [], "entity_name": []})
    acc = data.build_account_table(tx, no_attrs)
    data.write_import_csvs(tx, acc, tmp_path)
    header = (tmp_path / "transfers.csv").read_text().splitlines()[0].lower()
    assert "laundering" not in header and "typology" not in header and "attempt" not in header
    assert len((tmp_path / "transfers.csv").read_text().splitlines()) == 5
