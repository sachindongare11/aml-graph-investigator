"""Leakage controls. Each feature family is built twice, once from edges before the cutoff only and once from
a copy of the data that also contains (or has tampered with) everything at or after the cutoff. The results
must be identical. Negative controls show the tests can fail."""
import numpy as np
import pandas as pd
import pytest

from aml import splits
from aml.features import graph as gfeat
from aml.features.tabular import FEATURES_TABULAR, tabular_features
from aml.graph.db import driver_for, session_for

H, DAY = 3600, 86400


# ------------------------------------------------------------------ split configuration
def test_snapshots_are_ordered_and_label_windows_do_not_overlap():
    snaps = splits.SNAPSHOTS
    cut = [s.cutoff for s in snaps]
    assert cut == sorted(cut) and len(set(cut)) == len(cut)
    for a, b in zip(snaps, snaps[1:]):
        assert a.label_end <= b.label_start                       # label windows are disjoint
    assert all(s.label_end - s.label_start == DAY for s in snaps)


def test_splits_are_chronological_and_nothing_reads_past_the_last_cutoff():
    order = [s.split for s in splits.SNAPSHOTS]
    assert order == sorted(order, key={"train": 0, "val": 1, "test": 2}.get)
    assert max(s.cutoff for s in splits.by_split("train")) < min(s.cutoff for s in splits.by_split("val"))
    assert max(s.cutoff for s in splits.by_split("val")) < min(s.cutoff for s in splits.by_split("test"))
    assert splits.DATA_END == max(s.cutoff for s in splits.SNAPSHOTS)


def test_no_training_label_window_reaches_into_validation_or_test():
    first_val = min(s.label_start for s in splits.by_split("val"))
    assert all(s.label_end <= first_val for s in splits.by_split("train"))


# ------------------------------------------------------------------ tabular features
def _edges(n=4000, seed=0, t_max=20 * DAY):
    r = np.random.default_rng(seed)
    return pd.DataFrame({
        "ts_epoch": r.integers(0, t_max, n), "src": r.integers(0, 150, n), "dst": r.integers(0, 150, n),
        "amount": np.round(r.lognormal(6, 1.5, n), 2), "cur_paid": pd.Categorical(r.choice(["USD", "EUR"], n)),
        "cur_recv": pd.Categorical(r.choice(["USD", "EUR"], n)), "fmt": pd.Categorical(r.choice(["ACH", "Wire", "Cash"], n)),
    })


def test_tabular_features_ignore_every_edge_at_or_after_the_cutoff():
    cutoff, accounts = 10 * DAY, np.arange(150)
    e = _edges()
    clean = tabular_features(e[e.ts_epoch < cutoff].reset_index(drop=True), cutoff, accounts)
    tampered = e.copy()
    late = tampered.ts_epoch >= cutoff
    tampered.loc[late, "amount"] = 1e12
    tampered.loc[late, "src"] = (tampered.loc[late, "src"] + 7) % 150
    tampered.loc[late, "fmt"] = "Cash"
    extra = tampered[late].assign(ts_epoch=cutoff, src=3, dst=4)               # edges exactly at the cutoff
    full = pd.concat([tampered, extra], ignore_index=True)
    pd.testing.assert_frame_equal(clean, tabular_features(full, cutoff, accounts))
    assert list(clean.columns) == FEATURES_TABULAR


def test_tabular_negative_control_an_edge_just_before_the_cutoff_does_change_features():
    cutoff, accounts = 10 * DAY, np.arange(150)
    e = _edges()
    before = tabular_features(e, cutoff, accounts)
    moved = e.copy()
    moved.loc[moved.index[0], "ts_epoch"] = cutoff - 1
    moved.loc[moved.index[0], ["src", "dst"]] = [5, 6]
    moved.loc[moved.index[0], "amount"] = 12345.0
    assert not before.equals(tabular_features(moved, cutoff, accounts))


# ------------------------------------------------------------------ label lag
def _labelled():
    return pd.DataFrame({"ts_epoch": [0, 1 * DAY, 5 * DAY, 8 * DAY, 9 * DAY],
                         "from_id": list("abcde"), "to_id": list("vwxyz"), "is_laundering": [1, 1, 1, 1, 1]})


def test_known_launderers_only_use_labels_older_than_the_lag():
    cutoff = 9 * DAY
    lag = splits.LABEL_LAG_H * H
    tx = _labelled()
    known = gfeat.known_launderer_ids(tx, cutoff)
    assert known == {"a", "v", "b", "w", "c", "x"}                             # ts < cutoff - 72h = 6 days
    tampered = tx.copy()
    tampered.loc[tampered.ts_epoch >= cutoff - lag, "is_laundering"] = 0         # flip labels inside the lag
    assert gfeat.known_launderer_ids(tampered, cutoff) == known
    tampered.loc[tampered.ts_epoch == 0, "is_laundering"] = 0                    # negative control: an old label matters
    assert gfeat.known_launderer_ids(tampered, cutoff) != known


# ------------------------------------------------------------------ GDS and typology features, live
def _neo():
    try:
        with session_for("reader", database="amlleak") as s:
            s.run("RETURN 1").consume()
        return True
    except Exception:
        return False


needs_neo = pytest.mark.skipif(not _neo(), reason="Neo4j or the amlleak database is not available")
T = 100 * DAY


def _load(edges, wipe=True):
    """wipe=False appends to the existing graph. FastRP's random start vectors depend on Neo4j's internal node ids,
    so a fair before/after comparison has to keep the existing nodes (and their ids) in place."""
    drv = driver_for("pipeline")
    with drv.session(database="amlleak") as s:
        if wipe:
            s.run("MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS").consume()
        s.run("CREATE CONSTRAINT account_id IF NOT EXISTS FOR (a:Account) REQUIRE a.id IS UNIQUE").consume()
        s.run("CREATE RANGE INDEX transfer_ts_epoch IF NOT EXISTS FOR ()-[t:TRANSFER]-() ON (t.ts_epoch)").consume()
        s.run("""UNWIND $e AS e MERGE (a:Account {id: e.s}) MERGE (b:Account {id: e.d})
                 CREATE (a)-[:TRANSFER {txn_id: e.id, ts_epoch: e.ts, amount: 1.0}]->(b)""", e=edges).consume()
    drv.close()


def _edge_list(extra=False):
    e, n = [], [0]

    def add(s, d, ts):
        n[0] += 1
        e.append({"s": f"1-{s}", "d": f"1-{d}", "id": f"X{n[0]:05d}", "ts": int(ts)})

    for a, b in [("A1", "A2"), ("A2", "A3"), ("A3", "A4"), ("A4", "A5"), ("A5", "A1"), ("A1", "A6")]:
        add(a, b, T - 3 * DAY + len(e) * H)
    add("B1", "B2", T - 2 * DAY); add("C1", "C2", T - DAY); add("C2", "C3", T - DAY + H)
    for k in range(5): add(f"S{k}", "A2", T - 2 * H + k)                         # in-window fan-in already before T
    if extra:                                                                    # everything below happens at or after T
        for a, b in [("A1", "B1"), ("A3", "C1"), ("A6", "NEW1"), ("NEW1", "NEW2")]: add(a, b, T + 5)
        for k in range(8): add(f"Z{k}", "A4", T + 10 + k)                         # a fan-in that forms after T
        add("A2", "A3", T)                                                       # exactly at the cutoff
    return e


@needs_neo
def test_gds_features_are_unchanged_by_edges_at_or_after_the_cutoff():
    pipeline = lambda: session_for("pipeline", database="amlleak")
    base = _edge_list(extra=False)
    expected = gfeat.expected_projection_size(pd.DataFrame({"ts_epoch": [x["ts"] for x in base], "from_id": [x["s"] for x in base],
                                                           "to_id": [x["d"] for x in base]}), T)
    _load(base)
    clean = gfeat.compute_graph_features(pipeline, T, {"1-B1"}, expected=expected)
    _load([x for x in _edge_list(extra=True) if x["ts"] >= T], wipe=False)
    dirty = gfeat.compute_graph_features(pipeline, T, {"1-B1"}, expected=expected)      # same expectation, bigger database
    assert set(clean.index) == set(dirty.index) and not any(i.startswith(("1-NEW", "1-Z")) for i in dirty.index)
    pd.testing.assert_frame_equal(clean.sort_index(), dirty.sort_index(), check_exact=False, rtol=1e-5)
    assert clean.loc["1-A1", "g_wcc_size"] == 6 + 5                                      # A1..A6 plus the five S senders
    assert clean.loc["1-B2", "g_comm_known_others"] == 1                                  # B1 is a known launderer


@needs_neo
def test_gds_negative_control_a_projection_without_the_cutoff_is_caught():
    base = _edge_list(extra=False)
    expected = gfeat.expected_projection_size(pd.DataFrame({"ts_epoch": [x["ts"] for x in base], "from_id": [x["s"] for x in base],
                                                           "to_id": [x["d"] for x in base]}), T)
    _load(_edge_list(extra=True))
    pipeline = lambda: session_for("pipeline", database="amlleak")
    with pytest.raises(AssertionError, match="leaked"):
        gfeat.compute_graph_features(pipeline, T + 100, set(), expected=expected, with_embeddings=False)  # cutoff moved past the late edges


def test_graph_projection_queries_filter_on_the_cutoff():
    for q in (gfeat.PROJECT_DIRECTED, gfeat.PROJECT_UNDIRECTED):
        assert "t.ts_epoch < $cutoff" in q


@needs_neo
def test_typology_features_ignore_edges_at_or_after_the_cutoff():
    from aml.features.typology import typology_features
    reader = lambda: session_for("reader", database="amlleak")
    _load(_edge_list(extra=False))
    clean = typology_features(reader, T, workers=1)
    _load([x for x in _edge_list(extra=True) if x["ts"] >= T], wipe=False)
    dirty = typology_features(reader, T, workers=1)
    assert "1-A4" not in dirty["ty_fan_in"].dropna().index                              # the late fan-in at A4 is invisible
    pd.testing.assert_frame_equal(clean.sort_index(), dirty.sort_index())
    assert clean["ty_fan_in"].get("1-A2", 0) >= 5                                        # and the early one at A2 is visible
