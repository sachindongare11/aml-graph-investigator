"""Typology queries on handcrafted graphs with known answers (database `amltest`, run as agent_reader)."""
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from aml.graph.db import session_for
from aml.graph.typologies import TypologyParams, TypologyTimeout, run_typology
from toygraph import T0, H

START = datetime.fromtimestamp(T0 - 24 * H, timezone.utc)
END = datetime.fromtimestamp(T0 + 40 * 24 * H, timezone.utc)


def run(name, **kw):
    kw.setdefault("start", START)
    kw.setdefault("end", END)
    params = TypologyParams(**kw)
    with session_for("reader", database="amltest") as s:   # the read-only user must be able to run every query
        return run_typology(s, name, params)["rows"]


def anchors(rows):
    return {r["anchor"] for r in rows}


def ids(toy, *labels):
    return {toy.ids[l] for l in labels}


# ------------------------------------------------------------------ fan-in / fan-out
def test_fan_in_matches_only_distinct_senders_inside_window(toy_db):
    rows = run("fan_in", min_degree=5)
    # FIH: 5 senders in 40h. BIGH: 12 senders in 11h. Decoys: spread over 400h, one repeated sender, self loops.
    assert anchors(rows) == {"1-FIH", "1-BIGH"}
    fih = next(r for r in rows if r["anchor"] == "1-FIH")
    assert set(fih["txn_ids"]) == ids(toy_db, "fi1", "fi2", "fi3", "fi4", "fi5")
    assert fih["score"] == 5 and fih["truncated"] is False


@pytest.mark.parametrize("hours,expected", [(40, True), (39, False), (10, False)])
def test_fan_in_window_boundary_is_inclusive(toy_db, hours, expected):
    rows = run("fan_in", min_degree=5, window_hours=hours, anchors=["1-FIH"])
    assert (len(rows) == 1) is expected


def test_fan_in_respects_time_range(toy_db):
    rows = run("fan_in", min_degree=5, anchors=["1-FIH"], end=datetime.fromtimestamp(T0 + 25 * H, timezone.utc))
    assert rows == []   # only 3 of the 5 senders fall before the end


def test_fan_out_mirror(toy_db):
    rows = run("fan_out", min_degree=5)
    assert anchors(rows) == {"1-FOH"}
    assert set(rows[0]["txn_ids"]) == ids(toy_db, "fo1", "fo2", "fo3", "fo4", "fo5")


def test_self_transfers_are_ignored(toy_db):
    rows = run("fan_in", min_degree=4, anchors=["1-FID3"])
    assert rows and rows[0]["score"] == 4 and rows[0]["n_txns"] == 4   # 3 self loops not counted


# ------------------------------------------------------------------ cycles
def test_global_cycle_scan_finds_each_valid_cycle_once(toy_db):
    rows = run("cycle")
    by_anchor = {r["anchor"]: r for r in rows}
    assert len(rows) == 5
    # anchor in a global scan is the source of the earliest hop
    assert set(by_anchor) == {"1-CA", "1-DA", "1-S0", "1-GA", "1-MC"}
    assert {r["score"] for r in rows} == {2, 3, 6}
    assert set(by_anchor["1-DA"]["txn_ids"]) == ids(toy_db, "c3a", "c3b", "c3c")
    assert set(by_anchor["1-S0"]["txn_ids"]) == ids(toy_db, *[f"c6_{i}" for i in range(6)])


def test_cycle_rejects_wrong_order_too_slow_and_too_long(toy_db):
    for bad in ("1-EA", "1-FA", "1-Z0"):
        assert run("cycle", anchors=[bad]) == []


def test_cycle_span_of_exactly_one_window_is_included(toy_db):
    rows = run("cycle", anchors=["1-GB"])
    assert len(rows) == 1 and set(rows[0]["txn_ids"]) == ids(toy_db, "cw1", "cw2", "cw3")


@pytest.mark.parametrize("member", ["1-DA", "1-DB", "1-DC"])
def test_anchor_may_be_any_member_of_the_cycle(toy_db, member):
    rows = run("cycle", anchors=[member])
    assert len(rows) == 1 and set(rows[0]["txn_ids"]) == ids(toy_db, "c3a", "c3b", "c3c")


def test_anchored_cycle_when_anchor_is_not_at_the_earliest_hop(toy_db):
    for member in ("1-MA", "1-MB", "1-MC"):
        rows = run("cycle", anchors=[member])
        assert len(rows) == 1 and set(rows[0]["txn_ids"]) == ids(toy_db, "cr0", "cr1", "cr2")


def test_cycle_respects_time_range(toy_db):
    end = datetime.fromtimestamp(T0 + 15 * H, timezone.utc)
    # the D cycle's last hop is at 20h and the M cycle's at 40h, so both drop out; the 2-cycle and 6-cycle stay
    assert anchors(run("cycle", end=end)) == {"1-CA", "1-S0"}


# ------------------------------------------------------------------ scatter-gather
def test_scatter_gather_global_scan(toy_db):
    rows = run("scatter_gather", min_degree=4)
    assert anchors(rows) == {"1-SGA"}
    assert set(rows[0]["txn_ids"]) == ids(toy_db, *[f"sg_in{i}" for i in range(1, 5)], *[f"sg_out{i}" for i in range(1, 5)])
    assert rows[0]["accounts"][:2] == ["1-SGA", "1-SGC"]


def test_scatter_gather_counts_only_intermediates_paid_before_forwarding(toy_db):
    rows = run("scatter_gather", min_degree=3)
    assert anchors(rows) == {"1-SGA", "1-SEA", "1-SHA"}   # SDA forwards before it is paid, so it never matches
    assert next(r for r in rows if r["anchor"] == "1-SEA")["score"] == 3


def test_scatter_gather_can_be_anchored_on_the_collector_but_not_an_intermediate(toy_db):
    assert anchors(run("scatter_gather", min_degree=4, anchors=["1-SGC"])) == {"1-SGC"}
    assert run("scatter_gather", min_degree=2, anchors=["1-SGB1"]) == []


# ------------------------------------------------------------------ gather-scatter
def test_gather_scatter_requires_scatter_after_gather(toy_db):
    rows = run("gather_scatter", min_degree=4)
    assert anchors(rows) == {"1-GSH"}                      # GXH scatters first, so it is not a match
    assert set(rows[0]["txn_ids"]) == ids(toy_db, *[f"gs_in{i}" for i in range(1, 5)], *[f"gs_out{i}" for i in range(1, 5)])


# ------------------------------------------------------------------ bounds
def test_limit_is_applied(toy_db):
    assert len(run("fan_in", min_degree=2, limit=1)) == 1


def test_hub_above_edge_cap_is_flagged_truncated(toy_db):
    rows = run("fan_in", min_degree=5, anchors=["1-BIGH"], max_hub_edges=10)
    assert rows[0]["truncated"] is True and rows[0]["n_txns"] <= 10


def test_max_txns_caps_returned_ids(toy_db):
    rows = run("fan_in", min_degree=5, anchors=["1-BIGH"], max_txns=3)
    assert len(rows[0]["txn_ids"]) == 3


# ------------------------------------------------------------------ parameter validation (no database)
@pytest.mark.parametrize("bad", [
    {"anchors": ["MATCH (n) DETACH DELETE n"]}, {"anchors": ["1-A'}) RETURN 1 //"]}, {"anchors": []},
    {"anchors": ["x"] * 3}, {"window_hours": 0}, {"window_hours": 10_000}, {"min_degree": 1},
    {"limit": 0}, {"limit": 10**9}, {"max_hub_edges": 10**7},
])
def test_params_reject_bad_input(bad):
    with pytest.raises(ValidationError):
        TypologyParams(start=START, end=END, **bad)


def test_params_reject_reversed_range():
    with pytest.raises(ValidationError):
        TypologyParams(start=END, end=START)


def test_unknown_typology_is_rejected():
    with pytest.raises(ValueError):
        run_typology(None, "drop_everything", TypologyParams(start=START, end=END))


def test_database_timeout_surfaces_as_typology_timeout():
    from neo4j.exceptions import ClientError

    class Boom:
        def run(self, q, **kw):
            assert q.timeout == 2          # the limit is passed to the database, not enforced client-side
            err = ClientError("transaction timed out")
            err._neo4j_code = "Neo.ClientError.Transaction.TransactionTimedOutClientConfiguration"
            raise err

    params = TypologyParams(anchors=["1-S0"], start=START, end=END)
    with pytest.raises(TypologyTimeout):
        run_typology(Boom(), "cycle", params, timeout_s=2)


def test_scatter_gather_never_repeats_a_txn_id_when_an_intermediate_forwards_twice(toy_db):
    rows = [r for r in run("scatter_gather", min_degree=3) if r["anchor"] == "1-SHA"]
    assert len(rows) == 1
    ids = rows[0]["txn_ids"]
    assert len(ids) == len(set(ids)) == rows[0]["n_txns"] == 7                       # 3 payments in, 4 forwards (one intermediate forwards twice)
    assert set(ids) == {toy_db.ids[k] for k in ("sh_in1", "sh_in2", "sh_in3", "sh_out1", "sh_out2", "sh_out3", "sh_out1b")}
