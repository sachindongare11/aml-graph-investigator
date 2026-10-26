"""Every Cypher string the tool layer can run. Constants only: nothing is concatenated or formatted, and the
service passes values as named parameters. All queries read, and all carry the as-of ceiling `$as_of`.
"""

_WINDOW = "t.ts_epoch >= $start AND t.ts_epoch < $end AND t.ts_epoch < $as_of"
_EDGE_COLS = """t.txn_id AS txn_id, startNode(t).id AS src, endNode(t).id AS dst, t.amount AS amount,
       t.currency AS currency, t.amount_received AS amount_received, t.receiving_currency AS receiving_currency,
       t.ts_epoch AS ts, t.payment_format AS payment_format"""

SUBGRAPH_HOP1 = f"""
MATCH (a:Account {{id: $id}})-[t:TRANSFER]-(b:Account)
WHERE a <> b AND {_WINDOW}
WITH t ORDER BY t.ts_epoch DESC, t.txn_id DESC LIMIT $limit
RETURN {_EDGE_COLS}
"""

SUBGRAPH_HOP1_COUNTS = f"""
MATCH (a:Account {{id: $id}})-[t:TRANSFER]-(b:Account)
WHERE a <> b AND {_WINDOW}
RETURN count(t) AS n_edges, count(DISTINCT b.id) AS n_counterparties, min(t.ts_epoch) AS first_ts, max(t.ts_epoch) AS last_ts,
       sum(CASE WHEN startNode(t) = a THEN 1 ELSE 0 END) AS n_out, sum(CASE WHEN endNode(t) = a THEN 1 ELSE 0 END) AS n_in
"""

NEIGHBOUR_DEGREES = """
UNWIND $ids AS nid
MATCH (n:Account {id: nid})
RETURN n.id AS id, COUNT { (n)-[t:TRANSFER]-() WHERE t.ts_epoch < $as_of } AS degree
"""

SUBGRAPH_HOP2 = f"""
UNWIND $ids AS nid
MATCH (n:Account {{id: nid}})
CALL (n) {{
  MATCH (n)-[t:TRANSFER]-(m:Account)
  WHERE n <> m AND m.id <> $id AND {_WINDOW}
  WITH t ORDER BY t.ts_epoch DESC, t.txn_id DESC LIMIT $per_neighbour
  RETURN {_EDGE_COLS}
}}
RETURN txn_id, src, dst, amount, currency, amount_received, receiving_currency, ts, payment_format
"""

ACCOUNTS_INFO = """
UNWIND $ids AS id
MATCH (a:Account {id: id})
RETURN a.id AS id, a.bank_id AS bank_id, a.bank_name AS bank_name, a.entity_id AS entity_id, a.entity_name AS entity_name
"""

TRANSACTIONS_BY_ID = """
UNWIND $ids AS id
MATCH (a:Account)-[t:TRANSFER {txn_id: id}]->(b:Account)
WHERE t.ts_epoch < $as_of
RETURN t.txn_id AS txn_id, a.id AS src, b.id AS dst, t.amount AS amount, t.currency AS currency,
       t.amount_received AS amount_received, t.receiving_currency AS receiving_currency,
       t.ts_epoch AS ts, t.payment_format AS payment_format
"""

PROFILE_STATS = """
MATCH (a:Account {id: $id})-[t:TRANSFER]-(b:Account)
WHERE a <> b AND t.ts_epoch < $as_of
RETURN count(t) AS n_txns, min(t.ts_epoch) AS first_ts, max(t.ts_epoch) AS last_ts,
       sum(CASE WHEN startNode(t) = a THEN 1 ELSE 0 END) AS n_out, sum(CASE WHEN endNode(t) = a THEN 1 ELSE 0 END) AS n_in,
       count(DISTINCT CASE WHEN startNode(t) = a THEN b.id END) AS counterparties_out,
       count(DISTINCT CASE WHEN endNode(t) = a THEN b.id END) AS counterparties_in
"""

PROFILE_SELF = """
MATCH (a:Account {id: $id})-[t:TRANSFER]->(a)
WHERE t.ts_epoch < $as_of
RETURN count(t) AS n_self_transfers
"""

PROFILE_FLOWS = """
MATCH (a:Account {id: $id})-[t:TRANSFER]-(b:Account)
WHERE a <> b AND t.ts_epoch < $as_of
RETURN t.currency AS currency, startNode(t) = a AS outgoing, count(t) AS n, sum(t.amount) AS total
ORDER BY n DESC LIMIT 20
"""

PROFILE_FORMATS = """
MATCH (a:Account {id: $id})-[t:TRANSFER]-(b:Account)
WHERE a <> b AND t.ts_epoch < $as_of
RETURN t.payment_format AS payment_format, count(t) AS n
ORDER BY n DESC LIMIT 10
"""

ALL = {k: v for k, v in dict(globals()).items() if k.isupper() and not k.startswith("_") and isinstance(v, str)}
