"""Analyst page: alert queue, case summary with verified citations, evidence graph, model factors, decisions."""
import re

import pandas as pd
import streamlit as st

from aml.ui import render
from aml.ui.client import ApiClient, ApiError

api: ApiClient = st.session_state.setdefault("api", ApiClient())
qp = st.query_params
STATUS_BADGE = {"escalate": ":red[ESCALATE]", "close": ":green[CLOSE]", "needs_more_information": ":orange[NEEDS MORE INFORMATION]"}
CONF_BADGE = {"high": ":green[high]", "medium": ":orange[medium]", "low": ":red[low]"}

try:
    health = api.health()
except Exception as e:                                  # the API is the only dependency of this page
    st.error(f"Cannot reach the API at {api.base}: {e}")
    st.stop()

# ------------------------------------------------------------------ queue (sidebar)
with st.sidebar:
    st.header("Alert queue")
    st.text_input("Analyst name", key="analyst", placeholder="your name")
    first = api.alerts(limit=1)
    snap = st.selectbox("Scoring run", ["all"] + first["snapshots"])
    status = st.selectbox("Status", ["all", "pending", "approved", "rejected", "escalated"])
    min_score = st.slider("Minimum score", 0.0, 1.0, 0.0, 0.05)
    page = st.number_input("Page", min_value=1, value=1, step=1)
    res = api.alerts(snapshot=None if snap == "all" else snap, status=None if status == "all" else status,
                     min_score=min_score or None, limit=20, offset=(page - 1) * 20)
    st.caption(f"{res['total']:,} alerts · threshold {res['threshold']:.4f} · investigator: {health['investigator']}")
    if res["items"]:
        df = pd.DataFrame(res["items"])[["account_id", "snapshot", "model_score", "status"]]
        sel = st.dataframe(df, hide_index=True, on_select="rerun", selection_mode="single-row", width="stretch")
        if sel.selection.rows:
            picked = res["items"][sel.selection.rows[0]]["alert_id"]
            if qp.get("alert") != picked:
                qp["alert"] = picked
                qp.pop("txn", None)
                st.rerun()

alert_id = qp.get("alert") or (res["items"][0]["alert_id"] if res["items"] else None)
if not alert_id:
    st.info("No alerts match the filters.")
    st.stop()

# ------------------------------------------------------------------ case
st.title("Case review")
try:
    with st.spinner("Investigating (first view of an alert takes a few seconds)…"):
        case = api.case(alert_id)
except ApiError as e:
    st.error(str(e))
    st.stop()
run = case["run"]
alert = run["alert"]
report = run.get("report")
top = st.columns([3, 2, 2, 2])
top[0].markdown("**Account**")
top[0].code(alert["account_id"], language=None)
top[1].metric("Model score (C)", f"{alert['model_score']:.4f}", help=f"Alert threshold {res['threshold']:.4f}")
top[2].markdown(f"**Alert time**\n\n{alert['alert_time']}")
if report:
    top[3].markdown(f"**Recommendation**\n\n{STATUS_BADGE[report['recommendation']['action']]}  \nConfidence: {CONF_BADGE[report['confidence']]}")
else:
    top[3].error(f"Investigation failed: {run['status']}")
    st.warning(run.get("failure_detail") or "")

# transaction panel opened from a citation
txn = qp.get("txn")
if txn:
    with st.container(border=True):
        st.subheader(f"Transaction {txn}")
        try:
            t = api.transaction(alert_id, txn)
            c = st.columns(4)
            c[0].metric("Amount", f"{t['amount']:,.2f} {render.unwrap(t['currency'])}")
            c[1].markdown(f"**From**\n\n`{render.unwrap(t['src'])}`")
            c[2].markdown(f"**To**\n\n`{render.unwrap(t['dst'])}`")
            c[3].markdown(f"**When / how**\n\n{render.unwrap(t['timestamp'])} · {render.unwrap(t['payment_format'])}")
        except ApiError as e:
            st.error(str(e))
        if st.button("Close transaction panel"):
            qp.pop("txn", None)
            st.rerun()

if not report:
    st.stop()

tab_sum, tab_graph, tab_score, tab_typ, tab_trace = st.tabs(["Case summary", "Evidence graph", "Model score", "Typology and timeline", "Tool calls"])

# ------------------------------------------------------------------ summary with verification
with tab_sum:
    cit = case.get("citations")
    if cit:
        m = cit["metrics"]
        c = st.columns(4)
        c[0].metric("Cited IDs that exist", "-" if m["txn_id_validity"] is None else f"{m['txn_id_validity']:.0%}")
        c[1].metric("Claims matching the database", "-" if m["claim_match_rate"] is None else f"{m['claim_match_rate']:.0%}")
        c[2].metric("Sentences fully verified", "-" if m["sentence_pass_rate"] is None else f"{m['sentence_pass_rate']:.0%}")
        c[3].metric("Contradicted / unsupported", f"{m['n_contradicted']} / {m['n_unsupported']}")
        st.caption("Each sentence below was checked against Neo4j by a deterministic checker: ✅ verified · 💬 interpretation · 🟡 not checked · ⚠️ unsupported · ❌ contradicted. Click a transaction ID (opens in a new tab) or pick it from the list below the summary.")
        for s in cit["sentences"]:
            st.markdown(f"{render.STATUS_ICON[s['status']]} {render.sentence_md(s['text'], alert_id)}")
            if s["issues"]:
                st.caption("  \n".join(f"↳ {i}" for i in s["issues"]))
        ids = sorted(set(re.findall(r"TXN-\d{7}", report["case_summary"])))
        if ids:
            choice = st.pills("Open a cited transaction", ids, key=f"pill_{alert_id}")
            if choice and qp.get("txn") != choice:
                qp["txn"] = choice
                st.rerun()
    st.divider()
    st.markdown("**Recommendation**")
    st.write(report["recommendation"]["reasoning"])
    st.caption(f"Confidence {report['confidence']}: {report['confidence_reason']}")
    if case["structured_issues"]:
        st.warning("Checks on the structured fields found problems:\n\n" + "\n".join(f"- {i}" for i in case["structured_issues"]))

# ------------------------------------------------------------------ graph
with tab_graph:
    c = st.columns(3)
    hours = c[0].slider("Window before the alert (hours)", 6, 168, 72, key="g_hours")
    hops = c[1].radio("Hops", [1, 2], horizontal=True, key="g_hops")
    cap = c[2].slider("Max edges", 10, 200, 120, key="g_cap")
    try:
        sub = api.subgraph(alert_id, hours, hops, cap)
    except ApiError as e:
        st.error(str(e))
        sub = None
    if sub:
        sm = sub["summary"]
        st.caption(f"{sm['n_edges_returned']} edges shown · {sm.get('n_hop1_edges_in_window', 0)} transfers in the window"
                   + (" · truncated: oldest edges dropped" if sm.get("truncated") else "") + " · orange edges are cited in the case summary")
        cited = set(re.findall(r"TXN-\d{7}", report["case_summary"]))
        # st.iframe embeds this HTML as-is. It is safe here because render.graph_html uses only validated ids and escaped text
        # (tests/test_ui.py feeds it hostile database values), never free text from the database or from a model.
        st.iframe(render.graph_html(sub, cited, alert["account_id"]), height=540)
        st.markdown("**Account details** (text from the database, shown as plain text)")
        for card in sub["accounts"][:4]:
            st.text(f"{render.unwrap(card['account_id'])}  |  bank: {render.unwrap(card['bank_name'])}  |  entity: {render.unwrap(card['entity_name'])}")
        rows = [{"cited": e["txn_id"] in cited, "txn_id": e["txn_id"], "from": render.unwrap(e["src"]), "to": render.unwrap(e["dst"]),
                 "amount": e["amount"], "currency": render.unwrap(e["currency"]), "time (UTC)": render.unwrap(e["timestamp"]),
                 "format": render.unwrap(e["payment_format"]), "hop": e.get("hop")} for e in sub["edges"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ------------------------------------------------------------------ score
with tab_score:
    sc = api.score(alert_id)
    if not sc.get("available"):
        st.info(sc.get("reason", "No score available."))
    else:
        c = st.columns(3)
        c[0].metric("Score", f"{sc['score']:.4f}")
        c[1].metric("Alert threshold", f"{sc['threshold']:.4f}")
        c[2].metric("Percentile among scored accounts", f"{sc['percentile_among_scored_accounts']:.1%}")
        st.caption(sc["what_the_score_means"])
        if sc.get("explanation_available"):
            f = pd.DataFrame(sc["top_features"])
            st.bar_chart(f.set_index("feature")["shap_log_odds"], horizontal=True)
            st.dataframe(f[["feature", "meaning", "value", "shap_log_odds", "pushes"]], hide_index=True, width="stretch")
            st.caption(sc["explanation_note"])
        else:
            st.info(sc["explanation_note"])

# ------------------------------------------------------------------ typology and timeline
with tab_typ:
    ty = report["suspected_typology"]
    st.markdown(f"**Suspected typology:** `{ty['typology']}`")
    st.write(ty["reasoning"])
    for ev in ty["evidence"]:
        st.markdown("- " + render.sentence_md(ev["statement"] + " [" + ", ".join(ev["txn_ids"]) + "]", alert_id))
    st.markdown("**Timeline**")
    if report["timeline"]:
        st.dataframe(pd.DataFrame([{"time (UTC)": t["timestamp"], "event": t["description"], "txn_ids": ", ".join(t["txn_ids"])} for t in report["timeline"]]),
                     hide_index=True, width="stretch")
    else:
        st.caption("No transfers in the 24 hours before the alert.")
    st.markdown("**Counterparties of interest**")
    for cp in report["counterparties_of_interest"]:
        st.markdown(f"- `{cp['account_id']}`: {render.escape_md(cp['why_of_interest'])} " + ", ".join(cp["txn_ids"]))
    st.markdown("**Model factors**")
    for fct in report["model_score"]["factors"]:
        st.markdown(f"- `{fct['feature']}` ({fct['direction']}): {render.escape_md(fct['meaning'])}")

with tab_trace:
    st.caption(f"Investigator: {case['investigator']} · {run['tool_calls']} tool calls · {run['seconds']} s · tokens in/out {run['input_tokens']}/{run['output_tokens']}")
    if run["tool_call_log"]:
        st.dataframe(pd.DataFrame(run["tool_call_log"]), hide_index=True, width="stretch")

# ------------------------------------------------------------------ decision
st.divider()
st.subheader("Your decision")
st.caption("Nothing here takes any action outside this tool. Review the evidence first: the system's recommendation is advice, not a finding.")
note = st.text_area("Note (optional)", max_chars=2000, key=f"note_{alert_id}")
cols = st.columns(4)
for col, (label, key) in zip(cols, (("✅ Approve recommendation", "approve"), ("❌ Reject recommendation", "reject"), ("⬆️ Escalate", "escalate"))):
    if col.button(label, key=f"{key}_{alert_id}", width="stretch"):
        who = (st.session_state.get("analyst") or "").strip()
        if not who:
            st.error("Enter your name in the sidebar first.")
        else:
            try:
                api.decide(alert_id, key, note, who)
                st.success(f"Recorded: {key}")
            except ApiError as e:
                st.error(str(e))
hist = api.decisions(alert_id)
if hist:
    st.dataframe(pd.DataFrame(hist)[["created_at", "analyst", "decision", "system_recommendation", "note"]], hide_index=True, width="stretch")
