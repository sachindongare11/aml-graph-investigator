"""Rubric labelling page: label summaries with the same rubric the LLM judge uses (used for judge-human agreement)."""
import streamlit as st

from aml.ui import render
from aml.ui.client import ApiClient, ApiError

api: ApiClient = st.session_state.setdefault("api", ApiClient())
st.title("Rubric labelling")
st.caption("Rate each case summary on the five items below. Answer from what is shown: the summary and the transactions it cites. "
           "Your labels are compared with an LLM judge using Cohen's kappa; the judge is only used if agreement is high enough.")
rater = st.sidebar.text_input("Your rater id", key="rater", placeholder="e.g. sachin").strip()
if not rater:
    st.info("Enter a rater id in the sidebar to begin.")
    st.stop()
try:
    items = api.rubric_items()
    q = api.rubric_queue(rater)
except Exception as e:
    st.error(f"Cannot reach the API: {e}")
    st.stop()
if q["total"] == 0:
    st.info("No summaries to label yet. They are created by the evaluation run (`make eval`).")
    st.stop()
st.progress(q["done"] / q["total"], text=f"{q['done']} of {q['total']} labelled")
if not q["remaining"]:
    st.success("All summaries are labelled. Thank you.")
    st.stop()

s = q["remaining"][0]
st.subheader(f"Summary {q['done'] + 1} of {q['total']}")
c = st.columns(4)
c[0].markdown(f"**Typology**\n\n`{s['typology']}`")
c[1].markdown(f"**Recommendation**\n\n{s['recommendation']}")
c[2].markdown(f"**Confidence**\n\n{s['confidence']}")
c[3].markdown(f"**Model score**\n\n{s['score']:.4f}")
st.markdown("**Case summary**")
with st.container(border=True):
    st.markdown(render.escape_md(s["summary"]))
with st.expander("Cited transactions (from the database)", expanded=True):
    for line in s.get("cited", []):
        st.text(line)
with st.expander("Model factors and tool evidence"):
    for line in s.get("context", []):
        st.text(line)

st.markdown("**Rubric**")
answers = {}
for key, definition in items.items():
    v = st.radio(f"{key.replace('_', ' ').capitalize()}: {definition}", ["Yes", "No"], index=None, horizontal=True, key=f"{s['summary_id']}_{key}")
    answers[key] = None if v is None else int(v == "Yes")
note = st.text_input("Note (optional)", key=f"note_{s['summary_id']}", max_chars=500)
if st.button("Save and next", disabled=any(v is None for v in answers.values()), type="primary"):
    try:
        api.rubric_label(rater, s["summary_id"], answers, note)
        st.rerun()
    except ApiError as e:
        st.error(str(e))
