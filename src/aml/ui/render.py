"""Pure rendering helpers for the UI (no Streamlit imports, so they can be unit-tested).

Anything that originated in the database or in a model is untrusted. Summaries are escaped so that markdown, links, images
and HTML in them cannot render; the only links in the page are the ones this module builds from TXN ids.
"""
from __future__ import annotations

import html
import json
import re
from urllib.parse import quote

TXN_RE = re.compile(r"TXN-\d{7}")
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|>~<&$:/@])")   # : / @ stop URLs and emails auto-linking
UNTRUSTED_RE = re.compile(r'<untrusted_data field="([a-z_]+)">(.*?)</untrusted_data>', re.S)

STATUS_ICON = {"verified": "✅", "non_factual": "💬", "unverified_semantic": "🟡", "unsupported": "⚠️", "contradicted": "❌"}
STATUS_TEXT = {"verified": "verified against the database", "non_factual": "interpretation or absence statement (nothing to verify)",
               "unverified_semantic": "relational claim not checked", "unsupported": "states a fact without a citation or visible evidence",
               "contradicted": "contradicted by the database"}


def escape_md(text: str) -> str:
    return _MD_SPECIAL.sub(r"\\\1", text)


def sentence_md(text: str, alert_id: str) -> str:
    """Escape a sentence and turn each TXN id into a link that opens its detail panel."""
    out, last = [], 0
    for m in TXN_RE.finditer(text):
        out.append(escape_md(text[last:m.start()]))
        out.append(f"[{m.group(0)}](?alert={quote(alert_id)}&txn={m.group(0)})")
        last = m.end()
    out.append(escape_md(text[last:]))
    return "".join(out)


def unwrap(value) -> str:
    """Plain text of a possibly <untrusted_data>-wrapped value, for display with st.text (never as markdown or HTML)."""
    if value is None:
        return "-"
    s = str(value)
    m = UNTRUSTED_RE.fullmatch(s.strip())
    return html.unescape(m.group(2)) if m else html.unescape(UNTRUSTED_RE.sub(lambda x: x.group(2), s))


def short(account_id: str, keep: int = 9) -> str:
    a = unwrap(account_id)
    return a if len(a) <= keep + 8 else a[:6] + "…" + a[-keep:]


def graph_html(sub: dict, cited: set[str], focus: str) -> str:
    """Interactive account graph (pyvis). Labels are ids only; free text from the database never reaches the graph."""
    from pyvis.network import Network
    net = Network(height="520px", width="100%", directed=True, notebook=False, cdn_resources="in_line", bgcolor="#ffffff")
    net.set_options(json.dumps({
        "physics": {"barnesHut": {"gravitationalConstant": -6000, "springLength": 140}, "stabilization": {"enabled": True, "iterations": 300, "fit": True}},
        "interaction": {"hover": True}, "edges": {"smooth": {"type": "continuous"}}}))
    seen: set[str] = set()

    def node(a: str):
        if a in seen:
            return
        seen.add(a)
        is_focus = a == focus
        net.add_node(a, label=short(a), title=html.escape(unwrap(a)), color="#d62728" if is_focus else "#4c78a8",
                     size=26 if is_focus else 14)
    for e in sub.get("edges", []):
        s, d = unwrap(e["src"]), unwrap(e["dst"])
        node(s), node(d)
        is_cited = e["txn_id"] in cited
        amt = "" if e.get("amount") is None else f"{e['amount']:,.2f}"
        title = html.escape(f"{unwrap(e['txn_id'])}\n{amt} {unwrap(e['currency'])}\n{unwrap(e['timestamp'])}\n{unwrap(e['payment_format'])}")
        net.add_edge(s, d, title=title, width=4 if is_cited else 1, color="#ff7f0e" if is_cited else "#9aa0a6", arrows="to")
    page = net.generate_html(notebook=False)
    # Streamlit renders a hidden tab's iframe at zero size, so refit when it becomes visible (and on resize)
    refit = ("<script>(function(){var f=function(){try{network.redraw();network.fit({animation:false});}catch(e){}};"
             "var el=document.getElementById('mynetwork');if(el&&window.IntersectionObserver){new IntersectionObserver(function(es){"
             "if(es[0].isIntersecting){setTimeout(f,300);}}).observe(el);}window.addEventListener('resize',f);setTimeout(f,1500);})();</script>")
    return page.replace("</body>", refit + "</body>") if "</body>" in page else page + refit
