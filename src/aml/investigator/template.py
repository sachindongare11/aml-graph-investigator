"""Deterministic investigator: the no-LLM baseline and the default for the API and UI.

It calls the same five tools as the LLM agent, through the same validation, as-of ceiling and audit log, and fills the same
CaseReport. Everything it writes is built from tool output by fixed rules, so the citation checker should pass it; where it
does not, that is a bug in the template or the checker.

Decision rules (fixed in advance from the Phase 3 precision table; not tuned on test alerts)
  strong evidence   scatter-gather with >= 5 intermediates, gather-scatter with >= 8, a cycle of 4+ accounts
  weak evidence     fan-in >= 11, fan-out >= 16, a 3-account cycle, gather-scatter 5-7, scatter-gather 3-4
  recommendation    strong evidence                      -> escalate (confidence high)
                    weak evidence only                   -> needs_more_information (medium)
                    no match and score <  CLOSE_BELOW    -> close (low)
                    no match and score >= CLOSE_BELOW    -> needs_more_information (low)
The 'close' cut-off is a judgement call about how much a score alone should be trusted; it is documented, not fitted.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Callable

from aml.agent.schema import (Alert, AgentRun, CaseReport, Counterparty, Evidence, ModelScoreSection, Recommendation,
                              ScoreFactor, SuspectedTypology, TimelineEvent)
from aml.mcp_server.service import ToolInputError, ToolService

CLOSE_BELOW = 0.25
DAY, HOURS_4D = 86400, 96 * 3600
STRONG = {"scatter_gather": 5, "gather_scatter": 8, "cycle": 4}
WEAK = {"fan_in": 11, "fan_out": 16, "cycle": 3, "gather_scatter": 5, "scatter_gather": 3}
PRIORITY = ["scatter_gather", "gather_scatter", "cycle", "fan_in", "fan_out"]
PATTERN_NAME = {"fan_in": "fan-in", "fan_out": "fan-out", "cycle": "cycle", "scatter_gather": "scatter-gather",
                "gather_scatter": "gather-scatter"}


def fmt_amount(x: float) -> str:
    return f"{x:,.2f}" if abs(x - round(x, 2)) < 1e-9 else f"{x:,.8f}".rstrip("0")


def plain(v) -> bool:
    return isinstance(v, str) and not v.startswith("<untrusted_data")


def best_matches(checks: list[dict]) -> dict[str, dict]:
    """Largest match per typology, from the run_typology_checks payload."""
    out = {}
    for c in checks:
        if c.get("status") == "ok" and c.get("matches"):
            out[c["typology"]] = max(c["matches"], key=lambda m: m["size"])
    return out


def classify(matches: dict[str, dict]) -> tuple[str | None, str]:
    """(typology key, 'strong'|'weak'|'none') from the matches found."""
    for t in PRIORITY:
        m = matches.get(t)
        if m and m["size"] >= STRONG.get(t, 10**9):
            return t, "strong"
    for t in PRIORITY:
        m = matches.get(t)
        if m and m["size"] >= WEAK.get(t, 10**9):
            return t, "weak"
    return None, "none"


def recommend(strength: str, score: float) -> tuple[str, str]:
    if strength == "strong":
        return "escalate", "high"
    if strength == "weak":
        return "needs_more_information", "medium"
    return ("close", "low") if score < CLOSE_BELOW else ("needs_more_information", "low")


class TemplateInvestigator:
    def __init__(self, service_for: Callable[[int], ToolService]):
        """service_for(as_of_epoch) returns a ToolService whose data horizon is that time."""
        self.service_for = service_for

    def investigate(self, alert: Alert) -> AgentRun:
        t0 = time.perf_counter()
        run = AgentRun(alert=alert, status="completed", model_id="template-v1")
        as_of = int(datetime.fromisoformat(alert.alert_time.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp())
        svc = self.service_for(as_of)
        log: list[dict] = []

        def call(name: str, **args):
            t = time.perf_counter()
            try:
                out = svc.run_tool(name, args)
                log.append({"tool": name, "args": {k: str(v) for k, v in args.items()}, "status": "ok",
                            "seconds": round(time.perf_counter() - t, 3)})
                return out
            except (ToolInputError, RuntimeError) as e:
                log.append({"tool": name, "args": {k: str(v) for k, v in args.items()}, "status": "error", "error": str(e)[:200]})
                raise

        def iso(e):
            return datetime.fromtimestamp(e, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            acct = alert.account_id
            score = call("get_model_score", account_id=acct)
            profile = call("get_account_profile", account_id=acct)
            sub = call("get_account_subgraph", account_id=acct, start=iso(as_of - DAY), end=iso(as_of), hops=1, max_edges=60)
            ty = call("run_typology_checks", account_id=acct, start=iso(as_of - HOURS_4D), end=iso(as_of))
            matches = best_matches(ty["checks"])
            key, strength = classify(matches)
            evidence_ids = list(dict.fromkeys(matches[key]["txn_ids"]))[:30] if key else []
            cited = call("get_transactions", txn_ids=evidence_ids)["transactions"] if evidence_ids else []
            run.report = self._report(alert, score, profile, sub, matches, key, strength, cited)
        except Exception as e:                                       # same contract as the LLM runner: a status, never an exception
            run.status = "failed_tool_error"
            run.failure_detail = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            run.tool_calls, run.tool_call_log, run.seconds = len(log), log, round(time.perf_counter() - t0, 3)
        return run

    # ------------------------------------------------------------------ report assembly
    def _report(self, alert, score, profile, sub, matches, key, strength, cited) -> CaseReport:
        acct = alert.account_id
        s = score.get("score", alert.model_score) if score.get("available") else alert.model_score
        thr = score.get("threshold", 0.0) if score.get("available") else 0.0
        edges = [e for e in sub["edges"] if all(plain(e[k]) for k in ("txn_id", "src", "dst", "currency", "payment_format", "timestamp"))
                 and e["amount"] is not None]
        edges.sort(key=lambda e: e["timestamp"], reverse=True)
        sent = [e for e in edges if e["src"] == acct][:2]
        recv = [e for e in edges if e["dst"] == acct][:2]
        shown = sorted(sent + recv, key=lambda e: e["timestamp"])
        sentences = [f"The classifier scored this account {s:.4f} against an alert threshold of {thr:.4f}."]

        def describe(e) -> str:
            d, t = e["timestamp"][:10], e["timestamp"][11:16]
            if e["src"] == acct:
                who = f"sent {fmt_amount(e['amount'])} {e['currency']} to {e['dst']}"
            else:
                who = f"received {fmt_amount(e['amount'])} {e['currency']} from {e['src']}"
            return f"On {d} at {t} UTC the account {who} by {e['payment_format']} [{e['txn_id']}]."
        if shown:
            sentences += [describe(e) for e in shown]
        else:
            sentences.append("No transfers involving the account were found in the 24 hours before the alert.")

        ev: list[Evidence] = []
        if key:
            m = matches[key]
            ids = [t["txn_id"] for t in cited if plain(t["txn_id"])] or list(dict.fromkeys(m["txn_ids"]))[:30]
            accts = [a for a in m["accounts"] if plain(a)]
            days = sorted(t["timestamp"][:10] for t in cited if plain(t["timestamp"])) or [m["first_transfer"][:10], m["last_transfer"][:10]]
            span = f"between {days[0]} and {days[-1]}" if days[0] != days[-1] else f"on {days[0]}"
            hub = accts[0] if accts else acct
            stmt = {
                "fan_in": f"{m['size']} different accounts paid {hub} {span}.",
                "fan_out": f"{hub} paid {m['size']} different accounts {span}.",
                "cycle": f"{m['size']} accounts passed money round a cycle {span}.",
                "scatter_gather": (f"{m['size']} intermediate accounts each received money from {accts[0]} and paid {accts[1]} in a 96 hour window."
                                   if len(accts) > 1 else f"{m['size']} intermediate accounts fit a scatter-gather shape."),
                "gather_scatter": f"{hub} received money from several accounts and paid several others in a 192 hour window.",
            }[key]
            sentences.append(f"{stmt} [{', '.join(ids)}]")
            ev.append(Evidence(statement=stmt[:400], txn_ids=ids))
            reasoning = (f"The {PATTERN_NAME[key]} check returned a match of size {m['size']}. "
                         f"Historically such matches were {'rarely' if strength == 'weak' else 'usually'} genuine "
                         f"(see the check's historical precision).")
        else:
            sentences.append("None of the five pattern checks returned a match for this account in the four days before the alert.")
            reasoning = "No pattern check returned a match, so no typology is supported by the transfers."

        action, conf = recommend(strength, s)
        recs = {
            "escalate": f"A strong {PATTERN_NAME.get(key, '')} match corroborates the classifier score of {s:.4f}.",
            "needs_more_information": ("Only weak structural evidence supports the score." if strength == "weak"
                                       else "The score is high but the transfers show no corroborating pattern."),
            "close": f"The score is low for an alert ({s:.4f}) and no pattern check matched.",
        }
        factors = [ScoreFactor(feature=f["feature"][:60], meaning=(f.get("meaning") or "")[:200],
                               direction="raises score" if f["shap_log_odds"] > 0 else "lowers score")
                   for f in (score.get("top_features") or [])[:6]]
        timeline = [TimelineEvent(timestamp=e["timestamp"], description=(f"Sent {fmt_amount(e['amount'])} {e['currency']} to {e['dst']}"
                                                                         if e["src"] == acct else
                                                                         f"Received {fmt_amount(e['amount'])} {e['currency']} from {e['src']}")[:300],
                                  txn_ids=[e["txn_id"]]) for e in shown]
        cps = []
        for tc in sub["summary"].get("top_counterparties", [])[:3]:
            cp = tc["account_id"]
            if not plain(cp):
                continue
            ids = [e["txn_id"] for e in edges if cp in (e["src"], e["dst"])][:3]
            if ids:
                cps.append(Counterparty(account_id=cp, why_of_interest=f"Shares {tc['n_transfers']} transfer(s) with the account in the last 24 hours.", txn_ids=ids))
        return CaseReport(
            alert=alert,
            suspected_typology=SuspectedTypology(typology=PATTERN_NAME.get(key, "none_identified"), reasoning=reasoning, evidence=ev),
            timeline=timeline, counterparties_of_interest=cps,
            model_score=ModelScoreSection(score=s, threshold=thr, factors=factors,
                                          comment="Triage score for activity in the 24 hours before the alert; not a finding."),
            recommendation=Recommendation(action=action, reasoning=recs[action]),
            confidence=conf, confidence_reason={"high": "A strong pattern match was found.", "medium": "Only weak structural evidence was found.",
                                                "low": "No structural evidence supports or contradicts the score."}[conf],
            case_summary=" ".join(sentences))
