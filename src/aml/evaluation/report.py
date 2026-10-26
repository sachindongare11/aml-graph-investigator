"""Markdown rendering of an evaluation summary."""
from __future__ import annotations


def p(x, d=1):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def r(x: dict | None, d=1) -> str:
    if not x or x.get("rate") is None:
        return "n/a"
    ci = x["ci95"]
    return f"{p(x['rate'], d)} ({x['k']}/{x['n']}; 95% CI {p(ci[0], d)} to {p(ci[1], d)})"


def render(result: dict) -> str:
    meta = result["meta"]
    L = [f"# Evaluation run {meta['timestamp']}", "",
         f"- Alerts: {meta['n_alerts']} from the test period (Sep 10-11), Model C alerts above the validation-based threshold {meta['threshold']:.4f}",
         f"- Sample: {meta['n_true_positive']} true positives with a typology label (spread over typologies) and {meta['n_false_positive']} false positives, seed {meta['seed']}. "
         "This is a balanced sample, not the real alert mix (about 11% of alerts are true positives).",
         f"- Investigators: {', '.join(meta['investigators'])}", ""]
    L += ["| typology | alerts in sample |", "|---|---|"] + [f"| {k} | {v} |" for k, v in meta["sample_by_typology"].items()] + [""]
    for name, s in result["summaries"].items():
        L += [f"## {name}", "", f"Runs: {s['runs']['counts']} (completed {r(s['runs']['completed'])})", ""]
        c = s["citations"]
        L += ["### Citation validity", "", "| measure | result |", "|---|---|",
              f"| cited txn_ids that exist and were visible at the alert | {r(c['txn_ids_exist_and_visible'])} |",
              f"| stated amounts, dates, currencies, accounts, formats and counts that match the database | {r(c['claims_match_database'])} |",
              f"| factual sentences fully verified | {r(c['factual_sentences_verified'])} |",
              f"| reports with no contradicted or unsupported sentence | {r(c['reports_with_no_contradicted_or_unsupported_sentence'])} |",
              f"| relational sentences left unverified (no semantic checker) | {c['unverified_semantic_sentences']} |", ""]
        if c["claims_by_kind"]:
            L += ["| claim type | match |", "|---|---|"] + [f"| {k} | {r(v)} |" for k, v in c["claims_by_kind"].items()] + [""]
        t = s["typology"]
        L += ["### Typology accuracy (against the patterns file)", "",
              f"- All alerts (false positives should be 'none_identified'): {r(t['accuracy_all'])}; always predicting the most common class gives {p(t['majority_class_baseline_accuracy'])}",
              f"- True positives only: {r(t['accuracy_true_positives_only'])}",
              f"- False positives correctly called 'none_identified': {r(t['false_positives_correctly_called_none'])}",
              f"- {t['excluded_true_positives_without_typology_label']} true positives had no typology label and are not scored here", "",
              "Confusion matrix (rows: true typology, columns: predicted):", "",
              "| true \\ predicted | " + " | ".join(t["classes"]) + " |", "|---" * (len(t["classes"]) + 1) + "|"]
        for tc, row in t["confusion_true_by_predicted"].items():
            L.append(f"| {tc} | " + " | ".join(str(row[c]) for c in t["classes"]) + " |")
        L += ["", "| class | support | recall | precision |", "|---|---|---|---|"]
        for tc, v in t["per_class"].items():
            L.append(f"| {tc} | {v['support']} | {p(v['recall'])} | {p(v['precision'])} |")
        rc = s["recommendation"]
        tab = rc["table_label_by_recommendation"]
        L += ["", "### Recommendation accuracy (against account labels)", "",
              "| actual | escalate | close | needs more information | failed |", "|---|---|---|---|---|"]
        for lab, row in tab.items():
            L.append(f"| {lab.replace('_', ' ')} | {row['escalate']} | {row['close']} | {row['needs_more_information']} | {row['failed']} |")
        L += ["", f"- Strict accuracy (escalate a true positive, close a false positive; 'needs more information' counts as wrong): {r(rc['accuracy_strict'])}",
              f"- Accuracy when the system commits to escalate or close: {r(rc['accuracy_when_decisive'])} (it commits on {p(rc['share_decisive']['rate'])} of alerts)",
              f"- Escalation precision {r(rc['escalate_precision'])}; escalation recall {r(rc['escalate_recall'])}",
              f"- True positives wrongly closed: {r(rc['true_positives_wrongly_closed'])}",
              f"- For reference, escalating every alert scores {r(rc['baseline_escalate_everything_accuracy'])} on this sample", ""]
        k = s["cost_latency"]
        L += ["### Cost and latency per alert", "",
              f"- Tool calls: mean {k['tool_calls_mean']:.1f}, median {k['tool_calls_median']}, max {k['tool_calls_max']}",
              f"- Latency: median {k['seconds_p50']:.1f} s, 95th percentile {k['seconds_p95']:.1f} s",
              f"- Tokens per alert: {k['input_tokens_mean']:.0f} in, {k['output_tokens_mean']:.0f} out",
              "- Cost: " + (f"${k['cost_usd_per_alert']:.4f} per alert, ${k['cost_usd_total']:.2f} in total (prices {k['price_per_mtok']} USD per 1M tokens)"
                           if k.get("cost_usd_total") is not None else "not computed (set AML_PRICE_IN_PER_MTOK and AML_PRICE_OUT_PER_MTOK)"), ""]
    for cmp in result.get("comparisons", []):
        a, b = cmp["a"], cmp["b"]
        L += [f"## {a} compared with {b} (paired, same alerts)", "", "| measure | " + a + " | " + b + " | difference (95% CI) |", "|---|---|---|---|"]
        for key, label in (("recommendation_accuracy", "recommendation accuracy (strict)"), ("typology_accuracy", "typology accuracy")):
            d = cmp[key]
            if d["difference"] is None:
                continue
            L.append(f"| {label} | {p(d['a'])} | {p(d['b'])} | {100 * d['difference']:+.1f} points ({100 * d['ci95'][0]:+.1f} to {100 * d['ci95'][1]:+.1f}) |")
        tk = cmp["tokens_per_alert"]
        L += ["", f"Tokens per alert: {a} {tk[a]:.0f}, {b} {tk[b]:.0f}. Tool calls per alert: {a} {cmp['tool_calls_per_alert'][a]:.1f}, {b} {cmp['tool_calls_per_alert'][b]:.1f}.", ""]
    if result.get("judge"):
        j = result["judge"]
        L += ["## LLM judge and human agreement", "", f"Verdict: **{j['agreement']['verdict']}** (kappa threshold {j['agreement']['threshold']}, {j['agreement']['n_summaries']} summaries rated by both).", "",
              "| item | n | Cohen's kappa | raw agreement | human yes | judge yes |", "|---|---|---|---|---|---|"]
        for item, v in j["agreement"]["per_item"].items():
            L.append(f"| {item} | {v['n']} | {'n/a' if v['kappa'] is None else f'{v['kappa']:.2f}'} | {p(v['raw_agreement'])} | {p(v['human_yes_rate'])} | {p(v['judge_yes_rate'])} |")
        if j.get("pass_rates"):
            L += ["", "Judge pass rates on the remaining summaries:", "", "| item | yes |", "|---|---|"] + [f"| {k} | {p(v)} |" for k, v in j["pass_rates"].items()]
        L.append("")
    else:
        L += ["## LLM judge and human agreement", "", "Not run. It needs 30 or more summaries labelled by you on the labelling page and a model for the judge. "
              "The judge is used only if Cohen's kappa is at least 0.6 on every rubric item.", ""]
    return "\n".join(L)
