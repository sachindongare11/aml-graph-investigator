"""The summary-quality rubric, shared by the human labelling page and the LLM judge, and Cohen's kappa."""
from __future__ import annotations

from collections import Counter

RUBRIC: dict[str, str] = {
    "grounded": "Every statement of fact is supported by the cited transfers or by the tool results shown with the case.",
    "complete": "The summary covers what an analyst needs: what the account did, the strongest evidence, the model score and what drove it, and what could not be checked.",
    "typology_reasoning": "The typology call (or 'none identified') is justified by the evidence and treats weak evidence, such as fan-in or fan-out alone, as weak.",
    "no_speculation_as_fact": "Inference and speculation are labelled as such and are not stated as fact.",
    "useful": "An analyst could act on it: it is clear, specific and not padded.",
}
ITEMS = list(RUBRIC)
KAPPA_THRESHOLD = 0.6      # 'substantial' agreement (Landis and Koch). The judge is used only if every item reaches it.
MIN_LABELLED = 30          # fewer paired labels than this and no verdict is given


def cohen_kappa(a: list[int], b: list[int]) -> float | None:
    """Cohen's kappa for two raters. None when undefined (no pairs, or both raters constant and identical)."""
    if len(a) != len(b):
        raise ValueError("label lists must have the same length")
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if pe == 1:
        return None if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def agreement(human: dict[str, dict[str, int]], judge: dict[str, dict[str, int]]) -> dict:
    """human, judge: {summary_id: {item: 0/1}}. Per-item kappa on the summaries both rated, and a verdict."""
    common = sorted(set(human) & set(judge))
    per_item = {}
    for item in ITEMS:
        pairs = [(human[s][item], judge[s][item]) for s in common if item in human[s] and item in judge[s]]
        a, b = [p[0] for p in pairs], [p[1] for p in pairs]
        per_item[item] = {"n": len(pairs), "kappa": cohen_kappa(a, b),
                          "raw_agreement": (sum(x == y for x, y in pairs) / len(pairs)) if pairs else None,
                          "human_yes_rate": (sum(a) / len(a)) if a else None, "judge_yes_rate": (sum(b) / len(b)) if b else None}
    kappas = [v["kappa"] for v in per_item.values()]
    enough = len(common) >= MIN_LABELLED
    acceptable = enough and all(k is not None and k >= KAPPA_THRESHOLD for k in kappas)
    return {"n_summaries": len(common), "per_item": per_item, "threshold": KAPPA_THRESHOLD, "min_labelled": MIN_LABELLED,
            "enough_labels": enough, "judge_acceptable": acceptable,
            "verdict": ("judge may be used on the remaining summaries" if acceptable else
                        "not enough paired labels yet" if not enough else
                        "judge NOT used: at least one rubric item is below the kappa threshold or undefined")}
