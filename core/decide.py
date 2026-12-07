"""FUSE and DECIDE.

Fusion (a naive-Bayes style evidence combination)
    score(c) = log P_model(c) + lambda * sum(weight of indicators supporting c)
    posterior = softmax(score)
Model probabilities are lightly smoothed first so that a single confident
model output cannot completely silence strong rule evidence (and vice versa).

Decision (minimum expected cost)
    For each action a in {safe, spam, phishing, review}:
        E[cost(a)] = sum_c posterior(c) * COST[c][a]
    The action with the lowest expected cost is chosen. Because missing a
    phishing message costs far more than a false alarm, the agent becomes
    cautious ("review") whenever phishing is reasonably probable.

Guard rails applied after the cost decision
  * a "critical" indicator (e.g. a request for an OTP, a lookalike link)
    never allows a Safe verdict;
  * too little text and no indicators gives "insufficient" instead of a guess.
"""
from __future__ import annotations

import math

import settings
from core.models import Hit

SMOOTHING = 0.03


def fuse(model_probs: dict[str, float], hits: list[Hit],
         strength: float | None = None) -> dict[str, float]:
    lam = settings.FUSION_STRENGTH if strength is None else strength
    k = len(settings.LABELS)
    scores = {}
    for label in settings.LABELS:
        p = (model_probs.get(label, 0.0) + SMOOTHING) / (1 + k * SMOOTHING)
        evidence = sum(h.weight for h in hits if h.supports == label)
        scores[label] = math.log(p) + lam * evidence
    top = max(scores.values())
    exps = {c: math.exp(s - top) for c, s in scores.items()}
    total = sum(exps.values())
    return {c: v / total for c, v in exps.items()}


def expected_costs(posterior: dict[str, float]) -> dict[str, float]:
    cost = settings.COST_MATRIX
    actions = next(iter(cost.values())).keys()
    return {a: round(sum(posterior[c] * cost[c][a] for c in settings.LABELS), 4) for a in actions}


def risk_score(posterior: dict[str, float]) -> int:
    return int(round(min(1.0, posterior["phishing"] + 0.35 * posterior["spam"]) * 100))


def decide(posterior: dict[str, float], hits: list[Hit], n_content: int,
           n_known: int) -> tuple[str, dict[str, float], list[str]]:
    """Return (verdict, expected costs, notes explaining any guard rail)."""
    notes: list[str] = []
    costs = expected_costs(posterior)
    verdict = min(costs, key=costs.get)
    has_signal = any(h.supports in ("phishing", "spam") for h in hits)
    if (n_content < settings.MIN_CONTENT_TOKENS or n_known < settings.MIN_KNOWN_TOKENS) and not has_signal:
        notes.append(f"Only {n_content} meaningful word(s), {n_known} known to the model: not enough to judge.")
        return "insufficient", costs, notes
    critical = [h for h in hits if h.severity in settings.BLOCKING_SEVERITIES and h.supports == "phishing"]
    if verdict == "safe" and critical:
        verdict = "review"
        notes.append(f"Safe was ruled out because of a critical warning sign: {critical[0].title.lower()}.")
    if verdict == "spam" and critical and posterior["phishing"] > 0.25:
        verdict = "review"
        notes.append("Looks promotional, but a critical warning sign means it should be verified.")
    return verdict, costs, notes
