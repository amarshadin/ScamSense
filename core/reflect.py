"""REFLECT: the agent's self-assessment of its own decision.

The agent rates its confidence, checks whether the statistical model and the
rule evidence agree, writes a plain-language justification and decides
whether it should ask the user for feedback.
"""
from __future__ import annotations

import settings
from core.models import Hit

NAMES = {"safe": "safe", "spam": "spam", "phishing": "phishing"}


def band(confidence: float) -> str:
    return "high" if confidence >= 0.85 else "medium" if confidence >= 0.6 else "low"


def reflect(verdict: str, model_probs: dict[str, float], posterior: dict[str, float],
            hits: list[Hit], influential: list[tuple[str, float]], guard_notes: list[str],
            memory_notes: list[str]) -> tuple[float, str, list[str], bool, str]:
    leaning = max(posterior, key=posterior.get)
    confidence = posterior[leaning]
    model_top = max(model_probs, key=model_probs.get)
    reasons: list[str] = []

    reasons.append(f"The text classifier rated the message {model_probs[model_top]:.0%} {NAMES[model_top]}.")
    red = [h for h in hits if h.supports == "phishing"]
    spam = [h for h in hits if h.supports == "spam"]
    good = [h for h in hits if h.supports == "safe"]
    if red:
        reasons.append(f"{len(red)} phishing warning sign(s): " + "; ".join(h.title.lower() for h in red[:4]) + ".")
    if spam:
        reasons.append(f"{len(spam)} bulk-marketing sign(s): " + "; ".join(h.title.lower() for h in spam[:3]) + ".")
    if good:
        reasons.append("Reassuring signs: " + "; ".join(h.title.lower() for h in good) + ".")
    if not hits:
        reasons.append("No rule-based warning signs were found.")
    if influential:
        reasons.append("Words that most influenced the model: " + ", ".join(f"'{w}'" for w, _ in influential[:5]) + ".")
    agree = model_top == leaning
    if not agree:
        reasons.append(f"The rule evidence changed the outcome from {NAMES[model_top]} (model alone) "
                       f"to {NAMES[leaning]} after fusion.")
    reasons.extend(memory_notes)
    reasons.extend(guard_notes)

    confidence_band = band(confidence)
    ask = verdict in ("review", "insufficient") or confidence_band == "low" or not agree
    if verdict == "insufficient":
        prompt = "Paste the full message with the sender and any links, then scan again."
    elif verdict == "review":
        prompt = "If you find out whether this message was genuine, tell me so I can learn from it."
    elif not agree:
        prompt = "My model and my rules disagreed on this one. Was my verdict right?"
    elif confidence_band == "low":
        prompt = "I'm not very confident here. Please confirm or correct the verdict."
    else:
        prompt = "Was this verdict correct?"
    return confidence, confidence_band, reasons, ask, prompt
