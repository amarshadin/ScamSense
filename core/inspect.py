"""INSPECT: evaluate the indicator catalogue against an observation.

Pattern indicators come from knowledge/indicators.toml. Link and sender
indicators are computed here from the parsed observation. A negation guard
ignores matches preceded by "do not", "never", etc., so that the safety advice
in genuine messages ("never share your OTP") is not mistaken for a request.
"""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from functools import lru_cache

import settings
from core import links as link_tools
from core.models import Hit, Observation

NEGATION_RE = re.compile(r"\b(do not|don'?t|never|not|no one|nobody|will never|won'?t)\b[\w ,]{0,25}$", re.I)


@dataclass(frozen=True)
class IndicatorSpec:
    id: str
    title: str
    supports: str
    weight: float
    severity: str
    explain: str
    patterns: tuple[re.Pattern, ...]
    unless: tuple[re.Pattern, ...] = ()


@lru_cache(maxsize=1)
def catalogue() -> dict[str, IndicatorSpec]:
    with open(settings.INDICATOR_FILE, "rb") as fh:
        data = tomllib.load(fh)
    specs = {}
    for item in data["indicator"]:
        specs[item["id"]] = IndicatorSpec(
            id=item["id"], title=item["title"], supports=item["supports"],
            weight=float(item["weight"]), severity=item["severity"], explain=item["explain"],
            patterns=tuple(re.compile(p, re.IGNORECASE) for p in item.get("patterns", [])),
            unless=tuple(re.compile(p, re.IGNORECASE) for p in item.get("unless", [])),
        )
    return specs


def make_hit(indicator_id: str, evidence: str = "", spans=None, source: str = "rule",
             weight: float | None = None) -> Hit:
    spec = catalogue()[indicator_id]
    return Hit(id=spec.id, title=spec.title, supports=spec.supports,
               weight=spec.weight if weight is None else weight,
               severity=spec.severity, explain=spec.explain, evidence=evidence,
               spans=list(spans or []), source=source)


def _pattern_hits(text: str) -> list[Hit]:
    hits = []
    for spec in catalogue().values():
        spans, snippets = [], []
        for pattern in spec.patterns:
            for m in pattern.finditer(text):
                before = text[max(0, m.start() - 40):m.start()]
                if spec.supports != "safe" and NEGATION_RE.search(before):
                    continue
                window = text[max(0, m.start() - 40):m.end() + 60]
                if any(u.search(window) for u in spec.unless):
                    continue
                spans.append((m.start(), m.end()))
                snippets.append(m.group(0).strip())
        if spans:
            hits.append(make_hit(spec.id, evidence="; ".join(dict.fromkeys(snippets))[:160], spans=spans))
    return hits


def _find_spans(text: str, needle: str) -> list[tuple[int, int]]:
    i = text.find(needle)
    return [(i, i + len(needle))] if i >= 0 else []


def _link_hits(obs: Observation, text: str) -> list[Hit]:
    hits: list[Hit] = []
    general = link_tools.knowledge()["general"]
    checks = {
        "ip_address_link": [l for l in obs.links if l.is_ip],
        "lookalike_domain": [l for l in obs.links if l.imitates],
        "shortened_link": [l for l in obs.links if l.is_shortener],
        "risky_tld": [l for l in obs.links if l.tld in general["risky_tlds"] and not l.is_official],
        "insecure_link": [l for l in obs.links if not l.https and not l.is_official and l.raw.lower().startswith("http://")],
    }
    for ind, found in checks.items():
        if found:
            spans = [s for l in found for s in _find_spans(text, l.raw)]
            evidence = ", ".join(l.host + (f" (imitates {l.imitates})" if l.imitates else "") for l in found)
            hits.append(make_hit(ind, evidence=evidence, spans=spans, source="link"))
    if obs.links and all(l.is_official for l in obs.links):
        hits.append(make_hit("only_official_links", evidence=", ".join(l.host for l in obs.links), source="link"))
    return hits


def mentioned_brands(text: str) -> set[str]:
    low = text.lower()
    return {brand for word, brand in link_tools.knowledge()["mentions"].items()
            if re.search(rf"\b{re.escape(word)}\b", low)}


OFFICIAL_CONTEXT_RE = re.compile(r"\b(bank|kyc|customer care|department|officer|electricity|police|"
                                 r"customs|courier|parcel|refund|tax|aadhaar|pan card|sim|policy)\b", re.I)


def _sender_hits(obs: Observation, text: str) -> list[Hit]:
    hits: list[Hit] = []
    general = link_tools.knowledge()["general"]
    brands = mentioned_brands(text)
    if obs.sender_kind == "email":
        dom = obs.sender_domain
        official_brand = None if dom in general["webmail"] else link_tools.is_official(dom)
        gov_or_edu = dom.endswith((".gov.in", ".nic.in", ".edu.in", ".ac.in"))
        if official_brand or gov_or_edu:
            if not brands or official_brand in brands or gov_or_edu:
                hits.append(make_hit("official_sender", evidence=obs.sender, source="sender"))
        if brands and not official_brand and not gov_or_edu:
            hits.append(make_hit("brand_sender_mismatch",
                                 evidence=f"mentions {', '.join(sorted(brands))} but sent from {dom}",
                                 source="sender"))
        elif dom in general["webmail"] and OFFICIAL_CONTEXT_RE.search(text) and not official_brand:
            hits.append(make_hit("brand_sender_mismatch",
                                 evidence=f"official-sounding notice from free webmail ({dom})",
                                 source="sender", weight=1.0))
    elif obs.sender_kind == "sms_header":
        code = obs.sender.upper().split("-")[-1]
        if code in general["sms_headers"]:
            hits.append(make_hit("official_sender", evidence=obs.sender, source="sender"))
    elif obs.sender_kind == "phone":
        if brands or OFFICIAL_CONTEXT_RE.search(text):
            hits.append(make_hit("personal_number_sender", evidence=obs.sender, source="sender"))
    return hits


def _shouting(text: str) -> Hit | None:
    words = re.findall(r"\b[A-Za-z]{3,}\b", text)
    caps = [w for w in words if w.isupper() and w not in {"OTP", "UPI", "PIN", "CVV", "KYC", "PAN", "SBI", "EMI", "PNR", "BHK", "GST", "IFSC", "NEFT", "ATM", "URN", "PSK", "HDFC", "ICICI", "BTC", "IPO", "KBC", "LIC", "LPG", "UIDAI", "OLX", "HTML", "AWB", "API", "DBMS", "USN", "VIP"}]
    if len(caps) >= 3 and len(caps) / max(len(words), 1) > 0.1 or "!!" in text or text.count("!") >= 3:
        return make_hit("shouting", evidence=" ".join(caps[:4]) or "!!!")
    return None


def inspect(obs: Observation) -> list[Hit]:
    """Return every indicator that fires for the observation."""
    text = f"{obs.subject}\n{obs.body}" if obs.subject else obs.body
    hits = _pattern_hits(text) + _link_hits(obs, text) + _sender_hits(obs, text)
    shout = _shouting(text)
    if shout:
        hits.append(shout)
    order = {"critical": 0, "warning": 1, "info": 2}
    return sorted(hits, key=lambda h: (order[h.severity], -h.weight))
