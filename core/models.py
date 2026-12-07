"""Plain data objects passed between the agent's components."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Link:
    raw: str
    host: str
    domain: str              # registrable domain, e.g. "hdfcbank.com"
    tld: str
    https: bool
    is_ip: bool = False
    is_shortener: bool = False
    is_official: bool = False
    imitates: str | None = None   # brand key the link imitates, if any


@dataclass
class Observation:
    """What the agent perceives in a raw message (output of OBSERVE)."""
    raw: str
    body: str
    subject: str
    sender: str
    sender_kind: str          # email | sms_header | phone | name | unknown
    sender_domain: str
    channel: str              # email | sms
    links: list[Link] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    amounts: list[str] = field(default_factory=list)
    model_text: str = ""      # normalised text given to the ML model
    content_tokens: list[str] = field(default_factory=list)
    fingerprint: str = ""


@dataclass
class Hit:
    """One indicator that fired, with the evidence that triggered it."""
    id: str
    title: str
    supports: str             # phishing | spam | safe
    weight: float
    severity: str             # info | warning | critical
    explain: str
    evidence: str = ""
    spans: list[tuple[int, int]] = field(default_factory=list)
    source: str = "rule"      # rule | link | sender | memory


@dataclass
class TraceStep:
    step: str
    summary: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScanReport:
    """Everything the agent concluded about one message."""
    observation: Observation
    hits: list[Hit]
    model_probs: dict[str, float]
    posterior: dict[str, float]
    verdict: str              # safe | spam | phishing | review | insufficient
    leaning: str              # most likely class even when verdict is review
    risk_score: int           # 0-100
    confidence: float
    confidence_band: str      # high | medium | low
    expected_costs: dict[str, float]
    headline: str
    actions: list[str]
    tips: list[str]
    reasons: list[str]
    influential_words: list[tuple[str, float]]
    ask_feedback: bool
    feedback_prompt: str
    memory_notes: list[str]
    trace: list[TraceStep]
    scan_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
