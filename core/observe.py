"""OBSERVE: turn a pasted email or SMS into a structured observation.

The agent's "sensor" is the text the user pastes. This module separates
headers (From/Subject) from the body, works out what kind of sender it is,
extracts links, phone numbers and money amounts, and produces a normalised
version of the text for the machine-learning model in which volatile values
(links, numbers, amounts) are replaced by placeholder tokens.
"""
from __future__ import annotations

import hashlib
import re

from core import links as link_tools
from core.models import Observation

URL_RE = re.compile(
    r"(?:(?:https?://)|(?:www\.))[^\s<>\"')]+"
    r"|\b(?:[a-z0-9-]+\.)+(?:com|in|net|org|xyz|top|online|info|click|live|shop|site|co|support|app|store|biz|ly|gy|gd|at|me|io|buzz|icu)(?:/[^\s<>\"')]*)?",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE_RE = re.compile(r"(?:\+91[ -]?)?\b[6-9]\d{9}\b")
MONEY_RE = re.compile(r"(?:rs\.?|inr|₹)\s?\d[\d,]*(?:\.\d+)?", re.IGNORECASE)
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
SMS_HEADER_RE = re.compile(r"^[A-Z]{2}-[A-Z0-9]{5,6}$|^[A-Z]{4,6}$")
HEADER_LINE_RE = re.compile(r"^(from|subject|to|date)\s*:\s*(.*)$", re.IGNORECASE)

STOPWORDS = set("""a an the and or but if of to in on at by for with from is are was were be been being
this that these those it its you your yours we our us i me my he she they them their his her
as so do does did not no yes can will would should could may might must have has had am pm
hi hello dear please kindly thanks thank regards
here there what when where which who how all any just only also now then than out up about into over get got one""".split())


def _sender_kind(sender: str) -> tuple[str, str]:
    s = sender.strip()
    if not s:
        return "unknown", ""
    m = EMAIL_RE.search(s)
    if m:
        return "email", m.group(0).split("@", 1)[1].lower()
    if PHONE_RE.search(s.replace(" ", "")) or PHONE_RE.search(s):
        return "phone", ""
    if SMS_HEADER_RE.match(s.upper()) and s.upper() == s:
        return "sms_header", ""
    return "name", ""


def normalise_for_model(text: str) -> str:
    """Lower-case text with volatile values replaced by placeholder tokens."""
    t = URL_RE.sub(" linktoken ", text)
    t = EMAIL_RE.sub(" emailtoken ", t)
    t = MONEY_RE.sub(" moneytoken ", t)
    t = PHONE_RE.sub(" phonetoken ", t)
    t = NUMBER_RE.sub(" numtoken ", t)
    t = t.lower()
    t = re.sub(r"[^a-zÀ-ɏ!?% ]+", " ", t)
    t = re.sub(r"!+", " ! ", t)
    return re.sub(r"\s+", " ", t).strip()


def content_tokens(model_text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]{2,}", model_text)
            if w not in STOPWORDS and not w.endswith("token")]


def observe(raw: str, sender: str = "", channel: str = "auto") -> Observation:
    raw = (raw or "").replace("\r\n", "\n").strip()
    subject, header_sender, body_lines = "", "", []
    for i, line in enumerate(raw.split("\n")):
        m = HEADER_LINE_RE.match(line.strip())
        if m and i < 6 and not body_lines:
            key, value = m.group(1).lower(), m.group(2).strip()
            if key == "subject":
                subject = value
            elif key == "from":
                header_sender = value
            continue
        body_lines.append(line)
    body = "\n".join(body_lines).strip()
    sender = (sender or header_sender).strip()
    kind, sender_domain = _sender_kind(sender)

    if channel not in ("email", "sms"):
        channel = "email" if (subject or kind == "email" or len(body) > 400) else "sms"

    full_text = f"{subject}\n{body}".strip() if subject else body
    urls = [u.rstrip(".,;:") for u in URL_RE.findall(full_text)]
    found_links = [link_tools.inspect(u) for u in dict.fromkeys(urls)]
    no_urls = URL_RE.sub(" ", full_text)
    model_text = normalise_for_model(full_text)
    tokens = content_tokens(model_text)
    fingerprint = hashlib.sha1(" ".join(model_text.split()).encode()).hexdigest()[:16]

    return Observation(
        raw=raw, body=body, subject=subject, sender=sender, sender_kind=kind,
        sender_domain=sender_domain, channel=channel, links=found_links,
        emails=[e for e in EMAIL_RE.findall(no_urls)],
        phones=sorted(set(PHONE_RE.findall(full_text))),
        amounts=MONEY_RE.findall(full_text), model_text=model_text,
        content_tokens=tokens, fingerprint=fingerprint,
    )
