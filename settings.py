"""ScamSense settings.

Every tunable value (file locations, verdict labels, decision costs, fusion
strength, UI palette) is defined here so behaviour can be adjusted without
editing the agent modules.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ----------------------------------------------------------------- files
CORPUS_FILE = ROOT / "corpus" / "messages.csv"
CHALLENGE_FILE = ROOT / "corpus" / "challenge_set.csv"
ARTIFACT_DIR = ROOT / "training" / "artifacts"
MODEL_FILE = ARTIFACT_DIR / "detector.joblib"
REPORT_FILE = ARTIFACT_DIR / "metrics.json"
KNOWLEDGE_DIR = ROOT / "knowledge"
INDICATOR_FILE = KNOWLEDGE_DIR / "indicators.toml"
PLAYBOOK_FILE = KNOWLEDGE_DIR / "playbooks.toml"
DOMAIN_FILE = KNOWLEDGE_DIR / "domains.toml"
SCHEMA_FILE = ROOT / "storage" / "schema.sql"
LOGO_FILE = ROOT / "assets" / "scamsense_logo.svg"
ICON_FILE = ROOT / "assets" / "scamsense_icon.svg"
FAVICON_FILE = ROOT / "assets" / "favicon.png"


def _writable_data_dir() -> Path:
    """Use ./data when possible, otherwise a temp folder (read-only hosting)."""
    target = ROOT / "data"
    try:
        target.mkdir(exist_ok=True)
        probe = target / ".probe"
        probe.write_text("ok")
        probe.unlink()
        return target
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "scamsense"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


# SCAMSENSE_DB lets tests and deployments point at another database file.
DATABASE_FILE = Path(os.environ.get("SCAMSENSE_DB") or _writable_data_dir() / "scamsense.sqlite3")

# ----------------------------------------------------------------- classes
LABELS = ("safe", "spam", "phishing")

VERDICTS = {
    "safe":     {"title": "Looks Safe",            "color": "#2BB673", "icon": ":material/verified_user:"},
    "spam":     {"title": "Spam / Promotional",    "color": "#E9A23B", "icon": ":material/campaign:"},
    "phishing": {"title": "Phishing / Scam",       "color": "#EF5350", "icon": ":material/gpp_bad:"},
    "review":   {"title": "Suspicious - Verify",   "color": "#9B8AFB", "icon": ":material/policy:"},
    "insufficient": {"title": "Need More Context", "color": "#7C8BA1", "icon": ":material/help:"},
}

# ----------------------------------------------------------------- learning
SEED = 7
HOLDOUT_FRACTION = 0.25        # share of message *families* kept for testing
CV_SPLITS = 5

# ----------------------------------------------------------------- decision
# Evidence fusion: final log-score = log P_model(class) + FUSION_STRENGTH * sum(indicator weights)
FUSION_STRENGTH = 1.0

# Cost of each action given the true class (rows: truth, columns: action).
# Missing a phishing message is the most expensive mistake; "review" is a
# cheap, cautious action that asks the user to verify through a trusted channel.
COST_MATRIX = {
    "safe":     {"safe": 0.0, "spam": 2.0, "phishing": 4.0, "review": 1.5},
    "spam":     {"safe": 1.0, "spam": 0.0, "phishing": 2.0, "review": 1.0},
    "phishing": {"safe": 6.0, "spam": 4.0, "phishing": 0.0, "review": 1.5},
}
MIN_CONTENT_TOKENS = 3         # fewer meaningful words than this -> "insufficient"
MIN_KNOWN_TOKENS = 2           # words the model has seen in training

# Indicator severities that block a "safe" verdict on their own.
BLOCKING_SEVERITIES = {"critical"}

# ----------------------------------------------------------------- brand / UI
APP_NAME = "ScamSense"
APP_TAGLINE = "An intelligent agent that detects spam and phishing in emails and SMS"
PALETTE = {
    "night": "#0B1220",
    "panel": "#121B2E",
    "panel_2": "#18233A",
    "line": "#26334D",
    "text": "#E7ECF5",
    "muted": "#93A0B8",
    "accent": "#4C8DFF",
    "accent_2": "#22C7D6",
}
CHART_COLORS = {"safe": "#2BB673", "spam": "#E9A23B", "phishing": "#EF5350",
                "review": "#9B8AFB", "insufficient": "#7C8BA1"}
