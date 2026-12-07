"""RECALL and RECORD: the agent's memory.

Memory gives the agent three abilities a stateless classifier lacks:
  1. user corrections are recalled for identical messages (same fingerprint),
  2. a per-sender history (how often this sender was flagged or confirmed),
  3. a user watchlist of trusted and blocked senders/domains.
These are returned as extra evidence (Hits) so that they flow through the same
fusion step as every other indicator, and as notes for the explanation.
"""
from __future__ import annotations

from core.models import Hit, Observation
from storage.repository import Repository


class AgentMemory:
    def __init__(self, repo: Repository) -> None:
        self.repo = repo

    def recall(self, obs: Observation) -> tuple[list[Hit], list[str], str | None]:
        """Return (memory hits, notes, label forced by a stored correction)."""
        hits: list[Hit] = []
        notes: list[str] = []
        forced: str | None = None

        correction = self.repo.correction_for(obs.fingerprint)
        if correction:
            forced = correction["user_label"]
            notes.append(f"You previously marked this exact message as {forced} (case #{correction['id']}); "
                         "your correction was applied.")

        domains = [obs.sender_domain] if obs.sender_domain else []
        status = self.repo.watch_status(obs.sender, domains)
        if status:
            kind, entry = status
            if kind == "blocked":
                hits.append(Hit(id="blocked_sender", title="Sender is on your blocked list", supports="phishing",
                                weight=3.0, severity="critical", source="memory", evidence=entry,
                                explain="You added this sender or domain to your blocked list."))
                notes.append(f"Sender matches your blocked list entry '{entry}'.")
            else:
                hits.append(Hit(id="trusted_sender", title="Sender is on your trusted list", supports="safe",
                                weight=1.5, severity="info", source="memory", evidence=entry,
                                explain="You marked this sender or domain as trusted."))
                notes.append(f"Sender matches your trusted list entry '{entry}'.")

        history = self.repo.sender_history(obs.sender)
        if history.get("confirmed_phishing"):
            hits.append(Hit(id="sender_reported_before", title="Sender was confirmed as phishing before",
                            supports="phishing", weight=2.0, severity="critical", source="memory",
                            evidence=f"{history['confirmed_phishing']} earlier report(s)",
                            explain="You confirmed an earlier message from this sender as phishing."))
            notes.append(f"This sender sent {history['confirmed_phishing']} message(s) you confirmed as phishing.")
        elif history.get("scans", 0) >= 2 and history.get("phishing", 0) >= 2:
            hits.append(Hit(id="sender_flagged_before", title="Sender was flagged repeatedly",
                            supports="phishing", weight=0.8, severity="warning", source="memory",
                            evidence=f"{history['phishing']} of {history['scans']} earlier scans",
                            explain="Earlier messages from this sender were classified as phishing."))
            notes.append(f"{history['phishing']} of {history['scans']} earlier messages from this sender "
                         "were flagged as phishing.")
        return hits, notes, forced

    def record(self, report) -> int:
        return self.repo.save_scan(report)
