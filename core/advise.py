"""ADVISE: turn a verdict and its evidence into practical guidance."""
from __future__ import annotations

import tomllib
from functools import lru_cache

import settings
from core import links as link_tools
from core.models import Hit, Observation


@lru_cache(maxsize=1)
def playbooks() -> dict:
    with open(settings.PLAYBOOK_FILE, "rb") as fh:
        return tomllib.load(fh)


def advise(verdict: str, hits: list[Hit], obs: Observation) -> tuple[str, list[str], list[str]]:
    book = playbooks()
    entry = book["verdict"][verdict]
    tips: list[str] = []
    if verdict in ("phishing", "review"):
        for h in hits:
            tip = book["tips"].get(h.id)
            if tip and tip not in tips:
                tips.append(tip)
        brands = link_tools.knowledge()["brands"]
        for link in obs.links:
            if link.imitates:
                real = " or ".join(brands[link.imitates][:2])
                note = f"{link.host} is not an official address. The real {link.imitates.upper()} site is {real}."
                if note not in tips:
                    tips.insert(0, note)
    return entry["headline"], list(entry["actions"]), tips[:5]
