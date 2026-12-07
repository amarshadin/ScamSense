"""Link inspection: domain parsing, shorteners, raw IPs and brand lookalikes."""
from __future__ import annotations

import ipaddress
import re
import tomllib
from functools import lru_cache
from urllib.parse import urlsplit

import settings
from core.models import Link

SECOND_LEVEL = {"co.in", "gov.in", "nic.in", "ac.in", "edu.in", "org.in", "net.in", "bank.in",
                "co.uk", "ac.uk", "com.au"}
GENERIC_ROOTS = {"pay", "live", "office", "outlook", "mail", "online"}
LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})


@lru_cache(maxsize=1)
def knowledge() -> dict:
    with open(settings.DOMAIN_FILE, "rb") as fh:
        return tomllib.load(fh)


def official_domains() -> dict[str, str]:
    """Map every official domain to its brand key."""
    return {d: brand for brand, ds in knowledge()["brands"].items() for d in ds}


def registrable(host: str) -> str:
    parts = host.split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in SECOND_LEVEL:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def is_official(domain: str) -> str | None:
    """Brand key if the domain (or a parent of it) is official, else None."""
    table = official_domains()
    parts = domain.split(".")
    for i in range(len(parts) - 1):
        candidate = ".".join(parts[i:])
        if candidate in table:
            return table[candidate]
    return None


def imitated_brand(host: str) -> str | None:
    """Brand key that a non-official host pretends to be, if any."""
    if is_official(host):
        return None
    reg = registrable(host)
    suffix = reg.split(".", 1)[1] if "." in reg else ""
    stem = host[: -len(suffix) - 1] if suffix and host.endswith("." + suffix) else host
    words = [w for w in re.split(r"[.\-_]", stem.translate(LEET)) if w]
    brands = knowledge()["brands"]
    for brand, domains in brands.items():
        roots = ({brand} | {d.split(".")[0] for d in domains}) - GENERIC_ROOTS
        for root in roots:
            if len(root) < 4:
                if root in words:
                    return brand
                continue
            if any(root in w for w in words):
                return brand
            if any(len(w) >= 5 and _edit_distance(w, root) == 1 for w in words):
                return brand
    return None


def inspect(url: str) -> Link:
    target = url if re.match(r"^[a-z]+://", url, re.I) else "http://" + url
    parts = urlsplit(target)
    host = (parts.hostname or "").lower().rstrip(".")
    try:
        ipaddress.ip_address(host)
        is_ip = True
    except ValueError:
        is_ip = False
    domain = host if is_ip else registrable(host)
    tld = "" if is_ip else host.rsplit(".", 1)[-1]
    general = knowledge()["general"]
    official = None if is_ip else is_official(host)
    return Link(
        raw=url, host=host, domain=domain, tld=tld,
        https=url.lower().startswith("https://"),
        is_ip=is_ip,
        is_shortener=domain in general["shorteners"],
        is_official=official is not None,
        imitates=None if (is_ip or official) else imitated_brand(host),
    )
