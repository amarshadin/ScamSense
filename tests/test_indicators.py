"""INSPECT: the rule catalogue and its guards."""
import pytest

from core.inspect import catalogue, inspect
from core.observe import observe


def ids(text, sender=""):
    return {h.id for h in inspect(observe(text, sender))}


def test_catalogue_is_valid():
    cat = catalogue()
    assert len(cat) >= 25
    for spec in cat.values():
        assert spec.supports in {"phishing", "spam", "safe"}
        assert spec.severity in {"info", "warning", "critical"}
        assert spec.weight > 0


@pytest.mark.parametrize("text,expected", [
    ("Please share the OTP you received to cancel the order", "asks_secret_code"),
    ("Verify your password and card number at the link", "asks_credentials"),
    ("Your account will be blocked today", "threat_of_loss"),
    ("Pay a processing fee of Rs 99 to receive the loan", "advance_fee"),
    ("Enter your UPI PIN to receive the money", "receive_money_pin"),
    ("Install AnyDesk and share the code", "remote_access_app"),
    ("Buy gift cards and email me the codes", "gift_card_or_wire"),
    ("Open Invoice_22.zip and enable macros", "risky_attachment"),
    ("Flat 50% off on shoes, limited stock", "marketing_language"),
    ("Reply STOP to opt out", "opt_out_footer"),
])
def test_pattern_indicators_fire(text, expected):
    assert expected in ids(text)


def test_negation_guard_ignores_safety_advice():
    found = ids("123456 is your OTP. Do not share this OTP with anyone.", "VM-HDFCBK")
    assert "asks_secret_code" not in found
    assert {"safety_advice", "official_sender"} <= found


def test_unless_guard_allows_delivery_otp():
    assert "asks_secret_code" not in ids("Share OTP 4821 with the delivery agent only at the time of delivery.")


def test_everyday_cancellation_is_not_a_threat():
    assert "threat_of_loss" not in ids("Class is cancelled tomorrow, sir is out of station.")


def test_link_indicators():
    found = ids("Update now http://185.22.33.44/sbi/login or https://bit.ly/x or http://hdfc-verify.top/a")
    assert {"ip_address_link", "shortened_link", "lookalike_domain", "risky_tld", "insecure_link"} <= found


def test_sender_brand_mismatch_and_official_sender():
    assert "brand_sender_mismatch" in ids("Your Netflix payment failed", "billing@netflix-help.info")
    assert "official_sender" in ids("Your Netflix receipt", "billing@netflix.com")
    assert "official_sender" not in ids("Your bank account", "someone@gmail.com")
    assert "personal_number_sender" in ids("Your bank KYC is pending", "+91 9876543210")


def test_hits_are_sorted_by_severity():
    hits = inspect(observe("Share your OTP now. Flat 50% off!", ""))
    order = {"critical": 0, "warning": 1, "info": 2}
    assert [order[h.severity] for h in hits] == sorted(order[h.severity] for h in hits)


def test_spans_point_at_the_evidence():
    obs = observe("Hello. Your account will be blocked today.")
    hit = next(h for h in inspect(obs) if h.id == "threat_of_loss")
    s, e = hit.spans[0]
    assert "blocked" in obs.body[s:e]
