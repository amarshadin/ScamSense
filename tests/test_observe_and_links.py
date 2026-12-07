"""OBSERVE and link inspection."""
from core import links
from core.observe import normalise_for_model, observe


def test_email_headers_are_separated():
    obs = observe("From: alerts@hdfcbank.com\nSubject: Statement ready\nYour statement is ready.")
    assert obs.subject == "Statement ready"
    assert obs.sender == "alerts@hdfcbank.com"
    assert obs.sender_kind == "email" and obs.sender_domain == "hdfcbank.com"
    assert obs.channel == "email"
    assert obs.body == "Your statement is ready."


def test_sender_kinds():
    assert observe("hi", sender="VM-HDFCBK").sender_kind == "sms_header"
    assert observe("hi", sender="+91 9876543210").sender_kind == "phone"
    assert observe("hi").sender_kind == "unknown"


def test_extraction_of_links_phones_and_amounts():
    obs = observe("Pay Rs. 1,250 at https://bit.ly/abc or www.example.com/pay, call 9876543210")
    assert [l.host for l in obs.links] == ["bit.ly", "www.example.com"]
    assert obs.phones and obs.amounts == ["Rs. 1,250"]
    assert obs.channel == "sms"


def test_normalisation_replaces_volatile_values():
    t = normalise_for_model("Pay Rs 500 now at http://x.xyz/a or call +91 9876543210, OTP 123456!!")
    assert "moneytoken" in t and "linktoken" in t and "phonetoken" in t and "numtoken" in t
    assert "500" not in t and "!" in t


def test_fingerprint_ignores_whitespace_but_not_words():
    a, b = observe("Your  parcel is held"), observe("Your parcel is held")
    assert a.fingerprint == b.fingerprint
    assert observe("Your parcel is lost").fingerprint != a.fingerprint


def test_official_and_lookalike_domains():
    assert links.inspect("https://www.amazon.in/orders").is_official
    assert links.inspect("https://accounts.google.com").is_official
    assert links.inspect("http://amaz0n-rewards.shop/x").imitates == "amazon"
    assert links.inspect("https://paypa1.com/login").imitates == "paypal"
    assert links.inspect("sbi-kyc-update.top/login").imitates == "sbi"
    assert links.inspect("https://news.live").imitates is None


def test_ip_shortener_and_registrable_domain():
    assert links.inspect("http://185.10.20.30/login").is_ip
    assert links.inspect("https://bit.ly/x").is_shortener
    assert links.registrable("mail.college.ac.in") == "college.ac.in"
    assert links.registrable("a.b.example.com") == "example.com"
