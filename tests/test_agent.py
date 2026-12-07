"""The complete agent cycle, including memory."""
import pytest

STEPS = ["Observe", "Inspect", "Recall", "Predict", "Fuse", "Decide", "Advise", "Reflect", "Record"]


@pytest.mark.parametrize("text,sender,expected", [
    ("Dear customer your SBI account will be blocked today. Update KYC now http://sbi-kyc-update.xyz/login",
     "+91 9876543210", "phishing"),
    ("Your parcel is on hold. Pay Rs 25 redelivery fee at https://bit.ly/3abcDe within 12 hours", "", "phishing"),
    ("482913 is your OTP for login. Do not share it with anyone. -HDFC Bank", "VM-HDFCBK", "safe"),
    ("MEGA SALE! Flat 60% off on sneakers. Shop now www.shoe-deals.store Reply STOP to opt out", "AD-SHOEZZ", "spam"),
    ("Hey are we still meeting at the library at 4? Bring the DBMS notes.", "+91 9447012345", "safe"),
    ("Install AnyDesk and share the code with our officer to stop the transaction", "+91 9000000000", "phishing"),
])
def test_end_to_end_verdicts(agent, text, sender, expected):
    report = agent.scan(text, sender, save=False)
    assert report.verdict == expected, (report.verdict, report.reasons)


def test_trace_has_all_nine_steps_and_record(agent):
    report = agent.scan("Your account will be blocked, verify at http://x-bank.top", "")
    assert [s.step for s in report.trace] == STEPS
    assert report.scan_id and agent.repo.count() == 1
    assert 0 <= report.risk_score <= 100
    assert report.actions and report.reasons


def test_preview_mode_does_not_save(agent):
    agent.scan("hello there, see you tomorrow at the bus stop", save=False)
    assert agent.repo.count() == 0


def test_short_input_asks_for_more_context(agent):
    report = agent.scan("ok")
    assert report.verdict == "insufficient" and report.ask_feedback


def test_lookalike_link_gets_specific_tip(agent):
    report = agent.scan("Your Amazon account is locked. Verify at https://amaz0n-secure.top/verify")
    assert any("amazon.in" in t for t in report.tips)


def test_feedback_is_recalled_for_the_same_message(agent):
    text = "Exclusive club membership renewal, contact the desk for details about benefits"
    first = agent.scan(text)
    agent.feedback(first.scan_id, "phishing", "known scam")
    second = agent.scan(text)
    assert second.verdict == "phishing"
    assert any("previously marked" in n for n in second.memory_notes)


def test_blocked_sender_raises_risk(agent):
    msg = "Hello, please check the document I mentioned yesterday and let me know your thoughts."
    before = agent.scan(msg, "unknown@weird-mail.com", save=False)
    agent.repo.add_watch("unknown@weird-mail.com", "blocked")
    after = agent.scan(msg, "unknown@weird-mail.com", save=False)
    assert after.risk_score > before.risk_score
    assert after.verdict in ("phishing", "review")


def test_trusted_sender_cannot_override_critical_signs(agent):
    agent.repo.add_watch("friend@gmail.com", "trusted")
    report = agent.scan("Please send me the OTP you just received, it's urgent", "friend@gmail.com", save=False)
    assert report.verdict != "safe"


def test_confirmed_phishing_sender_is_remembered(agent):
    first = agent.scan("Your KYC is pending, call our officer now", "+91 9111111111")
    agent.feedback(first.scan_id, "phishing")
    second = agent.scan("Hello sir, please call back regarding your pending request", "+91 9111111111", save=False)
    assert any(h.id == "sender_reported_before" for h in second.hits)


def test_explanation_lists_influential_words(agent):
    report = agent.scan("Congratulations you have won a lottery, claim your prize now", save=False)
    assert report.influential_words
    assert all(v > 0 for _, v in report.influential_words)
