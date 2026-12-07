"""The SQLite case store."""
import pytest

from storage.repository import Repository


@pytest.fixture
def repo(db_file):
    return Repository(db_file)


def _scan(agent, text, sender=""):
    return agent.scan(text, sender)


def test_save_and_read_back(agent):
    r = _scan(agent, "Your account will be suspended, verify now http://bank-verify.top", "+91 9888888888")
    rec = agent.repo.get_scan(r.scan_id)
    assert rec["verdict"] == r.verdict and rec["sender"] == "+91 9888888888"
    assert '"trace"' in rec["report_json"]
    ind = agent.repo.indicator_counts()
    assert "threat_of_loss" in set(ind.indicator_id)


def test_filters(agent):
    _scan(agent, "Flat 50% off on shoes. Reply STOP to opt out", "AD-SHOEZZ")
    _scan(agent, "See you at the library at 4 with the notes", "+91 9447000000")
    assert len(agent.repo.scans()) == 2
    assert len(agent.repo.scans(search="library")) == 1
    assert len(agent.repo.scans(verdicts=["spam"])) == 1
    assert len(agent.repo.scans(channel="email")) == 0
    assert len(agent.repo.scans(reviewed="yes")) == 0


def test_feedback_validation_and_examples(agent):
    r = _scan(agent, "See you at the library at 4 with the notes")
    with pytest.raises(ValueError):
        agent.repo.record_feedback(r.scan_id, "maybe")
    agent.repo.record_feedback(r.scan_id, "safe", "friend")
    ex = agent.repo.feedback_examples()
    assert list(ex.label) == ["safe"]
    assert agent.repo.correction_for(r.observation.fingerprint)["user_label"] == "safe"


def test_delete_and_clear(agent):
    a = _scan(agent, "one message about the exam timetable for next week")
    _scan(agent, "another message about the lab record submission")
    assert agent.repo.delete_scans([a.scan_id]) == 1
    assert agent.repo.count() == 1
    agent.repo.clear_scans()
    assert agent.repo.count() == 0


def test_watchlist_upsert_and_lookup(repo):
    repo.add_watch("scam-domain.top", "blocked", "seen in SMS")
    repo.add_watch("SCAM-DOMAIN.top", "trusted")  # same entry, case-insensitive -> updated
    wl = repo.watchlist()
    assert len(wl) == 1 and wl.iloc[0].list_type == "trusted"
    assert repo.watch_status("x@scam-domain.top", ["scam-domain.top"]) == ("trusted", "scam-domain.top")
    repo.remove_watch(int(wl.iloc[0].id))
    assert repo.watchlist().empty
    with pytest.raises(ValueError):
        repo.add_watch("   ", "blocked")


def test_sender_history(agent):
    for _ in range(2):
        _scan(agent, "Your SBI account will be blocked today, update KYC at http://sbi-kyc.top", "+91 9222222222")
    hist = agent.repo.sender_history("+91 9222222222")
    assert hist["scans"] == 2 and hist["phishing"] == 2
