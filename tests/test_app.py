"""UI tests with Streamlit's AppTest: every page renders and the main flows work."""
import pytest
from streamlit.testing.v1 import AppTest

import settings

VIEWS = ["views/scan.py", "views/overview.py", "views/case_log.py", "views/insights.py",
         "views/watchlist.py", "views/about.py"]


@pytest.fixture
def app(db_file):
    at = AppTest.from_file(str(settings.ROOT / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, at.exception
    return at


def _scan(app, text, sender=""):
    app.switch_page("views/scan.py").run()
    app.text_area(key="scan_text").set_value(text)
    app.text_input(key="scan_sender").set_value(sender)
    next(b for b in app.button if b.label == "Scan message").click()
    app.run()
    assert not app.exception, app.exception
    return app.session_state["report"]


@pytest.mark.parametrize("view", VIEWS)
def test_every_view_renders_with_empty_database(app, view):
    app.switch_page(view).run()
    assert not app.exception, app.exception


def test_scan_flow_shows_verdict_and_tabs(app):
    report = _scan(app, "Your SBI account will be blocked today. Update KYC at http://sbi-kyc.top/login",
                   "+91 9876543210")
    assert report.verdict == "phishing" and report.scan_id
    assert len(app.tabs) == 4


def test_example_picker_fills_the_form(app):
    app.switch_page("views/scan.py").run()
    app.selectbox(key="example_choice").set_value("Genuine OTP (SMS)").run()
    assert "OTP" in app.text_area(key="scan_text").value
    assert app.text_input(key="scan_sender").value == "VM-HDFCBK"


def test_feedback_through_the_ui(app):
    report = _scan(app, "Exclusive membership renewal, contact the desk for the benefits list")
    app.radio(key=f"fb_label_{report.scan_id}").set_value("spam")
    next(b for b in app.button if b.label == "Save feedback").click()
    app.run()
    assert not app.exception
    from storage.repository import Repository
    assert Repository().get_scan(report.scan_id)["user_label"] == "spam"


def test_block_sender_button(app):
    _scan(app, "Please call me back about the pending payment today", "+91 9333333333")
    next(b for b in app.button if b.label == "Block sender").click()
    app.run()
    from storage.repository import Repository
    assert "+91 9333333333" in set(Repository().watchlist().entry)


def test_demo_messages_then_all_views(app):
    app.switch_page("views/overview.py").run()
    next(b for b in app.button if b.label == "Scan demo messages").click()
    app.run()
    assert not app.exception
    from storage.repository import Repository
    assert Repository().count() == 12
    for view in VIEWS:
        app.switch_page(view).run()
        assert not app.exception, (view, app.exception)


def test_case_log_search(app):
    _scan(app, "See you at the library at 4 with the DBMS notes", "+91 9447000000")
    _scan(app, "Flat 50% off on shoes this weekend. Reply STOP to opt out", "AD-SHOEZZ")
    app.switch_page("views/case_log.py").run()
    assert "2 cases shown of 2" in [c.value for c in app.caption]
    app.text_input(key="log_search").set_value("library").run()
    assert "1 case shown of 2" in [c.value for c in app.caption]


def test_watchlist_add(app):
    app.switch_page("views/watchlist.py").run()
    app.text_input[0].set_value("bad-domain.top")
    next(b for b in app.button if b.label == "Add to watchlist").click()
    app.run()
    assert not app.exception
    from storage.repository import Repository
    assert "bad-domain.top" in set(Repository().watchlist().entry)
