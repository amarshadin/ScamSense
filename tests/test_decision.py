"""FUSE and DECIDE: evidence fusion and minimum-expected-cost decisions."""
import pytest

import settings
from core import decide
from core.inspect import make_hit

FLAT = {"safe": 1 / 3, "spam": 1 / 3, "phishing": 1 / 3}


def test_fusion_without_evidence_keeps_model_ranking():
    post = decide.fuse({"safe": 0.7, "spam": 0.2, "phishing": 0.1}, [])
    assert max(post, key=post.get) == "safe"
    assert sum(post.values()) == pytest.approx(1.0)


def test_rule_evidence_shifts_posterior():
    hits = [make_hit("asks_secret_code"), make_hit("lookalike_domain")]
    post = decide.fuse({"safe": 0.8, "spam": 0.1, "phishing": 0.1}, hits)
    assert post["phishing"] > 0.8


def test_strength_zero_means_model_only():
    probs = {"safe": 0.6, "spam": 0.3, "phishing": 0.1}
    post = decide.fuse(probs, [make_hit("asks_secret_code")], strength=0.0)
    assert max(post, key=post.get) == "safe"


def test_expected_costs_follow_cost_matrix():
    costs = decide.expected_costs({"safe": 0.0, "spam": 0.0, "phishing": 1.0})
    assert costs == {a: settings.COST_MATRIX["phishing"][a] for a in costs}


def test_confident_decisions():
    assert decide.decide({"safe": 0.97, "spam": 0.02, "phishing": 0.01}, [], 10, 10)[0] == "safe"
    assert decide.decide({"safe": 0.02, "spam": 0.96, "phishing": 0.02}, [], 10, 10)[0] == "spam"
    assert decide.decide({"safe": 0.02, "spam": 0.02, "phishing": 0.96}, [], 10, 10)[0] == "phishing"


def test_uncertain_case_goes_to_review():
    assert decide.decide({"safe": 0.55, "spam": 0.05, "phishing": 0.40}, [], 10, 10)[0] == "review"


def test_critical_indicator_blocks_safe():
    verdict, _, notes = decide.decide({"safe": 0.97, "spam": 0.02, "phishing": 0.01},
                                      [make_hit("remote_access_app")], 10, 10)
    assert verdict == "review" and notes


def test_too_little_text_is_insufficient():
    assert decide.decide(FLAT, [], 1, 1)[0] == "insufficient"
    # ...unless there is a warning sign
    assert decide.decide(FLAT, [make_hit("shortened_link")], 1, 1)[0] != "insufficient"


def test_risk_score_range():
    assert decide.risk_score({"safe": 1.0, "spam": 0.0, "phishing": 0.0}) == 0
    assert decide.risk_score({"safe": 0.0, "spam": 0.0, "phishing": 1.0}) == 100
