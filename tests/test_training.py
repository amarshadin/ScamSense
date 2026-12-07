"""Corpus integrity and the training / evaluation outputs."""
import json

import pandas as pd

import settings
from training.train import select_model


def test_corpus_shape_and_balance():
    df = pd.read_csv(settings.CORPUS_FILE)
    assert set(df.label) == set(settings.LABELS)
    assert len(df) >= 600 and df.family.nunique() >= 100
    assert df.text.str.lower().is_unique
    shares = df.label.value_counts(normalize=True)
    assert shares.min() > 0.25
    # every family belongs to exactly one label
    assert (df.groupby("family").label.nunique() == 1).all()


def test_challenge_set_is_separate_from_corpus():
    corpus = set(pd.read_csv(settings.CORPUS_FILE).text.str.lower())
    ch = pd.read_csv(settings.CHALLENGE_FILE)
    assert len(ch) == 48
    assert not corpus & set(ch.text.str.lower())


def test_model_selection_rule_prefers_calibration_within_tolerance():
    comp = {"A": {"macro_f1_mean": 0.91, "log_loss_mean": 0.45},
            "B": {"macro_f1_mean": 0.90, "log_loss_mean": 0.24},
            "C": {"macro_f1_mean": 0.80, "log_loss_mean": 0.10}}
    assert select_model(comp) == "B"


def test_metrics_file_is_complete():
    m = json.loads(settings.REPORT_FILE.read_text())
    assert m["selected_model"] in m["model_comparison_cv"]
    assert m["split"]["test_families"] > 0
    assert len(m["holdout"]["confusion_matrix"]) == 3
    assert "agent" in m and m["agent"]["agent_holdout"]["phishing_missed_as_safe"] == 0


def test_detector_probabilities(detector):
    p = detector.probabilities("your account will be blocked update kyc linktoken")
    assert set(p) == set(settings.LABELS)
    assert abs(sum(p.values()) - 1) < 1e-6
    assert max(p, key=p.get) == "phishing"
