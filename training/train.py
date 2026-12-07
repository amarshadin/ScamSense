"""Train and select the ScamSense message classifier.

Steps
1. Load corpus/messages.csv and normalise each message exactly as the agent does.
2. Hold out 25% of message *families* (stratified, grouped) as an unseen test set.
3. Compare four candidate classifiers with grouped 5-fold cross-validation on
   the training families and pick the one with the best macro F1-score.
4. Report the chosen model on the held-out families.
5. Refit the chosen model on every message and save it for the app.

Run:  python -m training.train            (add --with-feedback to include user corrections)
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             log_loss, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

import settings
from core.observe import observe

LABELS = list(settings.LABELS)
F1_TOLERANCE = 0.02


def feature_union() -> FeatureUnion:
    """Word uni/bi-grams capture phrases ("share the otp"); character n-grams
    capture spelling variants and obfuscation ("verifyy", "acc0unt")."""
    return FeatureUnion([
        ("words", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                                  token_pattern=r"(?u)\b[a-z]{2,}\b|[!%?]", min_df=1)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
    ])


def candidates() -> dict[str, object]:
    return {
        "Complement Naive Bayes": ComplementNB(alpha=0.3),
        "Logistic Regression": LogisticRegression(C=8.0, max_iter=3000, class_weight="balanced"),
        "Linear SVM (calibrated)": CalibratedClassifierCV(LinearSVC(C=0.6, class_weight="balanced"), cv=3),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=settings.SEED,
                                                class_weight="balanced_subsample", n_jobs=-1),
    }


def make_pipeline(name: str) -> Pipeline:
    return Pipeline([("features", feature_union()), ("clf", candidates()[name])])


def load_corpus(with_feedback: bool = False) -> pd.DataFrame:
    df = pd.read_csv(settings.CORPUS_FILE)
    if with_feedback:
        from storage.repository import Repository
        extra = Repository().feedback_examples()
        if len(extra):
            extra = extra.assign(family=[f"feedback_{i}" for i in range(len(extra))])
            df = pd.concat([df, extra], ignore_index=True)
    df["model_text"] = [observe(t, s, c).model_text for t, s, c in zip(df.text, df.sender.fillna(""), df.channel)]
    return df


def holdout_split(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedGroupKFold(n_splits=round(1 / settings.HOLDOUT_FRACTION), shuffle=True,
                                    random_state=settings.SEED)
    train_idx, test_idx = next(splitter.split(df.model_text, df.label, df.family))
    return train_idx, test_idx


def grouped_cv(name: str, df: pd.DataFrame) -> dict:
    cv = StratifiedGroupKFold(n_splits=settings.CV_SPLITS, shuffle=True, random_state=settings.SEED)
    f1s, accs, phish_rec, losses = [], [], [], []
    for tr, te in cv.split(df.model_text, df.label, df.family):
        pipe = make_pipeline(name).fit(df.model_text.iloc[tr], df.label.iloc[tr])
        proba = pipe.predict_proba(df.model_text.iloc[te])
        pred = pipe.classes_[proba.argmax(axis=1)]
        truth = df.label.iloc[te]
        losses.append(log_loss(truth, proba, labels=pipe.classes_))
        f1s.append(f1_score(truth, pred, average="macro"))
        accs.append(accuracy_score(truth, pred))
        phish_rec.append(recall_score(truth, pred, labels=["phishing"], average="macro", zero_division=0))
    return {"macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)),
            "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "phishing_recall_mean": float(np.mean(phish_rec)),
            "log_loss_mean": float(np.mean(losses)), "log_loss_std": float(np.std(losses))}


def select_model(comparison: dict) -> str:
    """The agent decides by expected cost, so it needs trustworthy probabilities,
    not only correct labels. Among the models whose cross-validated macro-F1 is
    within F1_TOLERANCE of the best, pick the one with the lowest log-loss."""
    top_f1 = max(c["macro_f1_mean"] for c in comparison.values())
    shortlist = [n for n, c in comparison.items() if c["macro_f1_mean"] >= top_f1 - F1_TOLERANCE]
    return min(shortlist, key=lambda n: comparison[n]["log_loss_mean"])


def holdout_report(pipe: Pipeline, test: pd.DataFrame) -> dict:
    pred = pipe.predict(test.model_text)
    report = classification_report(test.label, pred, labels=LABELS, output_dict=True, zero_division=0)
    wrong = test.assign(predicted=pred)[test.label.values != pred]
    return {
        "accuracy": float(accuracy_score(test.label, pred)),
        "macro_f1": float(f1_score(test.label, pred, average="macro")),
        "per_class": {k: {m: float(report[k][m]) for m in ("precision", "recall", "f1-score", "support")}
                      for k in LABELS},
        "confusion_matrix": confusion_matrix(test.label, pred, labels=LABELS).tolist(),
        "misclassified": [{"text": r.text[:220], "true": r.label, "predicted": r.predicted}
                          for r in wrong.itertuples()][:12],
    }


def train(save: bool = True, with_feedback: bool = False, verbose: bool = True,
          fixed_model: str | None = None) -> dict:
    started = time.time()
    df = load_corpus(with_feedback)
    train_idx, test_idx = holdout_split(df)
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]

    comparison = {}
    names = [fixed_model] if fixed_model else list(candidates())
    for name in names:
        comparison[name] = grouped_cv(name, train_df)
        if verbose:
            c = comparison[name]
            print(f"  {name:<26} macro-F1 {c['macro_f1_mean']:.3f} ± {c['macro_f1_std']:.3f}   "
                  f"log-loss {c['log_loss_mean']:.3f}   phishing recall {c['phishing_recall_mean']:.3f}")
    best = select_model(comparison)

    holdout_pipe = make_pipeline(best).fit(train_df.model_text, train_df.label)
    holdout = holdout_report(holdout_pipe, test_df)
    holdout_by_model = {}
    if not fixed_model:
        for name in names:
            p = make_pipeline(name).fit(train_df.model_text, train_df.label)
            pr = p.predict(test_df.model_text)
            holdout_by_model[name] = {"accuracy": float(accuracy_score(test_df.label, pr)),
                                      "macro_f1": float(f1_score(test_df.label, pr, average="macro"))}

    final = make_pipeline(best).fit(df.model_text, df.label)
    metrics = {
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "selected_model": best,
        "corpus": {"messages": int(len(df)), "families": int(df.family.nunique()),
                   "per_label": {k: int(v) for k, v in df.label.value_counts().items()},
                   "per_channel": {k: int(v) for k, v in df.channel.value_counts().items()}},
        "split": {"train_messages": int(len(train_df)), "test_messages": int(len(test_df)),
                  "train_families": int(train_df.family.nunique()),
                  "test_families": int(test_df.family.nunique())},
        "model_comparison_cv": comparison,
        "model_comparison_holdout": holdout_by_model,
        "holdout": holdout,
        "features": int(sum(len(t.vocabulary_) for _, t in final.named_steps["features"].transformer_list)),
        "with_feedback": with_feedback,
        "train_seconds": round(time.time() - started, 1),
    }
    if save:
        settings.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": final, "model_name": best, "labels": LABELS}, settings.MODEL_FILE)
        previous = json.loads(settings.REPORT_FILE.read_text()) if settings.REPORT_FILE.exists() else {}
        if "agent" in previous:
            metrics["agent"] = previous["agent"]
        settings.REPORT_FILE.write_text(json.dumps(metrics, indent=2))
    if verbose:
        print(f"Selected: {best}. Hold-out accuracy {holdout['accuracy']:.3f}, "
              f"macro-F1 {holdout['macro_f1']:.3f} on {len(test_df)} unseen-family messages.")
    return metrics


def fit_deployment_model() -> None:
    """Fast path used by the app on first launch: reuse the selected model name."""
    name = None
    if settings.REPORT_FILE.exists():
        name = json.loads(settings.REPORT_FILE.read_text()).get("selected_model")
    df = load_corpus()
    pipe = make_pipeline(name or "Logistic Regression").fit(df.model_text, df.label)
    settings.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "model_name": name or "Logistic Regression", "labels": LABELS},
                settings.MODEL_FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--with-feedback", action="store_true", help="include corrections saved by users")
    args = parser.parse_args()
    train(with_feedback=args.with_feedback)
