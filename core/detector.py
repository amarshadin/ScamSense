"""PREDICT: the statistical part of the agent.

Wraps the scikit-learn pipeline chosen by training/train.py. Besides class
probabilities it offers a model-agnostic explanation: each distinct word is
removed from the message in turn and the drop in the predicted class
probability is measured (occlusion analysis). Words whose removal lowers the
probability the most are the words that pushed the model towards its answer.
"""
from __future__ import annotations

import re
import threading

import joblib
import numpy as np

import settings
from core.observe import STOPWORDS

_lock = threading.Lock()


class Detector:
    def __init__(self, pipeline=None, model_name: str | None = None) -> None:
        if pipeline is None:
            with _lock:
                if not settings.MODEL_FILE.exists():
                    from training.train import fit_deployment_model
                    fit_deployment_model()
                bundle = joblib.load(settings.MODEL_FILE)
            pipeline, model_name = bundle["pipeline"], bundle["model_name"]
        self.pipeline = pipeline
        self.model_name: str = model_name or "custom model"
        self.labels: list[str] = list(self.pipeline.classes_)
        words = self.pipeline.named_steps["features"].transformer_list[0][1]
        self.vocabulary = set(words.vocabulary_)

    def probabilities(self, model_text: str) -> dict[str, float]:
        probs = self.pipeline.predict_proba([model_text])[0]
        return {label: float(p) for label, p in zip(self.labels, probs)}

    def known_tokens(self, tokens: list[str]) -> list[str]:
        return [t for t in tokens if t in self.vocabulary]

    def _scores(self, texts: list[str]) -> np.ndarray:
        """Per-class scores used for explanations: the linear decision margin when
        the classifier has one (averaged over calibration folds), otherwise the
        log-probability. Margins keep word influence visible even when the
        calibrated probability is already close to 1."""
        clf = self.pipeline.named_steps["clf"]
        X = self.pipeline.named_steps["features"].transform(texts)
        if hasattr(clf, "calibrated_classifiers_"):
            return np.mean([c.estimator.decision_function(X) for c in clf.calibrated_classifiers_], axis=0)
        if hasattr(clf, "decision_function"):
            return clf.decision_function(X)
        return np.log(np.clip(clf.predict_proba(X), 1e-9, 1.0))

    def explain(self, model_text: str, label: str, top: int = 8) -> list[tuple[str, float]]:
        """Occlusion analysis: (word, influence), where influence is how much the
        score for `label` drops when every occurrence of the word is removed."""
        words = [w for w in dict.fromkeys(re.findall(r"[a-z]{3,}", model_text))
                 if not w.endswith("token") and w not in STOPWORDS]
        if not words:
            return []
        variants = [re.sub(rf"\b{re.escape(w)}\b", " ", model_text) for w in words]
        idx = self.labels.index(label)
        scores = self._scores([model_text] + variants)[:, idx]
        impact = sorted(((w, float(scores[0] - sc)) for w, sc in zip(words, scores[1:])),
                        key=lambda x: x[1], reverse=True)
        return [(w, round(v, 3)) for w, v in impact[:top] if v > 0.005]
