"""Evaluate the complete agent, not just the classifier.

Produces the "agent" section of training/artifacts/metrics.json and the
human-readable docs/evaluation_report.md:

* Ablation on the held-out families: model only vs. rules only vs. fusion.
* Fusion-strength sweep (lambda) to show how much the rules help.
* Cost-sensitive agent decisions: detection rate, false-alarm rate,
  coverage (share decided without "review") and mean cost per message.
* The same agent metrics on the hand-written challenge set.

Run:  python -m training.evaluate      (after python -m training.train)
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import settings
from core import decide
from core.detector import Detector
from core.inspect import inspect
from core.observe import observe
from training.train import holdout_split, load_corpus, make_pipeline

LABELS = list(settings.LABELS)
ACTIONS = ["safe", "spam", "phishing", "review"]
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def _prepare(df: pd.DataFrame, detector: Detector) -> list[dict]:
    rows = []
    for r in df.itertuples():
        obs = observe(r.text, r.sender if isinstance(r.sender, str) else "", r.channel)
        rows.append({"truth": r.label, "obs": obs, "hits": inspect(obs),
                     "probs": detector.probabilities(obs.model_text),
                     "known": len(detector.known_tokens(obs.content_tokens)), "text": r.text})
    return rows


def _agent_verdicts(rows: list[dict], strength: float) -> list[str]:
    out = []
    for r in rows:
        post = decide.fuse(r["probs"], r["hits"], strength)
        verdict, _, _ = decide.decide(post, r["hits"], len(r["obs"].content_tokens), r["known"])
        out.append(verdict)
    return out


def agent_metrics(truth: list[str], verdicts: list[str]) -> dict:
    truth_a, ver = np.array(truth), np.array(["review" if v == "insufficient" else v for v in verdicts])
    cost = np.mean([settings.COST_MATRIX[t][v] for t, v in zip(truth_a, ver)])
    decided = ver != "review"
    phish, safe = truth_a == "phishing", truth_a == "safe"
    cm = pd.crosstab(pd.Categorical(truth_a, LABELS), pd.Categorical(ver, ACTIONS), dropna=False)
    return {
        "messages": int(len(truth_a)),
        "exact_accuracy": float(np.mean(truth_a == ver)),
        "coverage": float(decided.mean()),
        "accuracy_when_decided": float(np.mean(truth_a[decided] == ver[decided])) if decided.any() else 0.0,
        "phishing_detection_rate": float(np.isin(ver[phish], ["phishing", "review"]).mean()),
        "phishing_missed_as_safe": int(np.sum(ver[phish] == "safe")),
        "safe_false_alarm_rate": float(np.isin(ver[safe], ["phishing", "review"]).mean()),
        "safe_flagged_as_phishing": int(np.sum(ver[safe] == "phishing")),
        "mean_cost": float(cost),
        "decision_matrix": {"rows": LABELS, "columns": ACTIONS, "values": cm.values.tolist()},
    }


def ablation(rows: list[dict]) -> dict:
    truth = [r["truth"] for r in rows]
    uniform = {c: 1 / 3 for c in LABELS}
    variants = {
        "Model only": [max(r["probs"], key=r["probs"].get) for r in rows],
        "Rules only": [max(p := decide.fuse(uniform, r["hits"]), key=p.get) for r in rows],
        "Model + rules (fusion)": [max(p := decide.fuse(r["probs"], r["hits"]), key=p.get) for r in rows],
    }
    out = {}
    for name, pred in variants.items():
        out[name] = {"accuracy": float(accuracy_score(truth, pred)),
                     "macro_f1": float(f1_score(truth, pred, average="macro")),
                     "phishing_recall": float(np.mean([p == "phishing" for t, p in zip(truth, pred) if t == "phishing"])),
                     "confusion_matrix": confusion_matrix(truth, pred, labels=LABELS).tolist()}
    return out


def sweep(rows: list[dict]) -> list[dict]:
    truth = [r["truth"] for r in rows]
    out = []
    for lam in LAMBDAS:
        pred = [max(p := decide.fuse(r["probs"], r["hits"], lam), key=p.get) for r in rows]
        m = agent_metrics(truth, _agent_verdicts(rows, lam))
        out.append({"lambda": lam, "macro_f1": float(f1_score(truth, pred, average="macro")),
                    "mean_cost": m["mean_cost"], "phishing_detection_rate": m["phishing_detection_rate"],
                    "safe_false_alarm_rate": m["safe_false_alarm_rate"]})
    return out


def evaluate(write: bool = True, verbose: bool = True) -> dict:
    df = load_corpus()
    tr, te = holdout_split(df)
    metrics = json.loads(settings.REPORT_FILE.read_text())
    name = metrics["selected_model"]
    held_detector = Detector(make_pipeline(name).fit(df.model_text.iloc[tr], df.label.iloc[tr]), name)
    rows = _prepare(df.iloc[te], held_detector)
    truth = [r["truth"] for r in rows]

    deployed = joblib.load(settings.MODEL_FILE) if settings.MODEL_FILE.exists() else None
    dep_detector = Detector(deployed["pipeline"], deployed["model_name"]) if deployed else Detector()
    challenge = pd.read_csv(settings.CHALLENGE_FILE)
    ch_rows = _prepare(challenge, dep_detector)
    ch_truth = [r["truth"] for r in ch_rows]
    ch_verdicts = _agent_verdicts(ch_rows, settings.FUSION_STRENGTH)

    result = {
        "ablation_holdout": ablation(rows),
        "fusion_sweep_holdout": sweep(rows),
        "agent_holdout": agent_metrics(truth, _agent_verdicts(rows, settings.FUSION_STRENGTH)),
        "ablation_challenge": ablation(ch_rows),
        "agent_challenge": agent_metrics(ch_truth, ch_verdicts),
        "challenge_cases": [{"text": r["text"][:160], "truth": r["truth"], "verdict": v}
                            for r, v in zip(ch_rows, ch_verdicts)],
        "cost_matrix": settings.COST_MATRIX,
        "fusion_strength": settings.FUSION_STRENGTH,
    }
    if write:
        metrics["agent"] = result
        settings.REPORT_FILE.write_text(json.dumps(metrics, indent=2))
        write_markdown(metrics)
    if verbose:
        for split in ("ablation_holdout", "ablation_challenge"):
            print(split)
            for k, v in result[split].items():
                print(f"   {k:<24} acc {v['accuracy']:.3f}  macro-F1 {v['macro_f1']:.3f}  phishing recall {v['phishing_recall']:.3f}")
        for split in ("agent_holdout", "agent_challenge"):
            a = result[split]
            print(f"{split}: detection {a['phishing_detection_rate']:.3f}, false alarms {a['safe_false_alarm_rate']:.3f}, "
                  f"coverage {a['coverage']:.3f}, accuracy when decided {a['accuracy_when_decided']:.3f}, cost {a['mean_cost']:.3f}")
    return result


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def write_markdown(m: dict) -> None:
    a = m["agent"]
    lines = [
        "# ScamSense evaluation report", "",
        f"Generated {m['trained_at']}. Corpus: {m['corpus']['messages']} messages in {m['corpus']['families']} "
        f"families. Hold-out: {m['split']['test_messages']} messages from {m['split']['test_families']} families "
        "never seen in training. Challenge set: 48 hand-written messages in a different style.", "",
        "## 1. Classifier selection (grouped 5-fold CV on training families)", "",
        "| Model | Macro-F1 | Accuracy | Log-loss | Phishing recall |", "|---|---|---|---|---|",
    ]
    for name, c in m["model_comparison_cv"].items():
        mark = " **(selected)**" if name == m["selected_model"] else ""
        lines.append(f"| {name}{mark} | {c['macro_f1_mean']:.3f} ± {c['macro_f1_std']:.3f} | "
                     f"{c['accuracy_mean']:.3f} | {c['log_loss_mean']:.3f} | {c['phishing_recall_mean']:.3f} |")
    h = m["holdout"]
    lines += ["", "Selection rule: lowest log-loss among models within 0.02 macro-F1 of the best, because the "
              "agent's cost-based decisions need well-calibrated probabilities.", "",
              f"## 2. Selected classifier on the hold-out families", "",
              f"Accuracy {_pct(h['accuracy'])}, macro-F1 {h['macro_f1']:.3f}.", "",
              "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for k, v in h["per_class"].items():
        lines.append(f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1-score']:.3f} | {int(v['support'])} |")
    for split, title in (("ablation_holdout", "hold-out families"), ("ablation_challenge", "challenge set")):
        lines += ["", f"## 3. Ablation on the {title}", "", "| Variant | Accuracy | Macro-F1 | Phishing recall |",
                  "|---|---|---|---|"]
        for k, v in a[split].items():
            lines.append(f"| {k} | {_pct(v['accuracy'])} | {v['macro_f1']:.3f} | {_pct(v['phishing_recall'])} |")
    lines += ["", "## 4. Fusion strength sweep (hold-out)", "", "| lambda | Macro-F1 | Mean cost | Phishing detected | Safe false alarms |",
              "|---|---|---|---|---|"]
    for s in a["fusion_sweep_holdout"]:
        lines.append(f"| {s['lambda']} | {s['macro_f1']:.3f} | {s['mean_cost']:.3f} | "
                     f"{_pct(s['phishing_detection_rate'])} | {_pct(s['safe_false_alarm_rate'])} |")
    for split, title in (("agent_holdout", "hold-out families"), ("agent_challenge", "challenge set")):
        g = a[split]
        lines += ["", f"## 5. Complete agent decisions on the {title}", "",
                  f"- Phishing detected (phishing or verify): **{_pct(g['phishing_detection_rate'])}**, "
                  f"missed as safe: {g['phishing_missed_as_safe']}",
                  f"- Safe messages flagged (phishing or verify): {_pct(g['safe_false_alarm_rate'])}, "
                  f"flagged as phishing: {g['safe_flagged_as_phishing']}",
                  f"- Coverage (decided without asking to verify): {_pct(g['coverage'])}; "
                  f"accuracy on decided messages: {_pct(g['accuracy_when_decided'])}",
                  f"- Mean decision cost per message: {g['mean_cost']:.3f}", "",
                  "| Truth \\ Action | " + " | ".join(g["decision_matrix"]["columns"]) + " |",
                  "|---" * (len(g["decision_matrix"]["columns"]) + 1) + "|"]
        for row, vals in zip(g["decision_matrix"]["rows"], g["decision_matrix"]["values"]):
            lines.append(f"| {row} | " + " | ".join(str(v) for v in vals) + " |")
    lines += ["", "## 6. Challenge set cases that were not decided exactly", ""]
    for c in a["challenge_cases"]:
        if c["truth"] != c["verdict"]:
            lines.append(f"- *{c['truth']}* -> **{c['verdict']}**: {c['text']}")
    out = settings.ROOT / "docs" / "evaluation_report.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    evaluate()
