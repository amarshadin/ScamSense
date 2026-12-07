"""ScamSenseAgent: orchestrates the agent cycle and records a reasoning trace.

    OBSERVE -> INSPECT -> RECALL -> PREDICT -> FUSE -> DECIDE -> ADVISE -> REFLECT -> RECORD

Each step appends a TraceStep so the user can see exactly how the verdict was
reached (shown as the "Agent trace" in the app).
"""
from __future__ import annotations

from pathlib import Path

import settings
from core import advise as advise_mod
from core import decide as decide_mod
from core import inspect as inspect_mod
from core import reflect as reflect_mod
from core.detector import Detector
from core.memory import AgentMemory
from core.models import ScanReport, TraceStep
from core.observe import observe
from storage.repository import Repository


class ScamSenseAgent:
    def __init__(self, db_path: Path | str | None = None, detector: Detector | None = None) -> None:
        self.detector = detector or Detector()
        self.repo = Repository(db_path)
        self.memory = AgentMemory(self.repo)

    def scan(self, message: str, sender: str = "", channel: str = "auto", save: bool = True,
             use_memory: bool = True) -> ScanReport:
        trace: list[TraceStep] = []

        # 1. OBSERVE --------------------------------------------------------
        obs = observe(message, sender, channel)
        trace.append(TraceStep("Observe", (
            f"Read a {len(obs.body.split())}-word {obs.channel.upper()} message"
            f"{' from ' + obs.sender if obs.sender else ''}; found {len(obs.links)} link(s), "
            f"{len(obs.phones)} phone number(s), {len(obs.amounts)} money amount(s)."),
            {"channel": obs.channel, "sender_kind": obs.sender_kind, "subject": obs.subject,
             "links": [l.host for l in obs.links], "model_text": obs.model_text[:300]}))

        # 2. INSPECT --------------------------------------------------------
        hits = inspect_mod.inspect(obs)
        trace.append(TraceStep("Inspect", (
            f"{len(hits)} indicator(s) fired: " + ", ".join(h.id for h in hits) if hits
            else "No rule-based indicators fired."),
            {"indicators": [{"id": h.id, "supports": h.supports, "weight": h.weight,
                             "severity": h.severity, "evidence": h.evidence} for h in hits]}))

        # 3. RECALL ---------------------------------------------------------
        mem_hits, mem_notes, forced = ([], [], None)
        if use_memory:
            mem_hits, mem_notes, forced = self.memory.recall(obs)
        hits = hits + mem_hits
        trace.append(TraceStep("Recall", "; ".join(mem_notes) if mem_notes else
                               "Nothing relevant in memory for this message or sender.",
                               {"memory_hits": [h.id for h in mem_hits], "correction": forced}))

        # 4. PREDICT --------------------------------------------------------
        probs = self.detector.probabilities(obs.model_text)
        known = self.detector.known_tokens(obs.content_tokens)
        model_top = max(probs, key=probs.get)
        influential = self.detector.explain(obs.model_text, model_top)
        trace.append(TraceStep("Predict", (
            f"{self.detector.model_name}: " + ", ".join(f"{k} {v:.0%}" for k, v in probs.items())
            + f". {len(known)} of {len(obs.content_tokens)} content words are known to the model."),
            {"model": self.detector.model_name, "probabilities": probs,
             "known_words": len(known), "content_words": len(obs.content_tokens),
             "influential_words": influential}))

        # 5. FUSE -----------------------------------------------------------
        posterior = decide_mod.fuse(probs, hits)
        trace.append(TraceStep("Fuse", (
            "Combined model and indicator evidence: "
            + ", ".join(f"{k} {v:.0%}" for k, v in posterior.items()) + "."),
            {"posterior": posterior, "fusion_strength": settings.FUSION_STRENGTH,
             "evidence_by_class": {c: round(sum(h.weight for h in hits if h.supports == c), 2)
                                   for c in settings.LABELS}}))

        # 6. DECIDE ---------------------------------------------------------
        verdict, costs, guard_notes = decide_mod.decide(posterior, hits, len(obs.content_tokens), len(known))
        if forced:
            verdict = forced
            guard_notes.append("Verdict taken from your earlier correction.")
        leaning = forced or max(posterior, key=posterior.get)
        risk = decide_mod.risk_score(posterior)
        if forced == "phishing":
            risk = max(risk, 90)
        elif forced == "safe":
            risk = min(risk, 10)
        trace.append(TraceStep("Decide", (
            f"Verdict: {settings.VERDICTS[verdict]['title']} (risk {risk}/100). Lowest expected cost: "
            + ", ".join(f"{a} {c:.2f}" for a, c in sorted(costs.items(), key=lambda x: x[1]))
            + ("" if not guard_notes else ". " + " ".join(guard_notes))),
            {"verdict": verdict, "expected_costs": costs, "risk_score": risk, "guard_notes": guard_notes}))

        # 7. ADVISE ---------------------------------------------------------
        headline, actions, tips = advise_mod.advise(verdict, hits, obs)
        trace.append(TraceStep("Advise", f"{len(actions)} recommended action(s), {len(tips)} specific tip(s).",
                               {"headline": headline}))

        # 8. REFLECT --------------------------------------------------------
        confidence, band, reasons, ask, prompt = reflect_mod.reflect(
            verdict, probs, posterior, hits, influential, guard_notes, mem_notes)
        trace.append(TraceStep("Reflect", (
            f"Confidence {confidence:.0%} ({band}). "
            + ("Model and rules agree." if model_top == max(posterior, key=posterior.get)
               else "Rules overrode the model.")
            + (" Asking the user for feedback." if ask else "")),
            {"confidence": confidence, "band": band, "ask_feedback": ask}))

        report = ScanReport(
            observation=obs, hits=hits, model_probs=probs, posterior=posterior, verdict=verdict,
            leaning=leaning, risk_score=risk, confidence=round(confidence, 4), confidence_band=band,
            expected_costs=costs, headline=headline, actions=actions, tips=tips, reasons=reasons,
            influential_words=influential, ask_feedback=ask, feedback_prompt=prompt,
            memory_notes=mem_notes, trace=trace)

        # 9. RECORD ---------------------------------------------------------
        if save:
            trace.append(TraceStep("Record", "Saved to the case log."))
            report.scan_id = self.memory.record(report)
            trace[-1].summary = f"Saved to the case log as case #{report.scan_id}."
        else:
            trace.append(TraceStep("Record", "Not saved (preview mode)."))
        return report

    # Convenience wrappers used by the UI ---------------------------------
    def feedback(self, scan_id: int, label: str, note: str = "") -> None:
        self.repo.record_feedback(scan_id, label, note)
