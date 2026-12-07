"""Model Insights: how the classifier and the complete agent were evaluated."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import settings
from interface import session, widgets
from interface.style import chart_layout

agent = session.agent()
widgets.page_header("Model Insights",
                    "Evaluation of the classifier and the complete agent on message families it never saw "
                    "during training, plus agreement with your own feedback.")
m = session.metrics()
if not m:
    st.warning("No evaluation results found. Run `python -m training.train` and `python -m training.evaluate`.")
    st.stop()

h = m["holdout"]
agent_res = m.get("agent", {})
k = st.columns(4)
k[0].metric("Selected model", m["selected_model"].replace(" (calibrated)", ""))
k[1].metric("Hold-out accuracy (model)", f"{h['accuracy']:.1%}")
if agent_res:
    k[2].metric("Phishing detected (agent)", f"{agent_res['agent_holdout']['phishing_detection_rate']:.0%}")
    k[3].metric("Challenge set accuracy", f"{agent_res['agent_challenge']['exact_accuracy']:.0%}")
st.caption(f"Corpus: {m['corpus']['messages']} messages in {m['corpus']['families']} families. "
           f"Hold-out: {m['split']['test_messages']} messages from {m['split']['test_families']} unseen families. "
           f"Trained {m['trained_at']}.")

t1, t2, t3, t4 = st.tabs(["Model selection", "Hold-out results", "Agent vs model", "Your feedback"])
with t1:
    comp = pd.DataFrame(m["model_comparison_cv"]).T.reset_index(names="model")
    c1, c2 = st.columns(2, gap="large")
    fig = go.Figure(go.Bar(x=comp.model, y=comp.macro_f1_mean, error_y=dict(type="data", array=comp.macro_f1_std),
                           marker_color=["#22C7D6" if n == m["selected_model"] else "#5B6B88" for n in comp.model],
                           text=[f"{v:.3f}" for v in comp.macro_f1_mean], textposition="outside"))
    fig.update_layout(title="Grouped 5-fold CV macro-F1 (higher is better)", yaxis=dict(range=[0.7, 1.0]))
    c1.plotly_chart(chart_layout(fig, 340, legend=False), width="stretch", config={"displayModeBar": False})
    fig = go.Figure(go.Bar(x=comp.model, y=comp.log_loss_mean,
                           marker_color=["#22C7D6" if n == m["selected_model"] else "#5B6B88" for n in comp.model],
                           text=[f"{v:.3f}" for v in comp.log_loss_mean], textposition="outside"))
    fig.update_layout(title="Grouped 5-fold CV log-loss (lower is better)")
    c2.plotly_chart(chart_layout(fig, 340, legend=False), width="stretch", config={"displayModeBar": False})
    st.caption("Selection rule: lowest log-loss among models within 0.02 macro-F1 of the best. The agent decides by "
               "expected cost, so well-calibrated probabilities matter as much as raw accuracy.")
with t2:
    c1, c2 = st.columns([3, 2], gap="large")
    labels = list(settings.LABELS)
    cm = h["confusion_matrix"]
    fig = px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale=["#121B2E", "#4C8DFF"],
                    labels=dict(x="Predicted", y="True", color="messages"), title="Confusion matrix (model)")
    c1.plotly_chart(chart_layout(fig, 360, legend=False), width="stretch", config={"displayModeBar": False})
    pc = pd.DataFrame(h["per_class"]).T.reset_index(names="class")
    c2.dataframe(pc, hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("precision", "recall", "f1-score")})
    if h["misclassified"]:
        st.markdown("##### Examples the model got wrong")
        st.dataframe(pd.DataFrame(h["misclassified"]), hide_index=True, width="stretch")
with t3:
    if not agent_res:
        st.info("Run `python -m training.evaluate` to see agent-level results.")
    else:
        rows = []
        for split, name in (("ablation_holdout", "Hold-out families"), ("ablation_challenge", "Challenge set")):
            for variant, v in agent_res[split].items():
                rows.append({"set": name, "variant": variant, "macro_f1": v["macro_f1"]})
        fig = px.bar(pd.DataFrame(rows), x="set", y="macro_f1", color="variant", barmode="group", text_auto=".3f",
                     color_discrete_sequence=["#5B6B88", "#E9A23B", "#22C7D6"],
                     labels={"macro_f1": "macro-F1", "set": ""}, title="Ablation: model only vs rules only vs fusion")
        fig.update_yaxes(range=[0.6, 1.02])
        st.plotly_chart(chart_layout(fig, 360), width="stretch", config={"displayModeBar": False})
        sw = pd.DataFrame(agent_res["fusion_sweep_holdout"])
        fig = go.Figure()
        fig.add_scatter(x=sw["lambda"], y=sw.mean_cost, mode="lines+markers", name="mean decision cost",
                        line=dict(color="#EF5350"))
        fig.add_scatter(x=sw["lambda"], y=sw.macro_f1, mode="lines+markers", name="macro-F1", yaxis="y2",
                        line=dict(color="#22C7D6"))
        fig.update_layout(title="Effect of the fusion strength λ (hold-out)", xaxis_title="λ",
                          yaxis=dict(title="mean cost"), yaxis2=dict(title="macro-F1", overlaying="y", side="right"))
        st.plotly_chart(chart_layout(fig, 340), width="stretch", config={"displayModeBar": False})
        a, b = agent_res["agent_holdout"], agent_res["agent_challenge"]
        st.dataframe(pd.DataFrame({
            "Measure": ["Phishing detected (phishing or verify)", "Phishing missed as safe",
                        "Safe messages flagged", "Coverage (decided without 'verify')",
                        "Accuracy on decided messages", "Mean decision cost"],
            "Hold-out families": [f"{a['phishing_detection_rate']:.1%}", a["phishing_missed_as_safe"],
                                  f"{a['safe_false_alarm_rate']:.1%}", f"{a['coverage']:.1%}",
                                  f"{a['accuracy_when_decided']:.1%}", f"{a['mean_cost']:.3f}"],
            "Challenge set": [f"{b['phishing_detection_rate']:.1%}", b["phishing_missed_as_safe"],
                              f"{b['safe_false_alarm_rate']:.1%}", f"{b['coverage']:.1%}",
                              f"{b['accuracy_when_decided']:.1%}", f"{b['mean_cost']:.3f}"]}),
            hide_index=True, width="stretch")
with t4:
    df = agent.repo.scans(reviewed="yes")
    if df.empty:
        st.info("No feedback yet. Confirm or correct verdicts on the Scan page and they will be compared here.")
    else:
        decided = df[df.verdict.isin(settings.LABELS)]
        agree = (decided.verdict == decided.user_label).mean() if len(decided) else 0
        c = st.columns(3)
        c[0].metric("Cases with feedback", len(df))
        c[1].metric("Agent agreed with you", f"{agree:.0%}" if len(decided) else "n/a")
        c[2].metric("'Verify' cases you resolved", int((df.verdict == "review").sum()))
        tab = pd.crosstab(df.verdict.map(widgets.verdict_label), df.user_label)
        st.dataframe(tab, width="stretch")
        st.caption("Retrain with your corrections: `python -m training.train --with-feedback`")
