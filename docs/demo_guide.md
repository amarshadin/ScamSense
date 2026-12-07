# ScamSense demo guide (about 8 minutes)

1. **Start**: `streamlit run app.py`. Point out the top navigation and that everything runs offline.
2. **Scan > Try an example > "Bank KYC threat (SMS)" > Scan message.**
   Show the red verdict, the risk gauge, and the highlighted phrases ("account will be blocked", the
   `sbi-yono-kyc.top` link). Open *Why this verdict*: model probability vs. fused probability, indicator
   cards (lookalike domain, threat, urgency, personal number) and the word-influence chart.
3. **What to do** tab: general advice plus the specific tip "sbi-yono-kyc.top is not an official address".
4. **Agent trace** tab: walk through the nine steps; point out the expected costs in the *Decide* step.
5. **Genuine OTP (SMS)**: the agent recognises the safety advice ("do not share") and the registered header,
   so it does not confuse a real OTP message with OTP theft.
6. **Promotional offer (SMS)**: classified as Spam, not Phishing (marketing language + opt-out footer).
7. **Uncertainty**: type `ok` and scan. The agent says *Need More Context* instead of guessing.
8. **Learning**: scan any message, choose a different label under *Help ScamSense learn* and save.
   Scan the same message again: the *Recall* step applies the correction.
9. **Watchlist**: click *Block sender* on a result, then open the Watchlist page.
10. **Overview**: click *Scan demo messages* to fill the dashboard.
11. **Model Insights**: model selection (macro-F1 vs log-loss), confusion matrix, ablation showing that
    model + rules beats either alone on the challenge set, and the fusion-strength curve.
12. **Case Log**: search, filter, open a case to see its stored trace, export CSV.
