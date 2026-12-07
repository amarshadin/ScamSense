<p align="center">
  <img src="docs/figures/logo_dark.png" alt="ScamSense" width="360">
</p>

<p align="center"><b>An intelligent agent that detects spam and phishing in emails and SMS, explains its verdict and learns from feedback</b></p>

<p align="center">Python 3.11+ · scikit-learn · Streamlit · Plotly · SQLite</p>

---

## What it does

Paste an email or SMS into ScamSense. The agent decides whether it is **Safe**, **Spam** (unsolicited
promotion) or **Phishing / Scam**, and when the evidence is mixed it says **Suspicious - Verify** instead of
guessing. Every verdict comes with:

- a **risk score** (0-100) and a confidence rating,
- the message with the **suspicious phrases and links highlighted**,
- the list of **warning signs** found (OTP requests, threats, advance fees, lookalike links, sender mismatch …),
- the **words that most influenced** the machine-learning model,
- **practical advice** (what to do, where to report fraud in India),
- the complete **agent trace**, step by step.

The agent remembers every case, reuses your corrections, keeps a per-sender history and lets you maintain a
trusted / blocked watchlist.

## Why an agent and not just a classifier?

Phishing detection is a decision under uncertainty with very unequal costs: letting one phishing message
through can empty a bank account, while a false alarm only costs a moment of the user's time. ScamSense
therefore:

1. **combines two kinds of evidence**: a statistical text classifier and an explicit, editable catalogue of
   warning signs (rules), fused in log-odds space;
2. **decides by minimum expected cost**, with a cautious *verify* action (a reject option) for unclear cases;
3. **reflects** on its own confidence, checks whether the model and rules agree, and asks for feedback;
4. **remembers** corrections, senders and the user's watchlist.

## The agent cycle

```
 OBSERVE → INSPECT → RECALL → PREDICT → FUSE → DECIDE → ADVISE → REFLECT → RECORD
  parse     rules +   memory   calibrated  evidence  expected-  playbooks  confidence  SQLite
  message   links     lookup   linear SVM  fusion    cost rule  + tips     + feedback  case log
```

| Step | Module | Responsibility |
|---|---|---|
| Observe | `core/observe.py` | Split subject / sender / body, classify the sender (email, SMS header, phone), extract links, phone numbers and amounts, normalise text for the model |
| Inspect | `core/inspect.py`, `core/links.py` | Evaluate the indicator catalogue (`knowledge/indicators.toml`) with a negation guard; inspect links for raw IPs, shorteners, risky endings and brand lookalikes; check sender/brand consistency |
| Recall | `core/memory.py` | Earlier corrections for the same message, sender history, trusted / blocked watchlist |
| Predict | `core/detector.py` | Class probabilities from the trained pipeline, plus occlusion-based word influence |
| Fuse | `core/decide.py` | `log P_model(c) + λ · Σ indicator weights` → softmax posterior |
| Decide | `core/decide.py` | Minimum expected cost over {safe, spam, phishing, verify}; critical signs never allow Safe; too little text gives "need more context" |
| Advise | `core/advise.py` | Verdict playbook + evidence-specific tips (`knowledge/playbooks.toml`) |
| Reflect | `core/reflect.py` | Confidence band, model/rule agreement, plain-language reasons, feedback request |
| Record | `storage/repository.py` | Case, indicators and full trace saved to SQLite |

## Project layout

```
scamsense/
├── app.py                   Streamlit entry point (top navigation)
├── settings.py              paths, labels, cost matrix, fusion strength, colours
├── core/                    the agent: observe, links, inspect, detector, decide, advise, reflect, memory, agent
├── knowledge/               indicators.toml · domains.toml · playbooks.toml (editable, no code changes needed)
├── storage/                 schema.sql + Repository (scans, scan_indicators, watchlist)
├── training/                build_corpus.py · challenge_messages.py · train.py · evaluate.py · artifacts/
├── corpus/                  messages.csv (632 messages) · challenge_set.csv (48 hand-written messages)
├── views/                   scan · overview · case_log · insights · watchlist · about
├── interface/               session cache, CSS theme, reusable widgets
├── tests/                   73 pytest tests incl. Streamlit AppTest UI tests
├── docs/                    evaluation_report.md · demo_guide.md · screenshots/ · figures/
└── assets/                  logo, icon, favicon
```

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt  # use requirements.txt if you do not need the tests
streamlit run app.py
```

Open http://localhost:8501. The first launch fits the model from the corpus (a few seconds). On the
**Overview** page, *Scan demo messages* runs the agent on 12 example messages so every chart has data.

Useful commands:

```bash
python -m training.build_corpus        # regenerate corpus/messages.csv (seeded, reproducible)
python -m training.train               # compare 4 classifiers, select one, save the model + metrics
python -m training.evaluate            # ablation, fusion sweep, agent metrics -> docs/evaluation_report.md
python -m training.train --with-feedback   # retrain including corrections saved in the case log
python -m pytest -q                    # run the test-suite
```

## Data

- `corpus/messages.csv`: **632 synthetic messages** (222 safe, 192 spam, 218 phishing; 338 SMS, 294 email)
  in **106 message families**. Each family was written by hand to mirror a real-world pattern (KYC
  suspension scams, delivery-fee scams, OTP harvesting, gift-card fraud, bulk promotions, genuine bank alerts,
  college notices …) and rendered in several phrasings with seeded random brands, amounts and links.
- `corpus/challenge_set.csv`: **48 hand-written messages** in a different style, including deliberately hard
  cases (genuine OTP and delivery-OTP messages, phishing without links, spam that looks like a scam).
- The corpus is synthetic. It contains no real personal data and was not collected from real inboxes.

## Results (from `training/artifacts/metrics.json`)

| | Hold-out (27 unseen families, 162 msgs) | Challenge set (48 msgs) |
|---|---|---|
| Classifier alone, macro-F1 | 0.889 | 0.941 |
| Rules alone, macro-F1 | 0.954 | 0.889 |
| **Model + rules (fusion), macro-F1** | **0.943** | **0.980** |
| Agent: phishing detected (phishing or verify) | 100% | 100% |
| Agent: phishing missed as safe | 0 | 0 |
| Agent: safe messages sent to verify | 21.7% | 5.6% |

The selected classifier is a **calibrated linear SVM** over word (1-2) and character (3-5) n-grams
(14,719 features). It was chosen from four candidates by grouped cross-validation: the lowest log-loss among
models within 0.02 macro-F1 of the best, because cost-based decisions need trustworthy probabilities. Full
details are in [`docs/evaluation_report.md`](docs/evaluation_report.md).

## Customising

- **Add a warning sign**: append an `[[indicator]]` block with regex patterns to `knowledge/indicators.toml`.
- **Add an official domain or SMS header**: edit `knowledge/domains.toml`.
- **Change the advice**: edit `knowledge/playbooks.toml`.
- **Be more or less cautious**: edit `COST_MATRIX` and `FUSION_STRENGTH` in `settings.py`.

## Deploying to Streamlit Community Cloud

Push the repository to GitHub, then at https://share.streamlit.io choose *Create app*, select the repository,
branch `main` and main file `app.py`, and pick Python 3.12 or 3.13. No secrets are needed. Hosted storage is
temporary, so the case log resets when the app restarts.

## Limitations

- Trained on a synthetic corpus, so performance on real inboxes will be lower, especially for new scam styles.
- Reads text only: it does not visit links, verify SPF/DKIM/DMARC headers or scan attachments.
- The domain list and rules focus on Indian banks and services and need regular maintenance.
- The advice is general awareness guidance. Always verify through an official channel.

## Screenshots

| Scan result | Overview |
|---|---|
| ![Scan](docs/screenshots/scan_phishing.png) | ![Overview](docs/screenshots/overview.png) |
| **Model insights** | **Case log** |
| ![Insights](docs/screenshots/insights_agent.png) | ![Case log](docs/screenshots/case_log.png) |
