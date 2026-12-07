# ScamSense evaluation report

Generated 2026-12-06 22:08 UTC. Corpus: 632 messages in 106 families. Hold-out: 162 messages from 27 families never seen in training. Challenge set: 48 hand-written messages in a different style.

## 1. Classifier selection (grouped 5-fold CV on training families)

| Model | Macro-F1 | Accuracy | Log-loss | Phishing recall |
|---|---|---|---|---|
| Complement Naive Bayes | 0.861 ± 0.045 | 0.864 | 0.313 | 0.863 |
| Logistic Regression | 0.904 ± 0.027 | 0.906 | 0.298 | 0.857 |
| Linear SVM (calibrated) **(selected)** | 0.901 ± 0.024 | 0.902 | 0.239 | 0.883 |
| Random Forest | 0.909 ± 0.042 | 0.912 | 0.472 | 0.861 |

Selection rule: lowest log-loss among models within 0.02 macro-F1 of the best, because the agent's cost-based decisions need well-calibrated probabilities.

## 2. Selected classifier on the hold-out families

Accuracy 88.9%, macro-F1 0.889.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| safe | 0.960 | 0.800 | 0.873 | 60 |
| spam | 0.880 | 0.917 | 0.898 | 48 |
| phishing | 0.839 | 0.963 | 0.897 | 54 |

## 3. Ablation on the hold-out families

| Variant | Accuracy | Macro-F1 | Phishing recall |
|---|---|---|---|
| Model only | 88.9% | 0.889 | 96.3% |
| Rules only | 95.7% | 0.954 | 100.0% |
| Model + rules (fusion) | 94.4% | 0.943 | 100.0% |

## 3. Ablation on the challenge set

| Variant | Accuracy | Macro-F1 | Phishing recall |
|---|---|---|---|
| Model only | 93.8% | 0.941 | 93.8% |
| Rules only | 89.6% | 0.889 | 100.0% |
| Model + rules (fusion) | 97.9% | 0.980 | 93.8% |

## 4. Fusion strength sweep (hold-out)

| lambda | Macro-F1 | Mean cost | Phishing detected | Safe false alarms |
|---|---|---|---|---|
| 0.0 | 0.889 | 0.485 | 100.0% | 38.3% |
| 0.25 | 0.901 | 0.404 | 100.0% | 33.3% |
| 0.5 | 0.913 | 0.272 | 100.0% | 23.3% |
| 0.75 | 0.937 | 0.250 | 100.0% | 21.7% |
| 1.0 | 0.943 | 0.207 | 100.0% | 21.7% |
| 1.5 | 0.943 | 0.151 | 100.0% | 11.7% |
| 2.0 | 0.943 | 0.151 | 100.0% | 11.7% |
| 3.0 | 0.937 | 0.157 | 100.0% | 11.7% |

## 5. Complete agent decisions on the hold-out families

- Phishing detected (phishing or verify): **100.0%**, missed as safe: 0
- Safe messages flagged (phishing or verify): 21.7%, flagged as phishing: 0
- Coverage (decided without asking to verify): 90.7%; accuracy on decided messages: 95.9%
- Mean decision cost per message: 0.207

| Truth \ Action | safe | spam | phishing | review |
|---|---|---|---|---|
| safe | 44 | 3 | 0 | 13 |
| spam | 0 | 43 | 3 | 2 |
| phishing | 0 | 0 | 54 | 0 |

## 5. Complete agent decisions on the challenge set

- Phishing detected (phishing or verify): **100.0%**, missed as safe: 0
- Safe messages flagged (phishing or verify): 5.6%, flagged as phishing: 0
- Coverage (decided without asking to verify): 95.8%; accuracy on decided messages: 100.0%
- Mean decision cost per message: 0.062

| Truth \ Action | safe | spam | phishing | review |
|---|---|---|---|---|
| safe | 17 | 0 | 0 | 1 |
| spam | 0 | 14 | 0 | 0 |
| phishing | 0 | 0 | 15 | 1 |

## 6. Challenge set cases that were not decided exactly

- *phishing* -> **review**: Telegram task job: rate hotels on Google, earn 200 per review, 3000 daily guaranteed. Message our HR on telegram
- *safe* -> **review**: Subject: Refund processed for PNR 4521367890
Your refund of Rs 1,240 for the cancelled ticket has been processed and will reach your original payment method in 
