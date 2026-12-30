# Cognitive Cyber Threat Analytics System

I built this dashboard to understand how a small ML pipeline can help triage security events. You give it nine parameters of an event — traffic volume, failed logins, packet size, response time, CPU/memory usage, port, protocol and login status — and it classifies the attack type, predicts the severity, and combines both into a 0–100 risk score with the first response steps I would take.

**Live demo:** https://cyber-threat-analytics-system-kvj3eubyrnbyzvznbyvq6i.streamlit.app/

![Dashboard](screenshots/dashboard.png)

## What it does

- **Analyse Event** — sliders and dropdowns for the nine inputs, with one-click scenarios (DDoS flood, malware, phishing, SQL injection, typical traffic). Shows the verdict, a risk gauge, probability breakdowns for both models, a response playbook per attack type, and a downloadable incident report. Everything you analyse in a session is kept in a history table you can download as CSV.
- **Batch Scoring** — upload a CSV of events (there is a sample template to download) and get every row scored, with a summary and a results download.
- **Historical Data** — explore the 8,000 labelled events the models were trained on: severity mix per attack type, protocol and port breakdowns, average signals, and correlations, with filters.
- **Model Info** — accuracy, macro F1, per-class precision/recall and feature importances, read from `models/metrics.json` which `train_model.py` generates. Nothing is typed in by hand.

## How it works

1. A Random Forest classifies the attack type: DDoS, Malware, Phishing or SQL Injection.
2. A second Random Forest predicts severity (Low / Medium / High) from the same inputs plus the predicted attack type.
3. The risk score starts from the severity tier and adds points for failed logins, traffic volume, slow responses and CPU load.
4. Each attack type maps to a short mitigation playbook.

The prediction logic is in `core.py`, the Streamlit interface in `app.py`, and training in `train_model.py`, so the same code powers the UI, batch scoring and the tests.

## Model results

Measured on a held-out 20% test split of the dataset:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Attack type | 100.00% | 100.00% |
| Severity | 93.87% | 93.30% |

The attack types separate very cleanly in this dataset, which is why stage 1 scores so high — see the honest scope note below.

## Run it yourself

```bash
git clone https://github.com/varunn-tech447/Cyber-Threat-Analytics-System.git
cd Cyber-Threat-Analytics-System
pip install -r requirements.txt
streamlit run app.py
```

To retrain the models and regenerate `models/metrics.json`:

```bash
python train_model.py
```

To run the tests:

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Deploy your own copy (Streamlit Community Cloud)

1. Fork this repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, pick your fork, branch `main`, main file path `app.py`.
4. Deploy, then in the app's **Settings → Sharing** make sure it is set to public so anyone with the link can open it.

No secrets or API keys are needed — the models and dataset are in the repo.

## Honest scope

This is a portfolio and learning project. The models are trained on a prepared (synthetic) dataset of 8,000 events, not live production telemetry, so the accuracy numbers describe how well the models fit that data — a real SOC feed would be messier and the scores lower. It is a demonstration of end-to-end ML engineering in a security context: feature handling, two-stage modelling, risk scoring, batch scoring and reporting.

## Tech stack

Python · Scikit-learn (Random Forest) · Pandas · Plotly · Streamlit

## Related work

- [ThreatLens](https://github.com/varunn-tech447/Threat-Lens-LLM-API) — my AI-powered email threat analysis API (FastAPI + LLM explanations)

## Author

Varun Tej Kallaganti — final-year B.Tech CSE, ICFAI Tech Hyderabad.
[GitHub](https://github.com/varunn-tech447) · [LinkedIn](https://www.linkedin.com/in/varun-tej-kallaganti-b93558262)
