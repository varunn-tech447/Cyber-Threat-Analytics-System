# Cognitive Cyber Threat Analytics System

A machine-learning dashboard that analyses cyber-threat events: it classifies the attack type, predicts severity, computes a 0–100 risk score, and generates a readable incident report — built with Python, Scikit-learn, and Streamlit.

![Cyber Threat Analytics Dashboard](./screenshots/dashboard.png)

## How it works

1. **Ingestion** — the pipeline takes nine operational parameters covering network traffic (volume, average packet size, response time) and system metrics (CPU load, memory footprint, session behaviour).
2. **Stage 1 — attack classification** — a Random Forest classifier identifies the threat vector profile.
3. **Stage 2 — severity forecasting** — a second Random Forest model predicts the criticality tier.
4. **Risk engine** — combines both outputs into a compounded 0–100 risk index.
5. **Mitigation mapping** — fetches CIS-aligned countermeasures for the detected threat.
6. **Incident report** — the Streamlit UI presents the analysis and exports a Markdown security report.

![Model Performance Visualizations](./screenshots/model_performance.png)

## Tech stack

- Python · Scikit-learn (Random Forest) · Pandas
- Streamlit dashboard
- Markdown incident-report export

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

(Adjust the entry point if your checkout names it differently — see the repository files.)

## Honest scope

This is a portfolio/learning project: the models are trained on prepared datasets, not live production telemetry, and the dashboard is a demonstration of the analysis pipeline rather than a deployed SOC tool. It shows end-to-end ML engineering — feature handling, two-stage modelling, risk scoring, and reporting — in a security context.

## Related work

- [ThreatLens](https://github.com/varunn-tech447/Threat-Lens-LLM-API) — AI-powered email threat analysis API (FastAPI + LLM explanations)

## Author

Varun Tej Kallaganti — final-year B.Tech CSE, ICFAI Tech Hyderabad. [GitHub](https://github.com/varunn-tech447) · [LinkedIn](https://www.linkedin.com/in/varun-tej-kallaganti-b93558262)
