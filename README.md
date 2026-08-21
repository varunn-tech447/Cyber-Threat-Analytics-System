# 🛡️ Cyber Threat Analytics System

A machine-learning-powered cybersecurity dashboard for detecting and analyzing cyber threats using network and system telemetry.

The system classifies suspected cyber attacks, predicts threat severity, calculates a risk score, provides security recommendations, and generates incident reports.

## 🚀 Live Demo

[Open the Cyber Threat Analytics Dashboard](https://cyber-threat-analytics-system-kvj3eubyrnbyzvznbyvq6i.streamlit.app/)

> Replace `YOUR_STREAMLIT_APP_URL` with your Streamlit deployment URL after deployment.

## 📌 Project Overview

Cybersecurity teams need to quickly identify suspicious activity and determine the potential severity of an incident.

This project provides an interactive Streamlit dashboard that uses machine learning to analyze telemetry such as:

- Traffic volume
- Failed login attempts
- Packet size
- Response time
- CPU usage
- Memory usage
- Destination port
- Network protocol
- Login status

The system uses a two-stage machine-learning pipeline.

## 🧠 Machine Learning Pipeline

```text
Network & System Telemetry
            │
            ▼
   ┌──────────────────┐
   │  Attack Model    │
   │  Random Forest   │
   └──────────────────┘
            │
            ▼
      Attack Type
            │
            ▼
   ┌──────────────────┐
   │ Severity Model   │
   │  Random Forest   │
   └──────────────────┘
            │
            ▼
       Severity
            │
            ▼
       Risk Score
            │
            ▼
 Security Recommendations
            │
            ▼
     Incident Report
