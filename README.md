# 🛡️ Cyber Threat Analytics System

A machine-learning-powered cybersecurity dashboard for detecting and analyzing cyber threats using network and system telemetry.

The system classifies suspected cyber attacks, predicts threat severity, calculates a risk score, provides security recommendations, and generates incident reports.

## 🚀 Live Demo

🌐 **Live Application:**  
https://cyber-threat-analytics-system-kvj3eubyrnbyzvznbyvq6i.streamlit.app/

📂 **Source Code:**  
https://github.com/varunn-tech447/Cyber-Threat-Analytics-System

## 📸 Dashboard Preview

![Cyber Threat Analytics Dashboard](./screenshots/dashboard.png)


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
