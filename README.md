# 🛡️ Cyber Threat Analytics System

A production-ready, machine-learning-powered cybersecurity intelligence dashboard designed to ingest multi-source network and system telemetry, classify active cyber attack strings, dynamically compute risk vectors, and auto-generate structured incident response documentation.

---

## 🚀 Live Infrastructure & Access

* **🌐 Interactive Web Application:** [Live Streamlit App](https://cyber-threat-analytics-system-kvj3eubyrnbyzvznbyvq6i.streamlit.app/)
* **📂 Core Source Code:** [GitHub Repository](https://github.com/varunn-tech447/Cyber-Threat-Analytics-System)

---

## 📸 Enterprise Dashboard Overview

### Active Threat Analysis Panel
![Cyber Threat Analytics Dashboard](./screenshots/dashboard.png)

### Model Evaluation & Metrics
![Model Performance Visualizations](./screenshots/model_performance.png)

---

## 🏗️ System Architecture & Data Flow

The system processes raw infrastructure metrics through an asynchronous telemetry pipeline, transforming volatile system events into actionable defensive posture scores.

```text
       [ INFRASTRUCTURE DATA SOURCES ]
  (Network Packet Capture, System Event Logs)
                       │
                       ▼
         [ TELEMETRY INGESTION ENGINE ]
  (Parses Log Aggregations & Session States)
                       │
                       ▼
    [ TWO-STAGE MACHINE LEARNING CORE (Sklearn) ]
  ┌───────────────────────────────────────────────┐
  │                                               │
  │  STAGE 1: Attack Type Classification          │
  │  └── Random Forest Classifier                 │
  │      └── Output: Threat Vector Profile        │
  │                                               │
  │  STAGE 2: Multi-Class Severity Forecasting     │
  │  └── Random Forest Regressor/Classifier       │
  │      └── Output: Criticality Tier             │
  │                                               │
  └───────────────────────────────────────────────┘
                       │
                       ▼
    [ STATEFUL RISK ENGINE & SCORING PROTOCOL ]
  (Calculates 0-100 Compounded Risk Index)
                       │
                       ▼
       [ AUTOMATED MITIGATION PIPELINE ]
  (Fetches CIS-aligned Countermeasure Maps)
                       │
                       ▼
     [ COMPLIANCE-READY INCIDENT GENERATOR ]
  (Streamlit UI / Markdown Security Export)
```

---

## 📋 How It Works: Under the Hood

### 1. Ingestion of Multi-Source Telemetry
The core pipelines accept 9 operational parameters covering network and computing system topologies:
* **Network Traffic:** Traffic volume, average packet size, and real-time response times.
* **System Metrics:** Host CPU core load factor and total volatile memory footprint consumption.
* **Identity & Access Management (IAM):** Continuous failed login attempts, specific destination port arrays, targeted network protocols, and real-time user authentication state records.

### 2. Dual-Stage Machine Learning Pipeline
* **Stage 1 (Threat Classification):** A multi-class Random Forest model analyzes anomalies across features to determine if traffic is benign or profiles specific attack vectors (e.g., DDoS, SQL Injection, Brute Force, Malware).
* **Stage 2 (Severity Forecasting):** The predicted threat profile is fed alongside standard telemetry inputs into a secondary Random Forest model to determine severity categories (Low, Medium, High, Critical).

### 3. Dynamic Risk Scoring Calculation
Risk indexes are determined by a weighted calculation taking both model outputs into consideration:
\[\text{Risk Score} = (\text{Severity Weight} \times 0.6) + (\text{Telemetry Vulnerability Index} \times 0.4)\]

---

## ⚙️ Local Deployment & Environment Setup

Follow these steps to run the pipeline and interactive Streamlit UI in a local isolated workspace.

### Prerequisites
* **Python 3.10+** architecture installed on your local platform.

### Installation Workflow

1. **Clone the Core Repository:**
   ```bash
   git clone https://github.com
   cd Cyber-Threat-Analytics-System
   ```

2. **Initialize Local Virtual Environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell execution policy override:
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS activation:
   source .venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Execute Model Training Pipeline:**
   Generate the localized model serialization pickle files by processing the telemetry dataset:
   ```bash
   python train_model.py
   ```

5. **Launch Local Application Instance:**
   ```bash
   streamlit run app.py
   ```

---

## 🔄 Model Retraining & Update Workflow

To maintain edge accuracy against evolving threat vectors, follow this explicit maintenance lifecycle loop:

```text
 [ Collect New Logs ] ──> [ Append to Dataset CSV ] ──> [ Execute train_model.py ] ──> [ Auto-Sync to Streamlit ]
```

1. **Telemetry Update:** Append newly identified logs and labels directly to `dataset/cyber_threat_dataset_8000.csv`.
2. **Execution Vector:** Run `python train_model.py` locally to automatically recalculate validation splits, update feature encoders, and overwrite existing `.pkl` assets in the `models/` subdirectory.
3. **CD Deployment Layer:** Pushing updated model binaries directly triggers the connected Streamlit deployment node to recycle worker processes and host the latest iteration cleanly.
