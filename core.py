"""Core logic for the Cyber Threat Analytics dashboard.

I kept the prediction and scoring code separate from the Streamlit UI so
the same functions can be reused for single events, batch CSV scoring
and the tests in tests/test_core.py.
"""

from __future__ import annotations

import os
from datetime import datetime

import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "cyber_threat_dataset_8000.csv")

# The nine inputs the models were trained on, in training order.
FEATURES_ATTACK = [
    "Traffic_Volume",
    "Failed_Login_Attempts",
    "Packet_Size",
    "Response_Time",
    "CPU_Usage",
    "Memory_Usage",
    "Destination_Port",
    "Protocol",
    "Login_Status",
]
FEATURES_SEVERITY = FEATURES_ATTACK + ["Attack_Type"]

PROTOCOLS = ["HTTP", "HTTPS", "TCP", "UDP"]
LOGIN_STATUSES = ["Failed", "Success"]
PORTS = [25, 80, 110, 135, 143, 443, 445]

# Slider ranges taken from the min/max of the training dataset.
INPUT_RANGES = {
    "Traffic_Volume": (150, 5000, 50),
    "Failed_Login_Attempts": (0, 30, 1),
    "Packet_Size": (150, 1800, 10),
    "Response_Time": (0.2, 6.0, 0.1),
    "CPU_Usage": (10, 99, 1),
    "Memory_Usage": (20, 95, 1),
}

# One-click examples. Each one is close to the average row of that
# attack type in the dataset, so the model reacts the way it should.
SCENARIOS = {
    "Typical traffic": {
        "Traffic_Volume": 900, "Failed_Login_Attempts": 3,
        "Packet_Size": 650, "Response_Time": 1.4, "CPU_Usage": 45,
        "Memory_Usage": 52, "Destination_Port": 443,
        "Protocol": "HTTPS", "Login_Status": "Success",
    },
    "DDoS flood": {
        "Traffic_Volume": 4200, "Failed_Login_Attempts": 2,
        "Packet_Size": 1550, "Response_Time": 5.2, "CPU_Usage": 96,
        "Memory_Usage": 90, "Destination_Port": 80,
        "Protocol": "UDP", "Login_Status": "Failed",
    },
    "Malware activity": {
        "Traffic_Volume": 1350, "Failed_Login_Attempts": 10,
        "Packet_Size": 820, "Response_Time": 2.1, "CPU_Usage": 62,
        "Memory_Usage": 70, "Destination_Port": 445,
        "Protocol": "TCP", "Login_Status": "Failed",
    },
    "Phishing attempt": {
        "Traffic_Volume": 420, "Failed_Login_Attempts": 1,
        "Packet_Size": 300, "Response_Time": 0.7, "CPU_Usage": 26,
        "Memory_Usage": 36, "Destination_Port": 25,
        "Protocol": "TCP", "Login_Status": "Success",
    },
    "SQL injection": {
        "Traffic_Volume": 1300, "Failed_Login_Attempts": 22,
        "Packet_Size": 700, "Response_Time": 2.6, "CPU_Usage": 72,
        "Memory_Usage": 66, "Destination_Port": 443,
        "Protocol": "HTTPS", "Login_Status": "Failed",
    },
}

# Short playbook per attack type - what I would check first in a SOC.
PLAYBOOKS = {
    "DDoS": [
        "Confirm the traffic spike is inbound and identify the top source IPs / ASNs.",
        "Enable rate limiting or upstream scrubbing for the targeted service.",
        "Scale or fail over the service and watch CPU, memory and response time recover.",
        "Keep packet captures and traffic graphs for the post-incident review.",
    ],
    "Malware": [
        "Isolate the affected host from the network, do not wipe it yet.",
        "Collect the suspicious process, file hash and persistence mechanism.",
        "Scan neighbouring hosts for the same hash or behaviour.",
        "Reimage from a clean snapshot and rotate credentials used on the host.",
    ],
    "Phishing": [
        "Identify everyone who received the message and who clicked or replied.",
        "Block the sender domain and the landing URL at the mail gateway and proxy.",
        "Force a password reset and revoke sessions for anyone who entered credentials.",
        "Send a short awareness note with the indicators to look for.",
    ],
    "SQL Injection": [
        "Check application and database logs for successful queries, not just attempts.",
        "Block the source IP at the WAF and add a rule for the payload pattern.",
        "Review the affected endpoint for parameterised queries and input validation.",
        "Audit database accounts and rotate any credentials the app exposes.",
    ],
}


def load_models(model_dir=MODEL_DIR):
    """Load both models plus the label encoders saved by train_model.py."""
    return {
        "attack_model": joblib.load(os.path.join(model_dir, "attack_model.pkl")),
        "severity_model": joblib.load(os.path.join(model_dir, "severity_model.pkl")),
        "encoders": joblib.load(os.path.join(model_dir, "encoders.pkl")),
    }


def load_dataset(path=DATASET_PATH):
    return pd.read_csv(path)


def encode_event(event, encoders, attack_type=None):
    """Turn one event dict into the numeric rows both models expect."""
    row = {}
    for feature in FEATURES_ATTACK:
        value = event[feature]
        if feature in encoders:
            value = int(encoders[feature].transform([str(value)])[0])
        row[feature] = value
    attack_row = pd.DataFrame([row], columns=FEATURES_ATTACK)
    severity_row = None
    if attack_type is not None:
        row["Attack_Type"] = int(
            encoders["Attack_Type"].transform([str(attack_type)])[0]
        )
        severity_row = pd.DataFrame([row], columns=FEATURES_SEVERITY)
    return attack_row, severity_row


def risk_score(severity, event, severity_confidence=1.0):
    """0-100 risk index.

    Starts from the severity tier, then adds small points for the
    signals that usually make an incident worse: failed logins,
    traffic volume, slow responses and a loaded CPU.
    """
    base = {"Low": 18, "Medium": 48, "High": 78}.get(severity, 40)
    score = base
    if event["Failed_Login_Attempts"] >= 15:
        score += 6
    elif event["Failed_Login_Attempts"] >= 8:
        score += 3
    if event["Traffic_Volume"] >= 3000:
        score += 6
    elif event["Traffic_Volume"] >= 1500:
        score += 3
    if event["Response_Time"] >= 4:
        score += 4
    elif event["Response_Time"] >= 2.5:
        score += 2
    if event["CPU_Usage"] >= 85:
        score += 4
    elif event["CPU_Usage"] >= 70:
        score += 2
    if str(event["Login_Status"]) == "Failed":
        score += 2
    # A model that is unsure should not produce an extreme score.
    score = round(score * (0.85 + 0.15 * severity_confidence))
    return max(0, min(100, int(score)))


def risk_band(score):
    if score >= 75:
        return "Critical"
    if score >= 55:
        return "High"
    if score >= 35:
        return "Medium"
    return "Low"


def predict_event(event, models):
    """Run both stages for one event and return a plain dict."""
    encoders = models["encoders"]
    attack_row, _ = encode_event(event, encoders)

    attack_model = models["attack_model"]
    attack_probs = attack_model.predict_proba(attack_row)[0]
    attack_labels = list(encoders["Attack_Type"].classes_)
    attack_type = attack_labels[int(attack_probs.argmax())]

    _, severity_row = encode_event(event, encoders, attack_type=attack_type)
    severity_model = models["severity_model"]
    severity_probs = severity_model.predict_proba(severity_row)[0]
    severity_labels = list(encoders["Severity"].classes_)
    severity = severity_labels[int(severity_probs.argmax())]
    severity_confidence = float(severity_probs.max())

    score = risk_score(severity, event, severity_confidence)
    return {
        "attack_type": attack_type,
        "attack_probabilities": {
            label: float(p) for label, p in zip(attack_labels, attack_probs)
        },
        "severity": severity,
        "severity_probabilities": {
            label: float(p) for label, p in zip(severity_labels, severity_probs)
        },
        "risk_score": score,
        "risk_band": risk_band(score),
        "playbook": PLAYBOOKS.get(attack_type, []),
    }


def score_batch(frame, models):
    """Score an uploaded CSV. Returns (results_df, error_message)."""
    missing = [c for c in FEATURES_ATTACK if c not in frame.columns]
    if missing:
        return None, "Missing columns: " + ", ".join(missing)
    if frame.empty:
        return None, "The uploaded file has no rows."

    results = []
    for _, row in frame.iterrows():
        event = {feature: row[feature] for feature in FEATURES_ATTACK}
        # Keep numbers numeric even if the CSV stored them as text.
        for feature in INPUT_RANGES:
            event[feature] = float(event[feature])
        event["Destination_Port"] = int(float(event["Destination_Port"]))
        try:
            prediction = predict_event(event, models)
        except ValueError as exc:
            return None, f"Could not score a row ({exc}). Check Protocol/Login_Status values."
        results.append({
            **event,
            "Predicted_Attack_Type": prediction["attack_type"],
            "Attack_Confidence_%": round(
                max(prediction["attack_probabilities"].values()) * 100, 1
            ),
            "Predicted_Severity": prediction["severity"],
            "Severity_Confidence_%": round(
                max(prediction["severity_probabilities"].values()) * 100, 1
            ),
            "Risk_Score": prediction["risk_score"],
            "Risk_Band": prediction["risk_band"],
        })
    return pd.DataFrame(results), None


def sample_template():
    """Small CSV people can download, edit and upload back."""
    rows = [SCENARIOS[name] for name in SCENARIOS]
    return pd.DataFrame(rows, columns=FEATURES_ATTACK)


def incident_report(event, prediction):
    """Markdown incident report for one analysis."""
    lines = [
        "# Cyber Threat Incident Report",
        "",
        f"Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}",
        "",
        "## Verdict",
        f"- Attack type: **{prediction['attack_type']}** "
        f"({max(prediction['attack_probabilities'].values()) * 100:.1f}% confidence)",
        f"- Severity: **{prediction['severity']}** "
        f"({max(prediction['severity_probabilities'].values()) * 100:.1f}% confidence)",
        f"- Risk score: **{prediction['risk_score']}/100 ({prediction['risk_band']})**",
        "",
        "## Event parameters",
    ]
    for feature in FEATURES_ATTACK:
        lines.append(f"- {feature}: {event[feature]}")
    lines += ["", "## Attack-type probabilities"]
    for label, prob in sorted(
        prediction["attack_probabilities"].items(), key=lambda item: -item[1]
    ):
        lines.append(f"- {label}: {prob * 100:.1f}%")
    lines += ["", "## Severity probabilities"]
    for label, prob in sorted(
        prediction["severity_probabilities"].items(), key=lambda item: -item[1]
    ):
        lines.append(f"- {label}: {prob * 100:.1f}%")
    lines += ["", "## Recommended response"]
    for step in prediction["playbook"]:
        lines.append(f"- {step}")
    lines += [
        "",
        "---",
        "Generated by the Cognitive Cyber Threat Analytics dashboard. "
        "Models are trained on a prepared dataset, so treat this as an "
        "analysis aid, not a production SOC verdict.",
    ]
    return "\n".join(lines)
