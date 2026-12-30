"""Tests for the prediction pipeline in core.py.

Run from the project root:  pytest -q
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core import (
    SCENARIOS,
    incident_report,
    load_models,
    predict_event,
    risk_band,
    risk_score,
    sample_template,
    score_batch,
)

MODELS = load_models()


def test_ddos_scenario_is_classified_as_ddos():
    result = predict_event(SCENARIOS["DDoS flood"], MODELS)
    assert result["attack_type"] == "DDoS"
    assert result["severity"] == "High"
    assert result["risk_score"] >= 75


def test_phishing_scenario_is_low_risk():
    result = predict_event(SCENARIOS["Phishing attempt"], MODELS)
    assert result["attack_type"] == "Phishing"
    assert result["risk_score"] < 55


def test_probabilities_add_up_to_one():
    result = predict_event(SCENARIOS["SQL injection"], MODELS)
    assert abs(sum(result["attack_probabilities"].values()) - 1) < 1e-6
    assert abs(sum(result["severity_probabilities"].values()) - 1) < 1e-6
    assert result["playbook"]


def test_risk_score_stays_in_range():
    extreme = dict(SCENARIOS["DDoS flood"], Traffic_Volume=5000,
                   Failed_Login_Attempts=30, CPU_Usage=99, Response_Time=6.0)
    assert 0 <= risk_score("High", extreme) <= 100
    quiet = dict(SCENARIOS["Typical traffic"], Failed_Login_Attempts=0)
    assert risk_score("Low", quiet) < risk_score("High", extreme)
    assert risk_band(90) == "Critical"
    assert risk_band(10) == "Low"


def test_batch_scoring_round_trip():
    results, error = score_batch(sample_template(), MODELS)
    assert error is None
    assert len(results) == len(SCENARIOS)
    assert results["Risk_Score"].between(0, 100).all()


def test_batch_scoring_reports_missing_columns():
    results, error = score_batch(sample_template().drop(columns=["Protocol"]), MODELS)
    assert results is None
    assert "Protocol" in error


def test_incident_report_mentions_verdict():
    event = SCENARIOS["Malware activity"]
    report = incident_report(event, predict_event(event, MODELS))
    assert "Malware" in report
    assert "Risk score" in report
