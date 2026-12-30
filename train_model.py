"""Train the two Random Forest models and save them under models/.

Stage 1 predicts the attack type from the nine event parameters.
Stage 2 predicts severity from the same parameters plus the attack
type. I also write models/metrics.json here so the dashboard shows
real measured numbers instead of anything typed by hand.

Run:  python train_model.py
"""

import json
import os
from datetime import date

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from core import FEATURES_ATTACK, FEATURES_SEVERITY

DATASET_PATH = os.path.join("dataset", "cyber_threat_dataset_8000.csv")
MODEL_DIR = "models"


def evaluate(model, x_test, y_test, labels):
    """Accuracy, macro F1 and a per-class report for one model."""
    predictions = model.predict(x_test)
    report = classification_report(
        y_test, predictions, target_names=labels, output_dict=True,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": round(report[label]["precision"], 4),
            "recall": round(report[label]["recall"], 4),
            "f1": round(report[label]["f1-score"], 4),
            "support": int(report[label]["support"]),
        }
        for label in labels
    }
    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "macro_f1": round(
            float(f1_score(y_test, predictions, average="macro")), 4
        ),
        "per_class": per_class,
    }


def feature_importance(model, features):
    pairs = sorted(
        zip(features, model.feature_importances_),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return [
        {"feature": name, "importance": round(float(value), 4)}
        for name, value in pairs
    ]


def main():
    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    # Encode the text columns. The encoders are saved so the app can
    # turn user input into the same numbers the models saw.
    encoders = {}
    for column in ["Protocol", "Login_Status", "Attack_Type", "Severity"]:
        encoder = LabelEncoder()
        df[column] = encoder.fit_transform(df[column].astype(str))
        encoders[column] = encoder
        print(f"{column}: {list(encoder.classes_)}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    metrics = {
        "trained_on": date.today().isoformat(),
        "dataset_rows": int(len(df)),
        "test_size": 0.20,
        "random_state": 42,
    }

    # Stage 1 - attack type
    x = df[FEATURES_ATTACK]
    y = df["Attack_Type"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y
    )
    attack_model = RandomForestClassifier(n_estimators=200, random_state=42)
    attack_model.fit(x_train, y_train)
    attack_labels = list(encoders["Attack_Type"].classes_)
    metrics["attack_model"] = evaluate(
        attack_model, x_test, y_test, attack_labels
    )
    metrics["attack_model"]["feature_importance"] = feature_importance(
        attack_model, FEATURES_ATTACK
    )
    print(
        "Attack model  - accuracy "
        f"{metrics['attack_model']['accuracy'] * 100:.2f}%, macro F1 "
        f"{metrics['attack_model']['macro_f1'] * 100:.2f}%"
    )

    # Stage 2 - severity (gets the attack type as an extra input)
    x = df[FEATURES_SEVERITY]
    y = df["Severity"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y
    )
    severity_model = RandomForestClassifier(n_estimators=200, random_state=42)
    severity_model.fit(x_train, y_train)
    severity_labels = list(encoders["Severity"].classes_)
    metrics["severity_model"] = evaluate(
        severity_model, x_test, y_test, severity_labels
    )
    metrics["severity_model"]["feature_importance"] = feature_importance(
        severity_model, FEATURES_SEVERITY
    )
    print(
        "Severity model - accuracy "
        f"{metrics['severity_model']['accuracy'] * 100:.2f}%, macro F1 "
        f"{metrics['severity_model']['macro_f1'] * 100:.2f}%"
    )

    joblib.dump(attack_model, os.path.join(MODEL_DIR, "attack_model.pkl"))
    joblib.dump(severity_model, os.path.join(MODEL_DIR, "severity_model.pkl"))
    joblib.dump(encoders, os.path.join(MODEL_DIR, "encoders.pkl"))
    joblib.dump(FEATURES_ATTACK, os.path.join(MODEL_DIR, "features_attack.pkl"))
    joblib.dump(
        FEATURES_SEVERITY, os.path.join(MODEL_DIR, "features_severity.pkl")
    )
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as handle:
        json.dump(metrics, handle, indent=2)
    print("Saved models and models/metrics.json")


if __name__ == "__main__":
    main()
