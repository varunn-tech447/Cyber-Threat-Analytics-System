import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# 1. PROJECT PATHS
# ============================================================

DATASET_PATH = os.path.join(
    "dataset",
    "cyber_threat_dataset_8000.csv"
)

MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("=" * 60)
print("CYBER THREAT ANALYTICS - MODEL TRAINING")
print("=" * 60)

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"\nDataset not found:\n{DATASET_PATH}\n\n"
        "Make sure cyber_threat_dataset_8000.csv is inside "
        "the dataset folder."
    )

df = pd.read_csv(DATASET_PATH)

print(f"\nDataset loaded successfully.")
print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")


# ============================================================
# 3. BASIC DATA CHECK
# ============================================================

print("\n" + "=" * 60)
print("DATASET CHECK")
print("=" * 60)

print("\nMissing values:")
print(df.isnull().sum())

print(f"\nTotal missing values: {df.isnull().sum().sum()}")

print(f"\nDuplicate rows: {df.duplicated().sum()}")


# ============================================================
# 4. REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Traffic_Volume",
    "Failed_Login_Attempts",
    "Packet_Size",
    "Response_Time",
    "CPU_Usage",
    "Memory_Usage",
    "Destination_Port",
    "Protocol",
    "Login_Status",
    "Attack_Type",
    "Severity"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        "\nThe following required columns are missing:\n"
        + "\n".join(missing_columns)
    )

print("\nAll required columns are present.")


# ============================================================
# 5. ENCODE CATEGORICAL VARIABLES
# ============================================================

print("\n" + "=" * 60)
print("ENCODING CATEGORICAL VARIABLES")
print("=" * 60)

categorical_columns = [
    "Protocol",
    "Login_Status",
    "Attack_Type",
    "Severity"
]

encoders = {}

for column in categorical_columns:

    encoder = LabelEncoder()

    df[column] = encoder.fit_transform(
        df[column].astype(str)
    )

    encoders[column] = encoder

    print(f"{column}: {len(encoder.classes_)} classes")


# ============================================================
# 6. DEFINE FEATURES
# ============================================================

features_attack = [
    "Traffic_Volume",
    "Failed_Login_Attempts",
    "Packet_Size",
    "Response_Time",
    "CPU_Usage",
    "Memory_Usage",
    "Destination_Port",
    "Protocol",
    "Login_Status"
]

features_severity = features_attack + [
    "Attack_Type"
]


# ============================================================
# 7. STAGE 1 — ATTACK TYPE CLASSIFICATION
# ============================================================

print("\n" + "=" * 60)
print("STAGE 1 — ATTACK TYPE CLASSIFICATION")
print("=" * 60)

X_attack = df[features_attack]
y_attack = df["Attack_Type"]

X_attack_train, X_attack_test, y_attack_train, y_attack_test = (
    train_test_split(
        X_attack,
        y_attack,
        test_size=0.20,
        random_state=42,
        stratify=y_attack
    )
)

print(f"\nTraining samples: {len(X_attack_train)}")
print(f"Testing samples : {len(X_attack_test)}")

attack_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

print("\nTraining Attack Type Random Forest...")

attack_model.fit(
    X_attack_train,
    y_attack_train
)

attack_predictions = attack_model.predict(
    X_attack_test
)

attack_accuracy = accuracy_score(
    y_attack_test,
    attack_predictions
)

attack_f1 = f1_score(
    y_attack_test,
    attack_predictions,
    average="macro"
)

print("\nAttack Type Results:")
print(f"Accuracy : {attack_accuracy * 100:.2f}%")
print(f"Macro F1 : {attack_f1 * 100:.2f}%")


# ============================================================
# 8. STAGE 2 — SEVERITY CLASSIFICATION
# ============================================================

print("\n" + "=" * 60)
print("STAGE 2 — SEVERITY CLASSIFICATION")
print("=" * 60)

X_severity = df[features_severity]
y_severity = df["Severity"]

X_sev_train, X_sev_test, y_sev_train, y_sev_test = (
    train_test_split(
        X_severity,
        y_severity,
        test_size=0.20,
        random_state=42,
        stratify=y_severity
    )
)

print(f"\nTraining samples: {len(X_sev_train)}")
print(f"Testing samples : {len(X_sev_test)}")

severity_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

print("\nTraining Severity Random Forest...")

severity_model.fit(
    X_sev_train,
    y_sev_train
)

severity_predictions = severity_model.predict(
    X_sev_test
)

severity_accuracy = accuracy_score(
    y_sev_test,
    severity_predictions
)

severity_f1 = f1_score(
    y_sev_test,
    severity_predictions,
    average="macro"
)

print("\nSeverity Results:")
print(f"Accuracy : {severity_accuracy * 100:.2f}%")
print(f"Macro F1 : {severity_f1 * 100:.2f}%")


# ============================================================
# 9. SAVE MODELS
# ============================================================

print("\n" + "=" * 60)
print("SAVING MODELS")
print("=" * 60)

joblib.dump(
    attack_model,
    os.path.join(MODEL_DIR, "attack_model.pkl")
)

joblib.dump(
    severity_model,
    os.path.join(MODEL_DIR, "severity_model.pkl")
)

joblib.dump(
    encoders,
    os.path.join(MODEL_DIR, "encoders.pkl")
)

joblib.dump(
    features_attack,
    os.path.join(MODEL_DIR, "features_attack.pkl")
)

joblib.dump(
    features_severity,
    os.path.join(MODEL_DIR, "features_severity.pkl")
)

print("\nSaved:")
print("  models/attack_model.pkl")
print("  models/severity_model.pkl")
print("  models/encoders.pkl")
print("  models/features_attack.pkl")
print("  models/features_severity.pkl")


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nStage 1 — Attack Type")
print(f"Accuracy : {attack_accuracy * 100:.2f}%")
print(f"Macro F1 : {attack_f1 * 100:.2f}%")

print("\nStage 2 — Severity")
print(f"Accuracy : {severity_accuracy * 100:.2f}%")
print(f"Macro F1 : {severity_f1 * 100:.2f}%")

print("\nYour trained models are ready for the Streamlit app.")