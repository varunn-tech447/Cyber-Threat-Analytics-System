import pandas as pd

DATASET_PATH = "dataset/cyber_threat_dataset_8000.csv"

df = pd.read_csv(DATASET_PATH)

print("=" * 60)
print("CYBER THREAT DATASET ANALYSIS")
print("=" * 60)

print("\nDataset shape:")
print(df.shape)

print("\nAttack Type distribution:")
print(df["Attack_Type"].value_counts())

print("\nAttack Type percentage:")
print(
    df["Attack_Type"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\n" + "=" * 60)
print("FEATURES BY ATTACK TYPE")
print("=" * 60)

numeric_columns = [
    "Traffic_Volume",
    "Failed_Login_Attempts",
    "Packet_Size",
    "Response_Time",
    "CPU_Usage",
    "Memory_Usage",
    "Destination_Port",
    "Risk_Score"
]

for column in numeric_columns:

    print(f"\n--- {column} ---")

    print(
        df.groupby("Attack_Type")[column]
        .agg(["mean", "min", "max"])
        .round(2)
    )


print("\n" + "=" * 60)
print("CATEGORICAL FEATURES")
print("=" * 60)

print("\nProtocol vs Attack Type:")
print(
    pd.crosstab(
        df["Protocol"],
        df["Attack_Type"],
        normalize="columns"
    ).round(2)
)

print("\nLogin Status vs Attack Type:")
print(
    pd.crosstab(
        df["Login_Status"],
        df["Attack_Type"],
        normalize="columns"
    ).round(2)
)


print("\n" + "=" * 60)
print("ATTACK TYPE + SEVERITY")
print("=" * 60)

print(
    pd.crosstab(
        df["Attack_Type"],
        df["Severity"],
        normalize="index"
    ).round(2)
)

print("\nAnalysis completed.")
