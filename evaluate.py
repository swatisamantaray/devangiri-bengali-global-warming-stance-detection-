
import os
import json
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

# -----------------------------------------
# 1. CONFIGURATION
# -----------------------------------------

LABELS = ["Favour", "Against", "None"]

L2I = {
    "Favour": 0,
    "Against": 1,
    "None": 2
}

INPUT_FILE = "artifacts/test_split_predictions.csv"
OUTPUT_DIR = "artifacts/evaluation"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------------------
# 2. LOAD TEST PREDICTIONS
# -----------------------------------------

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"File not found: {INPUT_FILE}\n"
        "Run train.py first to generate test predictions."
    )

df = pd.read_csv(
    INPUT_FILE,
    keep_default_na=False,
    encoding="utf-8-sig"
)

required_columns = ["label", "pred"]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

print("\n========== DATASET INFORMATION ==========")
print("Total test samples:", len(df))
print("\nOriginal label distribution:")
print(df["label"].value_counts())

# -----------------------------------------
# 3. NORMALIZE LABELS
# -----------------------------------------

def normalize_label(value):
    value = str(value).strip().lower()

    mapping = {
        "favour": "Favour",
        "against": "Against",
        "none": "None",
        "neutral": "None"
    }

    return mapping.get(value, None)


df["label"] = df["label"].apply(normalize_label)
df["pred"] = df["pred"].apply(normalize_label)

# Remove invalid or missing labels
valid_mask = (
    df["label"].isin(LABELS) &
    df["pred"].isin(LABELS)
)

invalid_count = int((~valid_mask).sum())

if invalid_count:
    print(f"\nWarning: Removing {invalid_count} invalid rows.")

df = df.loc[valid_mask].copy()

if len(df) == 0:
    raise ValueError("No valid test predictions available.")

# -----------------------------------------
# 4. CONVERT LABELS TO NUMERIC VALUES
# -----------------------------------------

y_true = df["label"].map(L2I).to_numpy()
y_pred = df["pred"].map(L2I).to_numpy()

# -----------------------------------------
# 5. CALCULATE EVALUATION METRICS
# -----------------------------------------

accuracy = accuracy_score(y_true, y_pred)

precision_macro = precision_score(
    y_true, y_pred, average="macro", zero_division=0
)

precision_weighted = precision_score(
    y_true, y_pred, average="weighted", zero_division=0
)

recall_macro = recall_score(
    y_true, y_pred, average="macro", zero_division=0
)

recall_weighted = recall_score(
    y_true, y_pred, average="weighted", zero_division=0
)

f1_macro = f1_score(
    y_true, y_pred, average="macro", zero_division=0
)

f1_weighted = f1_score(
    y_true, y_pred, average="weighted", zero_division=0
)

mcc = matthews_corrcoef(y_true, y_pred)

balanced_acc = balanced_accuracy_score(y_true, y_pred)

# -----------------------------------------
# 6. CONFUSION MATRIX
# -----------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2]
)

cm_df = pd.DataFrame(
    cm,
    index=LABELS,
    columns=LABELS
)

# -----------------------------------------
# 7. CLASSIFICATION REPORT
# -----------------------------------------

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2],
    target_names=LABELS,
    output_dict=True,
    zero_division=0
)

# -----------------------------------------
# 8. DISPLAY RESULTS
# -----------------------------------------

print("\n========== OVERALL EVALUATION ==========")

print(f"Accuracy           : {accuracy:.4f}")
print(f"Precision (Macro)  : {precision_macro:.4f}")
print(f"Precision (Weighted): {precision_weighted:.4f}")
print(f"Recall (Macro)     : {recall_macro:.4f}")
print(f"Recall (Weighted)  : {recall_weighted:.4f}")
print(f"F1 Score (Macro)   : {f1_macro:.4f}")
print(f"F1 Score (Weighted): {f1_weighted:.4f}")
print(f"Balanced Accuracy  : {balanced_acc:.4f}")
print(f"MCC                : {mcc:.4f}")

print("\n========== CONFUSION MATRIX ==========")
print(cm_df)

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=LABELS,
        zero_division=0
    )
)

# -----------------------------------------
# 9. SAVE RESULTS
# -----------------------------------------

results = {
    "total_test_samples": int(len(df)),
    "accuracy": float(accuracy),
    "precision_macro": float(precision_macro),
    "precision_weighted": float(precision_weighted),
    "recall_macro": float(recall_macro),
    "recall_weighted": float(recall_weighted),
    "f1_macro": float(f1_macro),
    "f1_weighted": float(f1_weighted),
    "balanced_accuracy": float(balanced_acc),
    "matthews_correlation_coefficient": float(mcc),
    "labels": LABELS,
    "confusion_matrix": cm.tolist(),
    "classification_report": report
}

with open(
    os.path.join(OUTPUT_DIR, "evaluation_metrics.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

cm_df.to_csv(
    os.path.join(OUTPUT_DIR, "confusion_matrix.csv")
)

print("\n========== SAVED FILES ==========")
print("Evaluation metrics: artifacts/evaluation/evaluation_metrics.json")
print("Confusion matrix : artifacts/evaluation/confusion_matrix.csv")

print("\n========== EVALUATION COMPLETED ==========")
