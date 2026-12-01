
import os
import json
import pandas as pd
import numpy as np
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification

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

from infer import clean_text

# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_DIR = "artifacts/model"
TEST_FILE = "unseen_test.csv"
OUTPUT_DIR = "artifacts/unseen_evaluation"

LABELS = ["Favour", "Against", "None"]
LABEL_TO_ID = {
    "Favour": 0,
    "Against": 1,
    "None": 2
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# ==========================================
# 2. LOAD SAVED MODEL
# ==========================================

if not os.path.isdir(MODEL_DIR):
    raise FileNotFoundError(
        f"Model folder not found: {MODEL_DIR}"
    )

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

model.to(device)
model.eval()

print("Saved IndicBERT model loaded successfully!")

# ==========================================
# 3. LOAD UNSEEN TEST DATA
# ==========================================

if not os.path.exists(TEST_FILE):
    raise FileNotFoundError(
        f"{TEST_FILE} not found. Create it first."
    )

df = pd.read_csv(
    TEST_FILE,
    keep_default_na=False,
    encoding="utf-8-sig"
)

required = ["comment_text", "language", "label"]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

# ==========================================
# 4. CLEAN AND NORMALIZE DATA
# ==========================================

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

df["text"] = df["comment_text"].apply(clean_text)

df = df[
    df["label"].isin(LABELS) &
    (df["text"].str.strip() != "")
].copy()

if len(df) == 0:
    raise ValueError("No valid labelled test samples found.")

print("\nTest samples:", len(df))
print("\nActual label distribution:")
print(df["label"].value_counts())

# ==========================================
# 5. GENERATE PREDICTIONS
# ==========================================

predictions = []

batch_size = 16

texts = df["text"].tolist()

for start in range(0, len(texts), batch_size):

    batch_texts = texts[start:start + batch_size]

    inputs = tokenizer(
        batch_texts,
        truncation=True,
        max_length=128,
        padding=True,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    predicted_ids = torch.argmax(
        outputs.logits,
        dim=-1
    ).cpu().numpy()

    predictions.extend(predicted_ids.tolist())

df["pred"] = [
    LABELS[int(i)] for i in predictions
]

# ==========================================
# 6. CALCULATE METRICS
# ==========================================

y_true = df["label"].map(LABEL_TO_ID).to_numpy()
y_pred = df["pred"].map(LABEL_TO_ID).to_numpy()

accuracy = accuracy_score(y_true, y_pred)

precision_macro = precision_score(
    y_true, y_pred, average="macro",
    labels=[0, 1, 2], zero_division=0
)

precision_weighted = precision_score(
    y_true, y_pred, average="weighted",
    labels=[0, 1, 2], zero_division=0
)

recall_macro = recall_score(
    y_true, y_pred, average="macro",
    labels=[0, 1, 2], zero_division=0
)

recall_weighted = recall_score(
    y_true, y_pred, average="weighted",
    labels=[0, 1, 2], zero_division=0
)

f1_macro = f1_score(
    y_true, y_pred, average="macro",
    labels=[0, 1, 2], zero_division=0
)

f1_weighted = f1_score(
    y_true, y_pred, average="weighted",
    labels=[0, 1, 2], zero_division=0
)

mcc = matthews_corrcoef(y_true, y_pred)

balanced_acc = balanced_accuracy_score(
    y_true, y_pred
)

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true, y_pred,
    labels=[0, 1, 2]
)

cm_df = pd.DataFrame(
    cm,
    index=LABELS,
    columns=LABELS
)

# ==========================================
# 8. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2],
    target_names=LABELS,
    output_dict=True,
    zero_division=0
)

# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

print("\n========== UNSEEN TEST EVALUATION ==========")

print("Test samples:", len(df))
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision Macro: {precision_macro:.4f}")
print(f"Precision Weighted: {precision_weighted:.4f}")
print(f"Recall Macro: {recall_macro:.4f}")
print(f"Recall Weighted: {recall_weighted:.4f}")
print(f"F1 Macro: {f1_macro:.4f}")
print(f"F1 Weighted: {f1_weighted:.4f}")
print(f"Balanced Accuracy: {balanced_acc:.4f}")
print(f"MCC: {mcc:.4f}")

print("\nConfusion Matrix:")
print(cm_df)

print("\nClassification Report:")
print(classification_report(
    y_true, y_pred,
    labels=[0, 1, 2],
    target_names=LABELS,
    zero_division=0
))

# ==========================================
# 10. SAVE RESULTS
# ==========================================

df.to_csv(
    os.path.join(OUTPUT_DIR, "predictions.csv"),
    index=False,
    encoding="utf-8-sig"
)

results = {
    "test_samples": int(len(df)),
    "accuracy": float(accuracy),
    "precision_macro": float(precision_macro),
    "precision_weighted": float(precision_weighted),
    "recall_macro": float(recall_macro),
    "recall_weighted": float(recall_weighted),
    "f1_macro": float(f1_macro),
    "f1_weighted": float(f1_weighted),
    "balanced_accuracy": float(balanced_acc),
    "mcc": float(mcc),
    "confusion_matrix": cm.tolist(),
    "classification_report": report
}

with open(
    os.path.join(OUTPUT_DIR, "metrics.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

print("\nResults saved in:", OUTPUT_DIR)
print("Evaluation completed!")
