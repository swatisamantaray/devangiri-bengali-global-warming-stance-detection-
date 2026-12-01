
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("artifacts/test_split_predictions.csv",
                 keep_default_na=False)

print("Test samples:", len(df))

LABELS = ["Favour", "Against", "None"]

def normalize(x):
    x = str(x).strip().lower()
    return {
        "favour": "Favour",
        "against": "Against",
        "none": "None",
        "neutral": "None"
    }.get(x, "INVALID")

df["label"] = df["label"].apply(normalize)
df["pred"] = df["pred"].apply(normalize)

print("\nActual labels:")
print(df["label"].value_counts())

print("\nPredicted labels:")
print(df["pred"].value_counts())

valid = df[
    df["label"].isin(LABELS) &
    df["pred"].isin(LABELS)
].copy()

print("\nExact matches:",
      (valid["label"] == valid["pred"]).sum())

print("Mismatches:",
      (valid["label"] != valid["pred"]).sum())

print("\nActual vs Predicted:")
print(confusion_matrix(
    valid["label"], valid["pred"], labels=LABELS
))

print("\nAccuracy:",
      accuracy_score(valid["label"], valid["pred"]))

print("\nAccuracy by language:")
for language, group in valid.groupby("language"):
    print(language, accuracy_score(group["label"], group["pred"]))

print("\nIncorrect predictions:")
print(valid[valid["label"] != valid["pred"]][
    ["comment_text", "label", "pred"]
].to_string(index=False))

print("\nMissing classes:",
      set(LABELS) - set(valid["label"].unique()))
