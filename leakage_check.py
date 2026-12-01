
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from infer import clean_text

# 1. Load the original dataset used for training
SOURCE_FILE = "data/train.csv"
TEST_FILE = "artifacts/test_split_predictions.csv"

source = pd.read_csv(
    SOURCE_FILE, keep_default_na=False, encoding="utf-8-sig"
)

test = pd.read_csv(
    TEST_FILE, keep_default_na=False, encoding="utf-8-sig"
)

# 2. Check required columns
if "comment_text" not in source.columns:
    raise ValueError("comment_text missing in training dataset")

if "text" not in test.columns:
    raise ValueError("text missing in test predictions file")

# 3. Apply the same text cleaning
source["clean_text"] = source["comment_text"].apply(clean_text)
test["clean_text"] = test["text"].apply(clean_text)

# Remove empty texts
source = source[source["clean_text"].str.strip() != ""].copy()
test = test[test["clean_text"].str.strip() != ""].copy()

# 4. Remove test samples from the original dataset
test_texts = set(test["clean_text"])

candidate_train = source[
    ~source["clean_text"].isin(test_texts)
].copy()

print("\n========== DATASET INFORMATION ==========")
print("Original dataset:", len(source))
print("Test samples:", len(test))
print("Remaining candidate training samples:",
      len(candidate_train))

# 5. Exact overlap check
remaining_texts = set(candidate_train["clean_text"])
exact_overlap = test_texts.intersection(remaining_texts)

print("\nExact overlap after excluding test samples:",
      len(exact_overlap))

# 6. Near-duplicate similarity check
if len(candidate_train) == 0:
    raise ValueError("No candidate training samples available")

all_texts = (
    candidate_train["clean_text"].tolist()
    + test["clean_text"].tolist()
)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=1,
    max_features=20000
)

X = vectorizer.fit_transform(all_texts)

train_X = X[:len(candidate_train)]
test_X = X[len(candidate_train):]

similarities = cosine_similarity(test_X, train_X)

max_similarities = similarities.max(axis=1)

print("\n========== NEAR DUPLICATE CHECK ==========")
print("Average maximum similarity:",
      round(float(max_similarities.mean()), 4))

print("Samples >= 0.90 similarity:",
      int((max_similarities >= 0.90).sum()))

print("Samples >= 0.95 similarity:",
      int((max_similarities >= 0.95).sum()))

print("Samples >= 0.99 similarity:",
      int((max_similarities >= 0.99).sum()))

# 7. Show the most similar candidate for each test sample
best_indices = similarities.argmax(axis=1)

results = pd.DataFrame({
    "test_text": test["clean_text"].tolist(),
    "closest_candidate": candidate_train["clean_text"].iloc[
        best_indices
    ].tolist(),
    "similarity": max_similarities
})

print("\n========== TOP SIMILAR PAIRS ==========")
print(
    results.sort_values("similarity", ascending=False)
    .head(10)
    .to_string(index=False)
)

results.to_csv("leakage_similarity_results.csv", index=False)

print("\nSaved: leakage_similarity_results.csv")
print("\nLeakage check completed.")
print("\n========== EXACT MATCH DETAILS ==========")

for _, row in results[results["similarity"] >= 0.999].head(10).iterrows():
    print("\nTEST:")
    print(row["test_text"])

    print("CANDIDATE:")
    print(row["closest_candidate"])

    print("SIMILARITY:", row["similarity"])