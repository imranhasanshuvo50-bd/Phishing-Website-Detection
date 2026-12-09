
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parent.parent

input_file = PROJECT / "dataset" / "url_features.csv"
train_file = PROJECT / "dataset" / "train.csv"
test_file = PROJECT / "dataset" / "test.csv"

# Load extracted features
df = pd.read_csv(input_file)

# Validate dataset
assert "URL" in df.columns
assert "label" in df.columns
assert df["label"].isin([0, 1]).all()
assert not df["URL"].duplicated().any()
assert not df.isna().any().any()

# Stratified 80/20 split
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["label"]
)

# Ensure URLs do not overlap
overlap = set(train_df["URL"]) & set(test_df["URL"])
assert len(overlap) == 0, "Train/Test URL overlap found!"

# Save separately
train_df.to_csv(train_file, index=False)
test_df.to_csv(test_file, index=False)

print("=== TRAIN / TEST SPLIT ===")
print("Training Rows:", len(train_df))
print("Testing Rows:", len(test_df))

print("\nTraining Labels:")
print(train_df["label"].value_counts())

print("\nTesting Labels:")
print(test_df["label"].value_counts())

print("\nTotal Input Features:", len(df.columns) - 2)
print("Duplicate URLs across sets:", len(overlap))
print("\nSaved:", train_file)
print("Saved:", test_file)
