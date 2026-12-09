
import pandas as pd
from pathlib import Path
from sklearn.feature_selection import mutual_info_classif

PROJECT = Path(__file__).resolve().parent.parent
TRAIN = PROJECT / "dataset" / "train.csv"
OUTPUT = PROJECT / "results" / "mi_feature_ranking.csv"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# Load TRAINING data only
df = pd.read_csv(TRAIN)

X = df.drop(columns=["URL", "label"])
y = df["label"]

# Check missing values
assert not X.isna().any().any()
assert y.isin([0, 1]).all()

# Remove constant features
constant = X.columns[X.nunique() <= 1].tolist()
X = X.drop(columns=constant)

# Remove duplicate feature columns
duplicate_mask = X.T.duplicated()
duplicate = X.columns[duplicate_mask].tolist()
X = X.loc[:, ~duplicate_mask]

# Identify discrete features
discrete_mask = [
    pd.api.types.is_integer_dtype(X[col])
    or pd.api.types.is_bool_dtype(X[col])
    for col in X.columns
]

# Calculate Mutual Information
scores = mutual_info_classif(
    X,
    y,
    discrete_features=discrete_mask,
    random_state=42
)

# Rank features
ranking = pd.DataFrame({
    "Feature": X.columns,
    "MI_Score": scores
}).sort_values(
    "MI_Score", ascending=False
).reset_index(drop=True)

ranking.index += 1
ranking.index.name = "Rank"

# Save ranking
ranking.to_csv(OUTPUT)

print("\n=== FEATURE SELECTION REPORT ===")
print("Original Features:", df.shape[1] - 2)
print("Removed Constant:", constant)
print("Removed Duplicate:", duplicate)
print("Remaining Features:", len(X.columns))

print("\n=== MUTUAL INFORMATION RANKING ===")
print(ranking.to_string())

print("\n=== TOP-K FEATURE GROUPS ===")
for k in [5, 10, 15, 20]:
    if k <= len(ranking):
        selected = ranking.head(k)["Feature"].tolist()
        print(f"\nTop-{k}: {selected}")

print("\nRanking saved to:", OUTPUT)
