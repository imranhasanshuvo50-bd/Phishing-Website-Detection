
import pandas as pd
import tldextract
from pathlib import Path
from urllib.parse import urlsplit
from sklearn.model_selection import StratifiedGroupKFold

PROJECT = Path(__file__).resolve().parent.parent
INPUT = PROJECT / "dataset" / "url_features.csv"

TRAIN_OUTPUT = PROJECT / "dataset" / "domain_train.csv"
TEST_OUTPUT = PROJECT / "dataset" / "domain_test.csv"

df = pd.read_csv(INPUT)

assert df["label"].isin([0, 1]).all()
assert not df["URL"].duplicated().any()

# Offline domain extraction
extractor = tldextract.TLDExtract(
    suffix_list_urls=()
)

def get_domain(url):
    url = str(url).strip()

    if "://" not in url:
        url = "http://" + url

    try:
        hostname = urlsplit(url).hostname or ""
    except ValueError:
        return ""

    result = extractor(hostname)

    if result.domain and result.suffix:
        return result.domain + "." + result.suffix

    return hostname.lower()

# Temporary grouping column, not an ML feature
df["domain_group"] = df["URL"].map(get_domain)

assert (df["domain_group"] != "").all()

# Create five candidate domain-disjoint folds
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

overall_phishing_ratio = (df["label"] == 0).mean()

best_score = float("inf")
best_indices = None

for train_idx, test_idx in splitter.split(
    df,
    df["label"],
    groups=df["domain_group"]
):
    test_fraction = len(test_idx) / len(df)
    phishing_ratio = (
        df.iloc[test_idx]["label"] == 0
    ).mean()

    # Prefer 20% test size and similar class ratio
    score = (
        2 * abs(test_fraction - 0.20)
        + abs(phishing_ratio - overall_phishing_ratio)
    )

    if score < best_score:
        best_score = score
        best_indices = (train_idx, test_idx)

train_idx, test_idx = best_indices

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

train_domains = set(train_df["domain_group"])
test_domains = set(test_df["domain_group"])

overlap = train_domains & test_domains

assert len(overlap) == 0
assert set(train_df["URL"]).isdisjoint(
    set(test_df["URL"])
)

# Remove grouping key from ML input files
train_df = train_df.drop(columns=["domain_group"])
test_df = test_df.drop(columns=["domain_group"])

train_df.to_csv(TRAIN_OUTPUT, index=False)
test_df.to_csv(TEST_OUTPUT, index=False)

print("\n=== DOMAIN-DISJOINT SPLIT ===")
print("Training URLs:", len(train_df))
print("Testing URLs:", len(test_df))

print("\nTraining Labels:")
print(train_df["label"].value_counts())

print("\nTesting Labels:")
print(test_df["label"].value_counts())

print("\nTrain Domains:", len(train_domains))
print("Test Domains:", len(test_domains))
print("Overlapping Domains:", len(overlap))

print(
    "Test Size (%):",
    round(100 * len(test_df) / len(df), 2)
)

print("\nSaved:", TRAIN_OUTPUT)
print("Saved:", TEST_OUTPUT)
