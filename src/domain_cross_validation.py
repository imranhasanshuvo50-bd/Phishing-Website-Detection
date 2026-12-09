
import time
import numpy as np
import pandas as pd
import tldextract

from pathlib import Path
from urllib.parse import urlsplit

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.base import clone

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

PROJECT = Path(__file__).resolve().parent.parent
INPUT = PROJECT / "dataset" / "domain_train.csv"
RESULTS = PROJECT / "results"
RESULTS.mkdir(exist_ok=True)

df = pd.read_csv(INPUT)

assert not df["URL"].duplicated().any()
assert df["label"].isin([0, 1]).all()
assert not df.isna().any().any()

# Offline registered-domain extraction
extractor = tldextract.TLDExtract(
    suffix_list_urls=()
)

def get_domain(url):
    url = str(url).strip()

    if "://" not in url:
        url = "http://" + url

    hostname = urlsplit(url).hostname or ""
    result = extractor(hostname)

    if result.domain and result.suffix:
        return result.domain + "." + result.suffix

    return hostname.lower()

groups = df["URL"].map(get_domain)

assert (groups != "").all()

# URL and domain groups are NOT ML input features
X = df.drop(columns=["URL", "label"])
y = df["label"]

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=80,
        max_depth=20,
        min_samples_leaf=2,
        n_jobs=2,
        random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=20,
        min_samples_leaf=2,
        random_state=42
    ),
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),
    "Linear SVM": LinearSVC(
        dual=False,
        max_iter=6000,
        random_state=42
    )
}

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y, groups=groups),
    start=1
):
    # Verify no domain overlap inside this fold
    train_groups = set(groups.iloc[train_idx])
    val_groups = set(groups.iloc[val_idx])

    assert train_groups.isdisjoint(val_groups)

    X_train = X.iloc[train_idx].copy()
    X_val = X.iloc[val_idx].copy()
    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    # Remove constant features using fold training
    constant = X_train.columns[
        X_train.nunique() <= 1
    ]
    X_train = X_train.drop(columns=constant)

    # Remove duplicate feature columns
    duplicate_mask = X_train.T.duplicated()
    X_train = X_train.loc[:, ~duplicate_mask]

    # Apply same columns to validation
    X_val = X_val[X_train.columns]

    # Determine discrete features
    discrete_mask = [
        pd.api.types.is_integer_dtype(X_train[c])
        or pd.api.types.is_bool_dtype(X_train[c])
        for c in X_train.columns
    ]

    # Feature selection inside each training fold
    mi_scores = mutual_info_classif(
        X_train,
        y_train,
        discrete_features=discrete_mask,
        random_state=42
    )

    order = np.argsort(-mi_scores, kind="stable")
    ranked = X_train.columns[order].tolist()

    feature_groups = {
        f"Top-{k}": ranked[:k]
        for k in [5, 10, 15, 20]
        if k <= len(ranked)
    }
    feature_groups["All"] = X_train.columns.tolist()

    print(
        f"\n=== DOMAIN CV FOLD {fold}/5 ===",
        flush=True
    )
    print("Training:", len(train_idx))
    print("Validation:", len(val_idx))
    print("Domain Overlap: 0")

    for feature_set, columns in feature_groups.items():
        for model_name, estimator in models.items():

            if model_name in [
                "Linear SVM",
                "Logistic Regression"
            ]:
                model = make_pipeline(
                    StandardScaler(),
                    clone(estimator)
                )
            else:
                model = clone(estimator)

            start = time.perf_counter()
            model.fit(X_train[columns], y_train)
            training_time = time.perf_counter() - start

            prediction = model.predict(X_val[columns])

            results.append({
                "Fold": fold,
                "Model": model_name,
                "FeatureSet": feature_set,
                "Accuracy": accuracy_score(
                    y_val, prediction
                ),
                "Precision": precision_score(
                    y_val, prediction,
                    pos_label=0, zero_division=0
                ),
                "Recall": recall_score(
                    y_val, prediction,
                    pos_label=0, zero_division=0
                ),
                "F1": f1_score(
                    y_val, prediction,
                    pos_label=0, zero_division=0
                ),
                "TrainTime": training_time
            })

            print(
                f"{feature_set:7} | "
                f"{model_name:20} | Done",
                flush=True
            )

details = pd.DataFrame(results)

details.to_csv(
    RESULTS / "domain_cv_details.csv",
    index=False
)

summary = details.groupby(
    ["Model", "FeatureSet"],
    as_index=False
).agg(
    Accuracy=("Accuracy", "mean"),
    Precision=("Precision", "mean"),
    Recall=("Recall", "mean"),
    F1=("F1", "mean"),
    F1_STD=("F1", "std"),
    TrainTime=("TrainTime", "mean")
)

summary = summary.sort_values(
    "F1",
    ascending=False
)

summary.to_csv(
    RESULTS / "domain_cv_summary.csv",
    index=False
)

print("\n=== DOMAIN CROSS-VALIDATION SUMMARY ===")
print(summary.to_string(index=False))

print("\n=== BEST CONFIGURATION ===")
print(summary.iloc[0].to_string())

print("\nResults saved successfully.")
