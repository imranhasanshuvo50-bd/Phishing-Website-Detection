
import time
import pandas as pd
from pathlib import Path

from sklearn.model_selection import (
    train_test_split, StratifiedKFold
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score
)
from sklearn.base import clone

PROJECT = Path(__file__).resolve().parent.parent
TRAIN_FILE = PROJECT / "dataset" / "train.csv"
RESULTS = PROJECT / "results"
RESULTS.mkdir(exist_ok=True)

# Pilot experiment: training data only
PILOT_SIZE = 25000

df = pd.read_csv(TRAIN_FILE)

if len(df) > PILOT_SIZE:
    df, _ = train_test_split(
        df,
        train_size=PILOT_SIZE,
        stratify=df["label"],
        random_state=42
    )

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
    "Linear SVM": LinearSVC(
        dual=False,
        max_iter=6000,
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
    )
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y), start=1
):
    X_train = X.iloc[train_idx].copy()
    X_val = X.iloc[val_idx].copy()
    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    # Remove constant columns using fold training only
    constant = X_train.columns[
        X_train.nunique() <= 1
    ]
    X_train = X_train.drop(columns=constant)

    # Remove duplicate feature columns
    duplicate = X_train.T.duplicated()
    X_train = X_train.loc[:, ~duplicate]

    # Apply identical columns to validation
    X_val = X_val[X_train.columns]

    # Identify discrete features for MI
    discrete_mask = [
        pd.api.types.is_integer_dtype(X_train[c])
        or pd.api.types.is_bool_dtype(X_train[c])
        for c in X_train.columns
    ]

    # Recalculate MI inside EACH training fold
    mi = mutual_info_classif(
        X_train,
        y_train,
        discrete_features=discrete_mask,
        random_state=42
    )

    ranked = X_train.columns[
        mi.argsort()[::-1]
    ].tolist()

    feature_groups = {
        f"Top-{k}": ranked[:k]
        for k in [5, 10, 15, 20]
        if k <= len(ranked)
    }
    feature_groups["All"] = X_train.columns.tolist()

    print(f"\n=== FOLD {fold}/5 ===", flush=True)

    for group_name, columns in feature_groups.items():
        for name, estimator in models.items():

            # Fit scaling only on fold training data
            if name in ["Linear SVM", "Logistic Regression"]:
                model = make_pipeline(
                    StandardScaler(),
                    clone(estimator)
                )
            else:
                model = clone(estimator)

            start = time.perf_counter()

            model.fit(X_train[columns], y_train)

            train_time = time.perf_counter() - start

            pred = model.predict(X_val[columns])

            # In PhiUSIIL: 0 = Phishing
            results.append({
                "Fold": fold,
                "FeatureSet": group_name,
                "Model": name,
                "Accuracy": accuracy_score(y_val, pred),
                "Precision": precision_score(
                    y_val, pred, pos_label=0,
                    zero_division=0
                ),
                "Recall": recall_score(
                    y_val, pred, pos_label=0,
                    zero_division=0
                ),
                "F1": f1_score(
                    y_val, pred, pos_label=0,
                    zero_division=0
                ),
                "TrainTime": train_time
            })

            print(
                f"{group_name:7} | {name:20} | Done",
                flush=True
            )

# Save all fold results
raw = pd.DataFrame(results)
raw.to_csv(
    RESULTS / "cv_pilot_details.csv",
    index=False
)

# Calculate mean scores across five folds
summary = raw.groupby(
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
    "F1", ascending=False
)

summary.to_csv(
    RESULTS / "cv_pilot_summary.csv",
    index=False
)

print("\n=== CROSS-VALIDATION SUMMARY ===")
print(summary.to_string(index=False))

print("\nBest pilot configuration:")
print(summary.iloc[0].to_string())

print("\nPilot results saved successfully.")
