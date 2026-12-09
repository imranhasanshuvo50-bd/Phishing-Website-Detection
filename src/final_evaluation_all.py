
import time
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tldextract

from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

PROJECT = Path(__file__).resolve().parent.parent
DATASET = PROJECT / "dataset"
RESULTS = PROJECT / "results"
MODELS = PROJECT / "models"
GRAPHS = PROJECT / "graphs"

for folder in [RESULTS, MODELS, GRAPHS]:
    folder.mkdir(parents=True, exist_ok=True)

# STEP 1: Load held-out domain-disjoint datasets
train = pd.read_csv(DATASET / "domain_train.csv")
test = pd.read_csv(DATASET / "domain_test.csv")

assert train["label"].isin([0, 1]).all()
assert test["label"].isin([0, 1]).all()
assert not train.isna().any().any()
assert not test.isna().any().any()

assert set(train["URL"]).isdisjoint(set(test["URL"]))

# Verify registered-domain separation
extractor = tldextract.TLDExtract(suffix_list_urls=())

def get_domain(url):
    url = str(url).strip()
    if "://" not in url:
        url = "http://" + url

    hostname = (urlsplit(url).hostname or "").lower()
    result = extractor(hostname)

    if result.domain and result.suffix:
        return result.domain + "." + result.suffix

    return hostname

train_domains = set(train["URL"].map(get_domain))
test_domains = set(test["URL"].map(get_domain))

assert "" not in train_domains
assert "" not in test_domains
assert train_domains.isdisjoint(test_domains)

print("=== DATASET VERIFICATION ===")
print("Training URLs:", len(train))
print("Testing URLs:", len(test))
print("Domain Overlap: 0")

# STEP 2: Prepare features
X_train = train.drop(columns=["URL", "label"])
X_test = test.drop(columns=["URL", "label"])
y_train = train["label"]
y_test = test["label"]

assert list(X_train.columns) == list(X_test.columns)

# Remove constant features based on TRAINING data
constant = X_train.columns[
    X_train.nunique() <= 1
].tolist()

X_train = X_train.drop(columns=constant)

# Remove duplicate feature columns
duplicate_mask = X_train.T.duplicated()
duplicate = X_train.columns[duplicate_mask].tolist()

X_train = X_train.loc[:, ~duplicate_mask]
X_test = X_test[X_train.columns]

print("Constant features removed:", constant)
print("Duplicate features removed:", duplicate)
print("Remaining features:", X_train.shape[1])

# STEP 3: Mutual Information on TRAINING data only
discrete_mask = [
    pd.api.types.is_integer_dtype(X_train[c])
    or pd.api.types.is_bool_dtype(X_train[c])
    for c in X_train.columns
]

start = time.perf_counter()

mi_scores = mutual_info_classif(
    X_train,
    y_train,
    discrete_features=discrete_mask,
    random_state=42
)

mi_time = time.perf_counter() - start

order = np.argsort(-mi_scores, kind="stable")
ranked_features = X_train.columns[order].tolist()

ranking = pd.DataFrame({
    "Feature": ranked_features,
    "MI_Score": mi_scores[order]
})

ranking.to_csv(
    RESULTS / "final_all_mi_ranking.csv",
    index=False
)

# STEP 4: All feature groups
feature_groups = {
    f"Top-{k}": ranked_features[:k]
    for k in [5, 10, 15, 20]
    if k <= len(ranked_features)
}

feature_groups["All"] = X_train.columns.tolist()

# STEP 5: Four ML algorithms
def build_model(name):
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=80,
            max_depth=20,
            min_samples_leaf=2,
            n_jobs=2,
            random_state=42
        )

    if name == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=20,
            min_samples_leaf=2,
            random_state=42
        )

    if name == "Logistic Regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                random_state=42
            )
        )

    if name == "Linear SVM":
        return make_pipeline(
            StandardScaler(),
            LinearSVC(
                dual=False,
                max_iter=6000,
                random_state=42
            )
        )

    raise ValueError("Unknown model: " + name)

model_names = [
    "Random Forest",
    "Decision Tree",
    "Logistic Regression",
    "Linear SVM"
]

# Selected BEFORE final testing using domain CV
cv_selected = {
    "Random Forest": "All",
    "Decision Tree": "All",
    "Logistic Regression": "Top-10",
    "Linear SVM": "Top-20"
}

results = []

# STEP 6: Train and evaluate all 20 configurations
for model_name in model_names:

    for feature_set, columns in feature_groups.items():

        print(
            f"\n=== {model_name} | {feature_set} ===",
            flush=True
        )

        model = build_model(model_name)

        # Training time: model.fit() only
        start = time.perf_counter()

        model.fit(X_train[columns], y_train)

        train_time = time.perf_counter() - start

        # Batch prediction time
        start = time.perf_counter()

        predictions = model.predict(X_test[columns])

        prediction_time = time.perf_counter() - start

        # Evaluation: phishing is label 0
        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test, predictions,
            pos_label=0, zero_division=0
        )

        recall = recall_score(
            y_test, predictions,
            pos_label=0, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions,
            pos_label=0, zero_division=0
        )

        # Labels: 0 = Phishing, 1 = Legitimate
        cm = confusion_matrix(
            y_test, predictions,
            labels=[0, 1]
        )

        TP, FN = cm[0]
        FP, TN = cm[1]

        results.append({
            "Model": model_name,
            "FeatureSet": feature_set,
            "FeatureCount": len(columns),
            "CV_Selected": (
                feature_set == cv_selected[model_name]
            ),
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "TrainTime_s": train_time,
            "PredictionTime_s": prediction_time,
            "BatchAvgPrediction_ms_per_URL":
                prediction_time * 1000 / len(test),
            "TP": int(TP),
            "TN": int(TN),
            "FP": int(FP),
            "FN": int(FN)
        })

        # Save this configuration's trained model
        safe_name = model_name.lower().replace(" ", "_")
        safe_set = feature_set.lower()

        filename = f"{safe_name}_{safe_set}.joblib"

        joblib.dump({
            "model": model,
            "feature_columns": columns,
            "feature_set": feature_set,
            "label_mapping": {
                0: "Phishing",
                1: "Legitimate"
            },
            "input_type": "pre-extracted URL features"
        }, MODELS / filename, compress=3)

        # Confusion matrix image
        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Phishing", "Legitimate"]
        )

        display.plot(cmap="Blues", values_format="d")
        plt.title(f"{model_name} - {feature_set}")
        plt.tight_layout()

        plt.savefig(
            GRAPHS / f"cm_{safe_name}_{safe_set}.png",
            dpi=150
        )
        plt.close()

        print(f"Accuracy:  {accuracy * 100:.4f}%")
        print(f"Precision: {precision * 100:.4f}%")
        print(f"Recall:    {recall * 100:.4f}%")
        print(f"F1:        {f1 * 100:.4f}%")
        print(f"Train Time: {train_time:.4f} s")
        print(f"Prediction Time: {prediction_time:.4f} s")
        print(f"TP={TP}, TN={TN}, FP={FP}, FN={FN}")

# STEP 7: Save complete comparison
summary = pd.DataFrame(results)

summary.to_csv(
    RESULTS / "final_all_20_results.csv",
    index=False
)

# STEP 8: F1 comparison graph
fig, ax = plt.subplots(figsize=(10, 6))

set_order = ["Top-5", "Top-10", "Top-15", "Top-20", "All"]

for name in model_names:
    subset = summary[summary["Model"] == name]
    values = subset.set_index("FeatureSet")["F1"]

    available = [
        s for s in set_order if s in values.index
    ]

    ax.plot(
        available,
        [values[s] * 100 for s in available],
        marker="o",
        label=name
    )

ax.set_xlabel("Feature Set")
ax.set_ylabel("F1-Score (%)")
ax.set_title("Final Test: F1-Score Comparison")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(
    GRAPHS / "final_all_f1_comparison.png",
    dpi=200
)
plt.close()

# STEP 9: Display final results
print("\n=== FINAL TEST: ALL 20 CONFIGURATIONS ===")

display_cols = [
    "Model", "FeatureSet", "FeatureCount",
    "Accuracy", "Precision", "Recall",
    "F1", "TrainTime_s"
]

print(
    summary[display_cols].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n=== PRESELECTED CONFIGURATIONS ===")
print(
    summary.loc[summary["CV_Selected"], display_cols]
    .to_string(index=False)
)

print("\nMI Selection Time:", round(mi_time, 4), "s")
print("Total Configurations:", len(summary))
print("Domain Overlap: 0")
print("All results saved successfully.")
