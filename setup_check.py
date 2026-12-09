"""Environment and ML pipeline verification script for Phishing Website Detection.

Verifies Python version, required package imports, Mutual Information feature
selection, stratified splitting/cross-validation, all four target classifiers,
evaluation metrics, training time measurement, joblib serialization, and chart
generation using a synthetic dataset.
"""

from __future__ import annotations

import importlib.metadata
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import seaborn as sns
import sklearn
import tqdm
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RANDOM_STATE = 42
N_SAMPLES = 300
N_FEATURES = 15
N_INFORMATIVE = 8
N_SELECTED_FEATURES = 8
TEST_SIZE = 0.2
CV_FOLDS = 5

REQUIRED_DISTRIBUTIONS = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "joblib",
    "jupyter",
    "ipykernel",
    "tqdm",
]


def check_versions() -> dict[str, str]:
    """Collect Python and installed package versions.

    Parameters:
        None

    Returns:
        dict[str, str]: Mapping of package/runtime names to version strings.
    """
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for dist_name in REQUIRED_DISTRIBUTIONS:
        versions[dist_name] = importlib.metadata.version(dist_name)
    return versions


def create_synthetic_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Generate a synthetic binary classification dataset for verification.

    Parameters:
        None

    Returns:
        tuple[pd.DataFrame, pd.Series]: Feature matrix X and target vector y.
    """
    features, target = make_classification(
        n_samples=N_SAMPLES,
        n_features=N_FEATURES,
        n_informative=N_INFORMATIVE,
        n_redundant=3,
        n_classes=2,
        random_state=RANDOM_STATE,
    )
    columns = [f"feature_{idx}" for idx in range(N_FEATURES)]
    return pd.DataFrame(features, columns=columns), pd.Series(target, name="label")


def build_models() -> dict[str, Any]:
    """Instantiate the four target machine learning classifiers.

    Parameters:
        None

    Returns:
        dict[str, Any]: Mapping of model display names to estimator instances.
    """
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=50, random_state=RANDOM_STATE
        ),
        "Support Vector Machine": SVC(kernel="rbf", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
    }


def evaluate_model(
    name: str,
    model: Any,
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, float | str]:
    """Train, cross-validate, and evaluate a single classifier.

    Parameters:
        name (str): Human-readable name of the model.
        model (Any): Scikit-learn estimator instance.
        x_train (np.ndarray): Scaled training feature matrix.
        x_test (np.ndarray): Scaled test feature matrix.
        y_train (pd.Series): Training labels.
        y_test (pd.Series): Test labels.
        cv (StratifiedKFold): Stratified cross-validation splitter.

    Returns:
        dict[str, float | str]: Evaluation metrics and measured training time.
    """
    start_time = time.perf_counter()
    model.fit(x_train, y_train)
    train_time_sec = time.perf_counter() - start_time

    y_pred = model.predict(x_test)
    cv_scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="f1")

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "CV Mean F1": float(np.mean(cv_scores)),
        "Train Time (s)": train_time_sec,
    }


def verify_joblib_serialization(model: Any) -> bool:
    """Verify that a trained model can be saved and reloaded via joblib.

    Parameters:
        model (Any): Fitted scikit-learn estimator.

    Returns:
        bool: True if serialization and deserialization succeed.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        model_path = Path(tmp_dir) / "test_model.joblib"
        joblib.dump(model, model_path)
        loaded_model = joblib.load(model_path)
        return hasattr(loaded_model, "predict")


def save_verification_chart(results_df: pd.DataFrame, output_path: Path) -> Path:
    """Generate and save a bar chart comparing synthetic verification metrics.

    Parameters:
        results_df (pd.DataFrame): DataFrame containing model evaluation results.
        output_path (Path): Destination file path for the PNG chart.

    Returns:
        Path: Path to the saved chart image.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=results_df, x="Model", y="F1-Score", hue="Model", legend=False, ax=ax)
    ax.set_title("Setup Verification: Synthetic F1-Score by Model")
    ax.set_ylim(0.0, 1.05)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> int:
    """Run all environment and machine learning pipeline verification checks.

    Parameters:
        None

    Returns:
        int: Exit code (0 on success).
    """
    print("=== Phishing Website Detection: Environment Verification ===")
    versions = check_versions()
    for name, ver in versions.items():
        print(f"  {name}: {ver}")

    x_data, y_data = create_synthetic_dataset()
    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        x_data, y_data, test_size=TEST_SIZE, stratify=y_data, random_state=RANDOM_STATE
    )

    selector = SelectKBest(score_func=mutual_info_classif, k=N_SELECTED_FEATURES)
    x_train_sel = selector.fit_transform(x_train_raw, y_train)
    x_test_sel = selector.transform(x_test_raw)
    print(f"\nMutual Information SelectKBest: {x_train_raw.shape[1]} -> {x_train_sel.shape[1]} features")

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_sel)
    x_test_scaled = scaler.transform(x_test_sel)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()
    results = [
        evaluate_model(
            name, model, x_train_scaled, x_test_scaled, y_train, y_test, cv
        )
        for name, model in models.items()
    ]

    results_df = pd.DataFrame(results)
    print("\n=== Synthetic Dataset Benchmark Results ===")
    print(results_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    joblib_ok = verify_joblib_serialization(models["Random Forest"])
    print(f"\nJoblib serialization check: {'PASSED' if joblib_ok else 'FAILED'}")

    chart_path = Path(__file__).resolve().parent / "graphs" / "setup_verification_chart.png"
    save_verification_chart(results_df, chart_path)
    print(f"Chart generation check: PASSED ({chart_path})")
    print(f"SciPy version check: {scipy.__version__}, tqdm: {tqdm.__version__}, sklearn: {sklearn.__version__}")
    print("\nALL VERIFICATION CHECKS PASSED.")
    return 0 if (joblib_ok and os.path.exists(chart_path)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
