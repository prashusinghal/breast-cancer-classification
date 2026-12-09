"""Train and evaluate a leakage-safe breast cancer classification pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RANDOM_STATE = 42
CLASS_NAMES = {0: "Malignant", 1: "Benign"}


def ensure_output_directories() -> None:
    """Create output directories when they do not already exist."""
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)


def save_eda_plots(data: pd.DataFrame, target_name: str) -> None:
    """Save class distribution and full-feature correlation heatmap plots."""
    sns.set_theme(style="whitegrid", context="notebook")
    counts = data[target_name].value_counts().sort_index()
    labels = [f"{CLASS_NAMES[i]} ({i})" for i in counts.index]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, counts.values, color=["#c44e52", "#4c72b0"])
    ax.set_title("Breast Cancer Dataset: Class Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of samples")
    for bar, count in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, count + 4, str(count), ha="center")
    fig.tight_layout()
    fig.savefig(FIGURES / "class_distribution.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(19, 16))
    corr = data.drop(columns=[target_name]).corr()
    sns.heatmap(corr, cmap="vlag", center=0, square=True, ax=ax, cbar_kws={"shrink": 0.72})
    ax.set_title("Correlation Heatmap of the 30 Numerical Features", pad=14)
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelrotation=0, labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "correlation_heatmap.png", dpi=180)
    plt.close(fig)


def save_informative_features_plot(correlations: pd.Series) -> None:
    """Plot the five largest absolute target correlations from training data only."""
    ordered = correlations.abs().sort_values().tail(5)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(ordered.index, ordered.values, color="#55a868")
    ax.set_title("Top Five Features by Absolute Training-Target Correlation")
    ax.set_xlabel("Absolute Pearson correlation with target")
    ax.set_ylabel("Feature")
    for y, value in enumerate(ordered.values):
        ax.text(value + 0.005, y, f"{value:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, min(1.0, ordered.max() + 0.12))
    fig.tight_layout()
    fig.savefig(FIGURES / "informative_features.png", dpi=180)
    plt.close(fig)


def build_models() -> dict[str, Pipeline]:
    """Return model pipelines; all learned preprocessing stays inside each pipeline."""
    return {
        "Dummy (most frequent)": Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("model", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1)),
            ]
        ),
    }


def save_model_comparison_plot(comparison: pd.DataFrame) -> None:
    """Create a compact chart of mean CV metrics for each candidate model."""
    metric_columns = ["cv_accuracy_mean", "cv_malignant_precision_mean", "cv_malignant_recall_mean", "cv_malignant_f1_mean"]
    labels = ["Accuracy", "Malignant precision", "Malignant recall", "Malignant F1"]
    ax = comparison.set_index("model")[metric_columns].rename(columns=dict(zip(metric_columns, labels))).plot(
        kind="bar", figsize=(12, 6), ylim=(0, 1.05), color=["#4c72b0", "#dd8452", "#c44e52", "#55a868"]
    )
    ax.set_title("Five-Fold Cross-Validation Performance (Training Partition Only)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Mean score")
    ax.legend(title="Metric", loc="lower right")
    ax.tick_params(axis="x", rotation=0)
    ax.figure.tight_layout()
    ax.figure.savefig(FIGURES / "model_comparison.png", dpi=180)
    plt.close(ax.figure)


def main() -> None:
    """Execute EDA, train-only CV selection, one final held-out evaluation, and serialization."""
    ensure_output_directories()
    dataset = load_breast_cancer()
    # Cast numpy string scalars to native strings so scikit-learn retains feature names.
    feature_names = [str(name) for name in dataset.feature_names]
    data = pd.DataFrame(dataset.data, columns=feature_names)
    data["target"] = dataset.target
    data["original_row_index"] = np.arange(len(data))

    full_duplicate_count = int(data.drop(columns=["original_row_index"]).duplicated().sum())
    feature_duplicate_count = int(data[feature_names].duplicated().sum())
    # Remove repeated feature vectors before splitting to avoid a duplicate leaking between partitions.
    cleaned = data.drop_duplicates(subset=feature_names, keep="first").copy()
    duplicates_removed = len(data) - len(cleaned)

    missing_by_column = cleaned.drop(columns=["original_row_index"]).isna().sum()
    class_counts = cleaned["target"].value_counts().sort_index()
    class_percentages = (class_counts / len(cleaned) * 100).round(2)
    cleaned.drop(columns=["original_row_index"]).describe().T.to_csv(RESULTS / "summary_statistics.csv")
    save_eda_plots(cleaned.drop(columns=["original_row_index"]), "target")

    X = cleaned[feature_names]
    y = cleaned["target"]
    row_indices = cleaned["original_row_index"]
    X_train, X_test, y_train, y_test, train_indices, test_indices = train_test_split(
        X, y, row_indices, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    train_class_counts = y_train.value_counts().sort_index()
    test_class_counts = y_test.value_counts().sort_index()

    # Correlations are calculated after splitting and only from the training partition.
    training_correlations = X_train.assign(target=y_train).corr(numeric_only=True)["target"].drop("target")
    top_correlations = training_correlations.abs().sort_values(ascending=False).head(5)
    save_informative_features_plot(training_correlations)

    eda_lines = [
        "Breast Cancer Wisconsin Diagnostic Dataset - EDA Summary",
        "=" * 58,
        f"Original dimensions: {data.shape[0]} rows x {len(feature_names)} features (plus target).",
        f"Dimensions after duplicate policy: {cleaned.shape[0]} rows x {len(feature_names)} features (plus target).",
        f"Feature names ({len(feature_names)}): {', '.join(feature_names)}",
        "Target labels: 0 = Malignant; 1 = Benign.",
        "\nFirst 10 rows:",
        data.drop(columns=["original_row_index"]).head(10).to_string(),
        "\nData types:",
        data.drop(columns=["original_row_index"]).dtypes.to_string(),
        "\nMissing values by column:",
        missing_by_column.to_string(),
        f"Total missing values: {int(missing_by_column.sum())}",
        f"Exact duplicate rows (features and target): {full_duplicate_count}.",
        f"Identical feature rows: {feature_duplicate_count}.",
        f"Duplicate policy: remove repeated feature vectors before splitting; rows removed: {duplicates_removed}.",
        "\nClass distribution:",
        *[f"{CLASS_NAMES[label]} ({label}): {class_counts[label]} ({class_percentages[label]:.2f}%)" for label in class_counts.index],
        "\nStratified split distribution:",
        f"Training: {len(X_train)} rows; Malignant={train_class_counts[0]}, Benign={train_class_counts[1]}.",
        f"Test: {len(X_test)} rows; Malignant={test_class_counts[0]}, Benign={test_class_counts[1]}.",
        "\nTop five training-only absolute target correlations:",
        *[f"{name}: {training_correlations[name]:.4f} (absolute {value:.4f})" for name, value in top_correlations.items()],
        "\nObservations:",
        f"1. The dataset is moderately imbalanced toward benign cases ({class_percentages[1]:.2f}% benign versus {class_percentages[0]:.2f}% malignant).",
        f"2. The strongest absolute training-only target correlation is {top_correlations.index[0]} ({training_correlations[top_correlations.index[0]]:.4f}); this is association, not causation or clinical importance.",
    ]
    (RESULTS / "eda_summary.txt").write_text("\n".join(eda_lines), encoding="utf-8")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scorers = {
        "accuracy": "accuracy",
        "malignant_precision": make_scorer(precision_score, pos_label=0, zero_division=0),
        "malignant_recall": make_scorer(recall_score, pos_label=0, zero_division=0),
        "malignant_f1": make_scorer(f1_score, pos_label=0, zero_division=0),
    }
    rows = []
    models = build_models()
    for name, pipeline in models.items():
        # Use one process for compatibility with restricted execution environments.
        scores = cross_validate(pipeline, X_train, y_train, scoring=scorers, cv=cv, n_jobs=1)
        row: dict[str, str | float] = {"model": name}
        for metric in scorers:
            row[f"cv_{metric}_mean"] = float(np.mean(scores[f"test_{metric}"]))
            row[f"cv_{metric}_std"] = float(np.std(scores[f"test_{metric}"], ddof=1))
        rows.append(row)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False, float_format="%.6f")
    save_model_comparison_plot(comparison)

    # Selection rule specified before test evaluation: max malignant recall, then F1, precision, and accuracy.
    candidate_comparison = comparison[comparison["model"] != "Dummy (most frequent)"]
    selected_row = candidate_comparison.sort_values(
        ["cv_malignant_recall_mean", "cv_malignant_f1_mean", "cv_malignant_precision_mean", "cv_accuracy_mean"],
        ascending=False,
    ).iloc[0]
    selected_name = str(selected_row["model"])
    final_model = models[selected_name].fit(X_train, y_train)
    predictions = final_model.predict(X_test)
    probabilities = final_model.predict_proba(X_test)
    probability_columns = {int(class_id): position for position, class_id in enumerate(final_model.classes_)}

    accuracy = accuracy_score(y_test, predictions)
    malignant_precision = precision_score(y_test, predictions, pos_label=0, zero_division=0)
    malignant_recall = recall_score(y_test, predictions, pos_label=0, zero_division=0)
    malignant_f1 = f1_score(y_test, predictions, pos_label=0, zero_division=0)
    report = classification_report(y_test, predictions, labels=[0, 1], target_names=["Malignant (0)", "Benign (1)"], zero_division=0)
    report_dict = classification_report(
        y_test, predictions, labels=[0, 1], target_names=["Malignant (0)", "Benign (1)"], zero_division=0, output_dict=True
    )
    (RESULTS / "classification_report.txt").write_text(report, encoding="utf-8")
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn_malignant, fn_malignant, fp_malignant, tp_benign = cm.ravel()
    # In label order [0,1], these names make the requested clinical counts explicit.
    true_malignant, malignant_predicted_benign = int(cm[0, 0]), int(cm[0, 1])
    benign_predicted_malignant, true_benign = int(cm[1, 0]), int(cm[1, 1])
    total_actual_malignant = true_malignant + malignant_predicted_benign
    benign_total = benign_predicted_malignant + true_benign
    false_positive_rate = benign_predicted_malignant / benign_total if benign_total else 0.0
    false_negative_rate = malignant_predicted_benign / total_actual_malignant if total_actual_malignant else 0.0

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Malignant (0)", "Benign (1)"],
        yticklabels=["Malignant (0)", "Benign (1)"],
        ax=ax,
    )
    ax.set_title(f"Held-Out Test Confusion Matrix: {selected_name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    errors = X_test.loc[predictions != y_test].copy()
    errors.insert(0, "original_dataset_row_index", test_indices.loc[errors.index].to_numpy())
    errors.insert(1, "actual_label", y_test.loc[errors.index].to_numpy())
    errors.insert(2, "predicted_label", predictions[predictions != y_test])
    errors.insert(3, "probability_malignant", probabilities[predictions != y_test, probability_columns[0]])
    errors.insert(4, "probability_benign", probabilities[predictions != y_test, probability_columns[1]])
    errors.to_csv(RESULTS / "error_analysis.csv", index=False, float_format="%.8f")

    metrics = {
        "dataset": {"original_samples": int(len(data)), "features": len(feature_names), "class_counts": {CLASS_NAMES[i].lower(): int(class_counts[i]) for i in class_counts.index}},
        "split": {
            "training_samples": int(len(X_train)), "test_samples": int(len(X_test)), "random_state": RANDOM_STATE, "stratified": True,
            "training_class_counts": {CLASS_NAMES[i].lower(): int(train_class_counts[i]) for i in train_class_counts.index},
            "test_class_counts": {CLASS_NAMES[i].lower(): int(test_class_counts[i]) for i in test_class_counts.index},
        },
        "duplicate_handling": {"exact_duplicate_rows": full_duplicate_count, "identical_feature_rows": feature_duplicate_count, "rows_removed": duplicates_removed},
        "selection_rule": "Among non-baseline models, select highest mean 5-fold training-CV malignant recall; break ties by malignant F1, malignant precision, then accuracy.",
        "selected_model": selected_name,
        "test_metrics": {
            "accuracy": float(accuracy), "malignant_precision": float(malignant_precision), "malignant_recall": float(malignant_recall), "malignant_f1": float(malignant_f1),
            "confusion_matrix_label_order": [0, 1], "confusion_matrix": cm.tolist(),
            "total_actual_malignant": total_actual_malignant, "correctly_identified_malignant": true_malignant,
            "malignant_predicted_benign": malignant_predicted_benign, "benign_predicted_malignant": benign_predicted_malignant,
            "benign_recall_specificity": float(true_benign / benign_total), "false_positive_rate": float(false_positive_rate),
            "false_negative_rate": float(false_negative_rate), "manual_malignant_recall": float(true_malignant / total_actual_malignant),
            "classification_report": report_dict,
        },
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (ROOT / "feature_names.json").write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
    example_features = [float(value) for value in X_train.iloc[0].tolist()]
    (ROOT / "example_input.json").write_text(json.dumps({"features": example_features}, indent=2), encoding="utf-8")
    joblib.dump(final_model, ROOT / "model.joblib")

    print(f"Training completed. Selected model: {selected_name}")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Held-out test accuracy: {accuracy:.4f}; malignant recall: {malignant_recall:.4f}")
    print(f"Artifacts saved under {ROOT}")


if __name__ == "__main__":
    main()
