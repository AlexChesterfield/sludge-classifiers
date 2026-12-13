"""
LLM Sludge Classifier: Metrics Calculation

Calculate classification metrics (MCC, F1, Precision, Recall) for LLM predictions
(Claude Sonnet 4 and GPT-5.2) and compare to the RoBERTa final test results.

By default this reads the published per-complaint predictions included in the
repository (results/process_sludge_predictions.csv and
results/informational_sludge_predictions.csv), so no API calls are needed.
Use --source json to read instead the {model}_{task}_predictions.json files
written by a fresh run of llm_final_evaluation.py.

Usage (from any folder):
    python calculate_metrics.py
    python calculate_metrics.py --model claude
    python calculate_metrics.py --classifier process
    python calculate_metrics.py --source json

Author: Alexandra Chesterfield
Date: 2026-01-28
"""

import pandas as pd
import numpy as np
import json
import argparse
from pathlib import Path
from sklearn.metrics import (
    matthews_corrcoef,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)
from typing import Dict, List, Tuple


# RoBERTa final held-out test set results
# Source: roberta_classifier/results/{process,informational}_sludge_test_results.json
# These are the definitive reported values from the paper (n=146 test set, single evaluation).
ROBERTA_BASELINES = {
    "process": {
        "mcc": 0.7955,
        "f1": 0.8627,
        "precision": 0.8000,
        "recall": 0.9362
    },
    "informational": {
        "mcc": 0.6206,
        "f1": 0.6667,
        "precision": 0.7778,
        "recall": 0.5833
    }
}


def load_ground_truth(project_root: Path, classifier_type: str = "process") -> pd.DataFrame:
    """Load ground truth labels using the correct held-out split for the given classifier type."""
    # Load annotated dataset (includes process_split and informational_split columns)
    data_path = project_root.parent / "data" / "cfpb_sludge_annotated_971.csv"
    df = pd.read_csv(data_path)

    # Rename columns to short names
    df = df.rename(columns={
        "Process sludge (1 or 0)": "process_sludge",
        "Informational (1 or 0)": "informational_sludge"
    })

    # Filter to test set using the split column
    split_col = f"{classifier_type}_split"
    df_test = df[df[split_col] == "test"][["process_sludge", "informational_sludge"]].copy()

    return df_test


def load_published_predictions(project_root: Path, classifier_type: str = "process") -> pd.DataFrame:
    """
    Load the published per-complaint predictions for one task.

    results/{task}_sludge_predictions.csv has one row per held-out test complaint.
    Its first column is the complaint's row number in
    data/cfpb_sludge_annotated_971.csv; the other columns include the true label
    ({task}_sludge) and each model's prediction (claude_pred, gpt52_pred).

    Raises ValueError if the rows or true labels do not match the test set in
    the data file.
    """
    path = project_root / "results" / f"{classifier_type}_sludge_predictions.csv"
    df_pred = pd.read_csv(path, index_col=0)

    df_truth = load_ground_truth(project_root, classifier_type=classifier_type)
    label_col = f"{classifier_type}_sludge"
    same_rows = list(df_pred.index) == list(df_truth.index)
    if not same_rows or not (df_pred[label_col].values == df_truth[label_col].values).all():
        raise ValueError(
            f"{path.name} does not match the {classifier_type} test set in "
            f"data/cfpb_sludge_annotated_971.csv"
        )
    return df_pred


def load_predictions(predictions_file: Path) -> Dict:
    """Load predictions from JSON file."""
    with open(predictions_file) as f:
        data = json.load(f)
    return data


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """
    Calculate classification metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels

    Returns:
        Dictionary of metrics
    """
    # Filter out invalid predictions (-1)
    valid_mask = y_pred != -1
    y_true_valid = y_true[valid_mask]
    y_pred_valid = y_pred[valid_mask]

    # Calculate metrics
    metrics = {
        "n_samples": len(y_true),
        "n_valid_predictions": int(valid_mask.sum()),
        "n_invalid_predictions": int((~valid_mask).sum()),
        "mcc": float(matthews_corrcoef(y_true_valid, y_pred_valid)),
        "f1": float(f1_score(y_true_valid, y_pred_valid)),
        "precision": float(precision_score(y_true_valid, y_pred_valid, zero_division=0)),
        "recall": float(recall_score(y_true_valid, y_pred_valid, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true_valid, y_pred_valid).tolist()
    }

    # Add confusion matrix components
    cm = confusion_matrix(y_true_valid, y_pred_valid)
    metrics["tn"] = int(cm[0, 0])
    metrics["fp"] = int(cm[0, 1])
    metrics["fn"] = int(cm[1, 0])
    metrics["tp"] = int(cm[1, 1])

    return metrics


def compare_to_baseline(llm_metrics: Dict, baseline_metrics: Dict) -> Dict:
    """
    Compare LLM metrics to RoBERTa baseline.

    Args:
        llm_metrics: LLM performance metrics
        baseline_metrics: RoBERTa baseline metrics

    Returns:
        Dictionary of comparisons
    """
    comparison = {
        "mcc_gap": llm_metrics["mcc"] - baseline_metrics["mcc"],
        "f1_gap": llm_metrics["f1"] - baseline_metrics["f1"],
        "precision_gap": llm_metrics["precision"] - baseline_metrics["precision"],
        "recall_gap": llm_metrics["recall"] - baseline_metrics["recall"]
    }

    return comparison


def print_metrics_table(model_name: str,
                       classifier_type: str,
                       metrics: Dict,
                       comparison: Dict):
    """Print formatted metrics table."""
    baseline = ROBERTA_BASELINES[classifier_type]

    print(f"\n{'=' * 80}")
    print(f"{model_name.upper()} - {classifier_type.capitalize()} Sludge Classifier")
    print(f"{'=' * 80}")

    print(f"\nSample Info:")
    print(f"  Total samples:     {metrics['n_samples']}")
    print(f"  Valid predictions: {metrics['n_valid_predictions']}")
    print(f"  Invalid:           {metrics['n_invalid_predictions']}")

    print(f"\nPerformance Metrics:")
    print(f"  {'Metric':<12} {'LLM':<10} {'RoBERTa':<10} {'Gap':<10}")
    print(f"  {'-'*42}")
    print(f"  {'MCC':<12} {metrics['mcc']:>9.4f} {baseline['mcc']:>9.4f} {comparison['mcc_gap']:>+9.4f}")
    print(f"  {'F1':<12} {metrics['f1']:>9.4f} {baseline['f1']:>9.4f} {comparison['f1_gap']:>+9.4f}")
    print(f"  {'Precision':<12} {metrics['precision']:>9.4f} {baseline['precision']:>9.4f} {comparison['precision_gap']:>+9.4f}")
    print(f"  {'Recall':<12} {metrics['recall']:>9.4f} {baseline['recall']:>9.4f} {comparison['recall_gap']:>+9.4f}")

    print(f"\nConfusion Matrix:")
    print(f"             Predicted")
    print(f"              0     1")
    print(f"  Actual  0  {metrics['tn']:3d}  {metrics['fp']:3d}")
    print(f"          1  {metrics['fn']:3d}  {metrics['tp']:3d}")

    # Performance assessment
    print(f"\nPerformance Assessment:")
    if abs(comparison['mcc_gap']) <= 0.05:
        print(f"  ✓ EXCELLENT - Within 0.05 MCC of RoBERTa (competitive performance)")
    elif abs(comparison['mcc_gap']) <= 0.10:
        print(f"  ✓ GOOD - Within 0.10 MCC of RoBERTa (reasonable performance)")
    else:
        if comparison['mcc_gap'] > 0:
            print(f"  ✓✓ OUTSTANDING - Exceeds RoBERTa by {comparison['mcc_gap']:.4f} MCC")
        else:
            print(f"  ⚠ FAIR - Lags RoBERTa by {abs(comparison['mcc_gap']):.4f} MCC")


def main():
    parser = argparse.ArgumentParser(description="Calculate metrics for LLM predictions")
    parser.add_argument("--model", choices=["claude", "gpt52", "both"], default="both",
                       help="Which model's predictions to evaluate (claude=Claude Sonnet 4, gpt52=GPT-5.2)")
    parser.add_argument("--classifier", choices=["process", "informational", "both"], default="both",
                       help="Which classifier to evaluate")
    parser.add_argument("--source", choices=["csv", "json"], default="csv",
                       help="csv (default): the published predictions in results/*_sludge_predictions.csv; "
                            "json: files written by a fresh run of llm_final_evaluation.py")

    args = parser.parse_args()

    # Setup paths
    project_root = Path(__file__).parent.resolve()
    results_dir = project_root / "results"

    print("=" * 80)
    print("LLM SLUDGE CLASSIFIER - METRICS CALCULATION")
    print("=" * 80)

    # Determine which evaluations to run
    models = ["claude", "gpt52"] if args.model == "both" else [args.model]
    classifiers = ["process", "informational"] if args.classifier == "both" else [args.classifier]

    # Store all results
    all_results = {}

    # Calculate metrics for each combination
    for model_name in models:
        all_results[model_name] = {}

        for classifier_type in classifiers:
            if args.source == "csv":
                # Published predictions (true labels checked against the data file)
                df_pred = load_published_predictions(project_root, classifier_type=classifier_type)
                y_true = df_pred[f"{classifier_type}_sludge"].values
                y_pred = df_pred[f"{model_name}_pred"].values
            else:
                # Load the correct ground truth for this classifier type
                df_ground_truth = load_ground_truth(project_root, classifier_type=classifier_type)
                # Load predictions from a fresh run of llm_final_evaluation.py
                predictions_file = results_dir / f"{model_name}_{classifier_type}_predictions.json"

                if not predictions_file.exists():
                    print(f"\n⚠ Warning: Predictions file not found: {predictions_file}")
                    continue

                predictions_data = load_predictions(predictions_file)

                # Extract predictions and match with ground truth
                y_true = df_ground_truth[f"{classifier_type}_sludge"].values
                y_pred = np.array([p["prediction"] for p in predictions_data["predictions"]])

            # Calculate metrics
            metrics = calculate_metrics(y_true, y_pred)

            # Compare to baseline
            comparison = compare_to_baseline(metrics, ROBERTA_BASELINES[classifier_type])

            # Print results
            print_metrics_table(model_name, classifier_type, metrics, comparison)

            # Store results
            all_results[model_name][classifier_type] = {
                "metrics": metrics,
                "comparison": comparison,
                "baseline": ROBERTA_BASELINES[classifier_type]
            }

    # Save all results
    output_file = results_dir / "metrics_summary.json"
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'=' * 80}")
    print("METRICS CALCULATION COMPLETE")
    print(f"{'=' * 80}")
    print(f"\n✓ Results saved to: {output_file}")
    print(f"\nNext step: Run calculate_irr.py to compute inter-rater reliability")


if __name__ == "__main__":
    main()
