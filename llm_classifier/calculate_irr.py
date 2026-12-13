"""
LLM Sludge Classifier: Inter-Rater Reliability Analysis

Calculate inter-rater reliability between Claude Sonnet 4 and GPT-5.2 predictions.
Both Cohen's kappa (κ) and Krippendorff's alpha (α) are reported. For binary data
with two raters these statistics are numerically very close; both are included because
the paper reports α (consistent with its use for human IRR) while κ is the more
common choice in classification literature.

By default this reads the published per-complaint predictions included in the
repository (results/process_sludge_predictions.csv and
results/informational_sludge_predictions.csv), so no API calls are needed.
Use --source json to read instead the {model}_{task}_predictions.json files
written by a fresh run of llm_final_evaluation.py.

Usage (from any folder):
    python calculate_irr.py
    python calculate_irr.py --classifier process
    python calculate_irr.py --source json

Author: Alexandra Chesterfield
Date: 2026-01-28
"""

import pandas as pd
import numpy as np
import json
import argparse
from pathlib import Path
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from typing import Dict, List, Tuple

from calculate_metrics import load_published_predictions


# ---------------------------------------------------------------------------
# Reliability statistics
# ---------------------------------------------------------------------------

def krippendorff_alpha_nominal(rater1: np.ndarray, rater2: np.ndarray) -> float:
    """
    Compute Krippendorff's alpha for nominal data with exactly 2 raters.

    Uses the standard nominal metric d(v, w) = 0 if v == w, else 1.
    For binary outcomes with 2 raters, this gives values very close to
    Cohen's kappa, but is reported for consistency with the paper's use of
    Krippendorff's alpha for human inter-rater reliability.

    Args:
        rater1: Array of ratings from rater 1 (integers 0/1)
        rater2: Array of ratings from rater 2 (integers 0/1)

    Returns:
        Krippendorff's alpha (float). Returns 1.0 if perfect agreement,
        np.nan if expected disagreement is 0 (all ratings identical).
    """
    N = len(rater1)
    if N == 0:
        return np.nan

    # Observed disagreement (each item has 2 ratings, m_i=2, so divisor=1)
    n_disagree = int((rater1 != rater2).sum())
    D_o = n_disagree / N

    if D_o == 0.0:
        return 1.0  # Perfect agreement

    # Expected disagreement
    # Pool all codings; for 2 raters: total votes = 2N
    all_values = np.concatenate([rater1, rater2])
    n_total = len(all_values)  # 2N

    unique_vals = np.unique(all_values)
    n_v = {int(v): int((all_values == v).sum()) for v in unique_vals}

    # D_e = sum_{v != w} n_v * n_w / (n_total * (n_total - 1))
    D_e = 0.0
    for v in unique_vals:
        for w in unique_vals:
            if v != w:
                D_e += n_v[int(v)] * n_v[int(w)]
    D_e /= n_total * (n_total - 1)

    if D_e == 0.0:
        return np.nan  # All ratings identical — alpha undefined

    return float(1.0 - D_o / D_e)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_predictions(predictions_file: Path) -> np.ndarray:
    """Load predictions from JSON file."""
    with open(predictions_file) as f:
        data = json.load(f)
    predictions = np.array([p["prediction"] for p in data["predictions"]])
    return predictions


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def calculate_irr(claude_predictions: np.ndarray,
                  gpt52_predictions: np.ndarray) -> Dict:
    """
    Calculate inter-rater reliability metrics between Claude Sonnet 4 and GPT-5.2.

    Args:
        claude_predictions: Claude Sonnet 4 predictions
        gpt52_predictions:  GPT-5.2 predictions

    Returns:
        Dictionary of IRR metrics including both Cohen's kappa and Krippendorff's alpha.
    """
    # Filter out cases where either model gave invalid prediction (-1)
    valid_mask = (claude_predictions != -1) & (gpt52_predictions != -1)
    claude_valid = claude_predictions[valid_mask]
    gpt52_valid = gpt52_predictions[valid_mask]

    n_total = len(claude_predictions)
    n_valid = int(valid_mask.sum())
    n_invalid = n_total - n_valid

    # Percent agreement
    agreement = int((claude_valid == gpt52_valid).sum())
    percent_agreement = agreement / n_valid if n_valid > 0 else 0.0

    # Cohen's kappa
    kappa = cohen_kappa_score(claude_valid, gpt52_valid) if n_valid > 0 else np.nan

    # Krippendorff's alpha (nominal)
    alpha = krippendorff_alpha_nominal(claude_valid, gpt52_valid) if n_valid > 0 else np.nan

    # Confusion matrix (Claude rows, GPT-5.2 columns)
    cm = confusion_matrix(claude_valid, gpt52_valid, labels=[0, 1])

    # Disagreement breakdown
    claude_1_gpt_0 = int(((claude_valid == 1) & (gpt52_valid == 0)).sum())
    claude_0_gpt_1 = int(((claude_valid == 0) & (gpt52_valid == 1)).sum())

    metrics = {
        "n_total_samples": int(n_total),
        "n_valid_pairs": n_valid,
        "n_invalid_pairs": int(n_invalid),
        "percent_agreement": float(percent_agreement),
        "cohen_kappa": float(kappa),
        "krippendorff_alpha": float(alpha) if not np.isnan(alpha) else None,
        "n_agreements": agreement,
        "n_disagreements": int(n_valid - agreement),
        "claude_1_gpt52_0": claude_1_gpt_0,
        "claude_0_gpt52_1": claude_0_gpt_1,
        "confusion_matrix": cm.tolist()
    }

    return metrics


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def interpret_reliability(value: float, statistic: str = "κ") -> str:
    """Interpret a reliability coefficient using standard guidelines."""
    if np.isnan(value):
        return "N/A"
    elif value < 0:
        return f"Poor (worse than chance) [{statistic}]"
    elif value < 0.20:
        return f"Slight agreement [{statistic}]"
    elif value < 0.40:
        return f"Fair agreement [{statistic}]"
    elif value < 0.60:
        return f"Moderate agreement [{statistic}]"
    elif value < 0.80:
        return f"Substantial agreement [{statistic}]"
    else:
        return f"Almost perfect agreement [{statistic}]"


def print_irr_table(classifier_type: str, metrics: Dict):
    """Print formatted IRR results."""
    print(f"\n{'=' * 80}")
    print(f"INTER-RATER RELIABILITY: {classifier_type.capitalize()} Sludge Classifier")
    print(f"Claude Sonnet 4 vs GPT-5.2")
    print(f"{'=' * 80}")

    print(f"\nSample Info:")
    print(f"  Total samples:       {metrics['n_total_samples']}")
    print(f"  Valid pairs:         {metrics['n_valid_pairs']}")
    print(f"  Invalid pairs:       {metrics['n_invalid_pairs']}")

    print(f"\nAgreement Metrics:")
    print(f"  Percent Agreement:   {metrics['percent_agreement']:.1%}")
    print(f"  Cohen's kappa (κ):   {metrics['cohen_kappa']:.4f}")
    print(f"  Interpretation:      {interpret_reliability(metrics['cohen_kappa'], 'κ')}")
    alpha = metrics.get('krippendorff_alpha')
    if alpha is not None:
        print(f"  Krippendorff's α:   {alpha:.4f}")
        print(f"  Interpretation:      {interpret_reliability(alpha, 'α')}")
    else:
        print(f"  Krippendorff's α:   N/A (undefined when all ratings identical)")

    print(f"\nNote: For binary data with 2 raters, κ and α are numerically very close.")
    print(f"      The paper reports α for LLM IRR, consistent with human IRR reporting.")

    print(f"\nAgreement Breakdown:")
    print(f"  Agreements:          {metrics['n_agreements']} ({metrics['n_agreements']/metrics['n_valid_pairs']:.1%})")
    print(f"  Disagreements:       {metrics['n_disagreements']} ({metrics['n_disagreements']/metrics['n_valid_pairs']:.1%})")

    print(f"\nDisagreement Patterns:")
    print(f"  Claude=1, GPT-5.2=0: {metrics['claude_1_gpt52_0']}")
    print(f"  Claude=0, GPT-5.2=1: {metrics['claude_0_gpt52_1']}")

    print(f"\nConfusion Matrix (Claude Sonnet 4 vs GPT-5.2):")
    print(f"                       GPT-5.2")
    print(f"                       0     1")
    cm = metrics['confusion_matrix']
    print(f"  Claude Sonnet 4    0  {cm[0][0]:3d}  {cm[0][1]:3d}")
    print(f"                     1  {cm[1][0]:3d}  {cm[1][1]:3d}")

    kappa = metrics['cohen_kappa']
    print(f"\nOverall Reliability Assessment (κ={kappa:.3f}):")
    if kappa >= 0.80:
        print(f"  ✓✓ EXCELLENT - Almost perfect agreement")
    elif kappa >= 0.60:
        print(f"  ✓ GOOD - Substantial agreement")
    elif kappa >= 0.40:
        print(f"  ~ MODERATE - Fair to moderate agreement")
    else:
        print(f"  ⚠ CONCERNING - Low agreement. Investigate disagreements.")


def analyze_disagreements(claude_pred: np.ndarray,
                          gpt52_pred: np.ndarray,
                          ground_truth: np.ndarray,
                          classifier_type: str) -> Dict:
    """
    Analyse disagreement patterns to understand which model is more accurate.

    Args:
        claude_pred:    Claude Sonnet 4 predictions
        gpt52_pred:     GPT-5.2 predictions
        ground_truth:   True labels
        classifier_type: Type of classifier

    Returns:
        Dictionary of disagreement analysis
    """
    valid_mask = (claude_pred != -1) & (gpt52_pred != -1)
    disagreement_mask = valid_mask & (claude_pred != gpt52_pred)

    n_disagreements = int(disagreement_mask.sum())
    if n_disagreements == 0:
        return {"n_disagreements": 0, "note": "No disagreements found"}

    disagreement_indices = np.where(disagreement_mask)[0]

    claude_correct = 0
    gpt52_correct = 0
    both_wrong = 0

    for idx in disagreement_indices:
        truth = ground_truth[idx]
        if claude_pred[idx] == truth:
            claude_correct += 1
        elif gpt52_pred[idx] == truth:
            gpt52_correct += 1
        else:
            both_wrong += 1

    return {
        "n_disagreements": n_disagreements,
        "claude_correct": claude_correct,
        "gpt52_correct": gpt52_correct,
        "both_wrong": both_wrong,
        "claude_correct_pct": float(claude_correct / n_disagreements),
        "gpt52_correct_pct": float(gpt52_correct / n_disagreements)
    }


def print_disagreement_analysis(classifier_type: str, analysis: Dict):
    """Print disagreement analysis results."""
    print(f"\n{'=' * 80}")
    print(f"DISAGREEMENT ANALYSIS: {classifier_type.capitalize()} Sludge")
    print(f"{'=' * 80}")

    if analysis["n_disagreements"] == 0:
        print(f"\nNo disagreements found — perfect agreement!")
        return

    print(f"\nWhen Claude Sonnet 4 and GPT-5.2 disagree (n={analysis['n_disagreements']}):")
    print(f"  Claude was correct:    {analysis['claude_correct']} ({analysis['claude_correct_pct']:.1%})")
    print(f"  GPT-5.2 was correct:   {analysis['gpt52_correct']} ({analysis['gpt52_correct_pct']:.1%})")
    print(f"  Both were wrong:       {analysis['both_wrong']}")

    if analysis['claude_correct'] > analysis['gpt52_correct']:
        print(f"\n  → Claude Sonnet 4 appears more accurate on disputed cases")
    elif analysis['gpt52_correct'] > analysis['claude_correct']:
        print(f"\n  → GPT-5.2 appears more accurate on disputed cases")
    else:
        print(f"\n  → Models equally accurate on disputed cases")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Calculate inter-rater reliability between Claude Sonnet 4 and GPT-5.2"
    )
    parser.add_argument("--classifier", choices=["process", "informational", "both"],
                        default="both", help="Which classifier to analyse")
    parser.add_argument("--source", choices=["csv", "json"], default="csv",
                        help="csv (default): the published predictions in results/*_sludge_predictions.csv; "
                             "json: files written by a fresh run of llm_final_evaluation.py")
    args = parser.parse_args()

    project_root = Path(__file__).parent.resolve()
    results_dir = project_root / "results"

    print("=" * 80)
    print("LLM SLUDGE CLASSIFIER — INTER-RATER RELIABILITY ANALYSIS")
    print("Claude Sonnet 4 vs GPT-5.2")
    print("=" * 80)

    classifiers = (["process", "informational"]
                   if args.classifier == "both" else [args.classifier])

    data_path = project_root.parent / "data" / "cfpb_sludge_annotated_971.csv"
    df_full = pd.read_csv(data_path)
    df_full = df_full.rename(columns={
        "Process sludge (1 or 0)": "process_sludge",
        "Informational (1 or 0)": "informational_sludge"
    })

    all_results = {}

    for classifier_type in classifiers:
        if args.source == "csv":
            # Published predictions (true labels checked against the data file)
            df_pred = load_published_predictions(project_root, classifier_type=classifier_type)
            claude_pred   = df_pred["claude_pred"].values
            gpt52_pred    = df_pred["gpt52_pred"].values
            ground_truth  = df_pred[f"{classifier_type}_sludge"].values
        else:
            split_col = f"{classifier_type}_split"
            df_test = df_full[df_full[split_col] == "test"].copy()

            claude_file = results_dir / f"claude_{classifier_type}_predictions.json"
            gpt52_file  = results_dir / f"gpt52_{classifier_type}_predictions.json"

            if not claude_file.exists() or not gpt52_file.exists():
                print(f"\n⚠ Warning: Predictions not found for {classifier_type}. "
                      f"Run llm_final_evaluation.py first.")
                continue

            claude_pred   = load_predictions(claude_file)
            gpt52_pred    = load_predictions(gpt52_file)
            ground_truth  = df_test[f"{classifier_type}_sludge"].values

        irr_metrics = calculate_irr(claude_pred, gpt52_pred)
        print_irr_table(classifier_type, irr_metrics)

        disagreement_analysis = analyze_disagreements(
            claude_pred, gpt52_pred, ground_truth, classifier_type
        )
        print_disagreement_analysis(classifier_type, disagreement_analysis)

        all_results[classifier_type] = {
            "irr_metrics": irr_metrics,
            "disagreement_analysis": disagreement_analysis
        }

    output_file = results_dir / "irr_analysis.json"
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'=' * 80}")
    print("IRR ANALYSIS COMPLETE")
    print(f"{'=' * 80}")
    print(f"\n✓ Results saved to: {output_file}")


if __name__ == "__main__":
    main()
