"""
compute_bootstrap_ci.py
=======================
Computes 95% stratified percentile bootstrap confidence intervals for the
RoBERTa-base SML classifiers (Informational Sludge and Process Sludge).

Reads confusion matrices from:
    results/process_sludge_test_results.json
    results/informational_sludge_test_results.json

Writes:
    results/bootstrap_confidence_intervals.json
    results/CONFIDENCE_INTERVALS_REPORT.md

Bootstrap method: stratified percentile bootstrap, 1000 iterations, seed 42, 95% CI.
Reconstructs y_true/y_pred arrays from confusion matrix values (TP/TN/FP/FN),
then resamples within each class stratum to preserve class proportions.

Dependencies: numpy only (no sklearn/torch needed).

Run order:
    1. This script  (generates RoBERTa CIs)
    2. ../llm_classifier/compute_bootstrap_ci.py
       (reads RoBERTa CIs from this script's output for comparison tables)
"""

import json
import numpy as np
from pathlib import Path
from datetime import datetime

SCRIPT_DIR = Path(__file__).parent
RESULTS = SCRIPT_DIR / "results"
N_BOOTSTRAP = 1000
CI_LEVEL = 0.95
SEED = 42


# ── Metric computation (numpy only) ──────────────────────────────────────────

def _counts(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, tn, fp, fn


def mcc(y_true, y_pred):
    tp, tn, fp, fn = _counts(y_true, y_pred)
    denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return (tp * tn - fp * fn) / denom if denom > 0 else 0.0


def f1(y_true, y_pred):
    tp, _, fp, fn = _counts(y_true, y_pred)
    denom = 2 * tp + fp + fn
    return (2 * tp) / denom if denom > 0 else 0.0


def precision(y_true, y_pred):
    tp, _, fp, _ = _counts(y_true, y_pred)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall(y_true, y_pred):
    tp, _, _, fn = _counts(y_true, y_pred)
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def accuracy(y_true, y_pred):
    return float((y_true == y_pred).sum()) / len(y_true)


METRICS = {"mcc": mcc, "f1": f1, "precision": precision, "recall": recall, "accuracy": accuracy}


def compute_all_metrics(y_true, y_pred):
    return {name: fn(y_true, y_pred) for name, fn in METRICS.items()}


# ── Data reconstruction ───────────────────────────────────────────────────────

def reconstruct_predictions(tp, tn, fp, fn):
    """Reconstruct y_true and y_pred arrays from confusion matrix values."""
    y_true = np.array([1] * tp + [1] * fn + [0] * tn + [0] * fp)
    y_pred = np.array([1] * tp + [0] * fn + [0] * tn + [1] * fp)
    return y_true, y_pred


# ── Bootstrap ─────────────────────────────────────────────────────────────────

def stratified_bootstrap_ci(y_true, y_pred, n_iterations=N_BOOTSTRAP, seed=SEED, ci_level=CI_LEVEL):
    """Stratified percentile bootstrap CI.

    Resamples separately within positive and negative classes to preserve
    class proportions in each bootstrap sample.
    """
    rng = np.random.default_rng(seed)
    alpha = 1 - ci_level

    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    bootstrap_values = {m: [] for m in METRICS}

    for _ in range(n_iterations):
        pos_sample = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        neg_sample = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([pos_sample, neg_sample])
        m = compute_all_metrics(y_true[idx], y_pred[idx])
        for key in bootstrap_values:
            bootstrap_values[key].append(m[key])

    point_estimates = compute_all_metrics(y_true, y_pred)
    results = {}
    for metric_name, values in bootstrap_values.items():
        arr = np.array(values)
        lower = float(np.percentile(arr, 100 * alpha / 2))
        upper = float(np.percentile(arr, 100 * (1 - alpha / 2)))
        results[metric_name] = {
            "point_estimate": round(point_estimates[metric_name], 4),
            "ci_lower": round(lower, 4),
            "ci_upper": round(upper, 4),
            "ci_width": round(upper - lower, 4),
        }
    return results


# ── Verification ──────────────────────────────────────────────────────────────

def verify_roberta(y_true, y_pred, label, expected_mcc_val):
    computed = mcc(y_true, y_pred)
    match = abs(computed - expected_mcc_val) < 0.001
    status = "OK" if match else "MISMATCH — check confusion matrix values"
    print(f"  [{status}] {label}: computed MCC={computed:.4f}, expected={expected_mcc_val:.4f}")
    if not match:
        raise ValueError(f"MCC mismatch for {label}. Check confusion matrix values in JSON.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    with open(RESULTS / "informational_sludge_test_results.json") as f:
        info_data = json.load(f)
    with open(RESULTS / "process_sludge_test_results.json") as f:
        proc_data = json.load(f)

    info_cm = info_data["confusion_matrix"]
    proc_cm = proc_data["confusion_matrix"]

    yt_info, yp_info = reconstruct_predictions(
        info_cm["tp"], info_cm["tn"], info_cm["fp"], info_cm["fn"]
    )
    yt_proc, yp_proc = reconstruct_predictions(
        proc_cm["tp"], proc_cm["tn"], proc_cm["fp"], proc_cm["fn"]
    )

    print("Verifying reconstructed predictions match stored results...")
    verify_roberta(yt_info, yp_info, "RoBERTa Informational",
                   info_data["test_metrics"]["mcc"])
    verify_roberta(yt_proc, yp_proc, "RoBERTa Process",
                   proc_data["test_metrics"]["mcc"])

    print("\nComputing bootstrap CIs for RoBERTa Informational Sludge...")
    info_ci = stratified_bootstrap_ci(yt_info, yp_info)

    print("Computing bootstrap CIs for RoBERTa Process Sludge...")
    proc_ci = stratified_bootstrap_ci(yt_proc, yp_proc)

    output = {
        "roberta_informational": info_ci,
        "roberta_process": proc_ci,
        "metadata": {
            "n_bootstrap_iterations": N_BOOTSTRAP,
            "method": "stratified_percentile",
            "ci_level": CI_LEVEL,
            "random_seed": SEED,
            "n_samples_info": int(info_data["data"]["test_size"]),
            "n_positive_info": int(info_data["data"]["test_positive"]),
            "n_samples_proc": int(proc_data["data"]["test_size"]),
            "n_positive_proc": int(proc_data["data"]["test_positive"]),
            "model": "roberta-base",
            "script": "compute_bootstrap_ci.py",
            "generated": datetime.now().isoformat(),
        },
    }

    out_path = RESULTS / "bootstrap_confidence_intervals.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved: {out_path}")

    write_markdown_report(output)
    print("Done. Run ../llm_classifier/compute_bootstrap_ci.py next for LLM CIs and comparison tables.")


def write_markdown_report(ci_data):
    meta = ci_data["metadata"]
    info = ci_data["roberta_informational"]
    proc = ci_data["roberta_process"]

    def row(label, d):
        return (
            f"| {label:<9} "
            f"| {d['point_estimate']:.4f}           "
            f"| {d['ci_lower']:.4f}        "
            f"| {d['ci_upper']:.4f}        "
            f"| {d['ci_width']:.4f}    |"
        )

    report = f"""\
# Bootstrap Confidence Intervals — RoBERTa SML Classifiers

Generated: {meta['generated'][:10]}
Method: Stratified percentile bootstrap, {meta['n_bootstrap_iterations']} iterations,
        {int(meta['ci_level'] * 100)}% CI, seed {meta['random_seed']}
Script: `compute_bootstrap_ci.py`

---

## Informational Sludge  (n={meta['n_samples_info']}, n_positive={meta['n_positive_info']})

> **Note:** With only **{meta['n_positive_info']} positive cases**, CIs are wide.
> Compare with LLM classifier CIs before drawing conclusions about model differences.

| Metric    | Point Estimate | 95% CI Lower | 95% CI Upper | CI Width |
|-----------|---------------|-------------|-------------|---------|
{row("MCC", info["mcc"])}
{row("F1", info["f1"])}
{row("Precision", info["precision"])}
{row("Recall", info["recall"])}
{row("Accuracy", info["accuracy"])}

---

## Process Sludge  (n={meta['n_samples_proc']}, n_positive={meta['n_positive_proc']})

| Metric    | Point Estimate | 95% CI Lower | 95% CI Upper | CI Width |
|-----------|---------------|-------------|-------------|---------|
{row("MCC", proc["mcc"])}
{row("F1", proc["f1"])}
{row("Precision", proc["precision"])}
{row("Recall", proc["recall"])}
{row("Accuracy", proc["accuracy"])}

---

## Cross-reference

For LLM classifier (Claude Sonnet 4.5 / GPT-5.2) CIs and head-to-head comparison tables, see:

- `../llm_classifier/compute_bootstrap_ci.py`  (script)
- `../llm_classifier/results/bootstrap_confidence_intervals.json`
- `../llm_classifier/results/CONFIDENCE_INTERVALS_REPORT.md`
"""

    out_path = RESULTS / "CONFIDENCE_INTERVALS_REPORT.md"
    with open(out_path, "w") as f:
        f.write(report)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
