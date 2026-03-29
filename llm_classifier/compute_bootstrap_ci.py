"""
compute_bootstrap_ci.py
=======================
Computes 95% stratified percentile bootstrap confidence intervals for the
zero-shot LLM classifiers (Claude Sonnet 4.5 and GPT-5.2) on both sludge tasks.

Also produces a head-to-head comparison table against the RoBERTa baseline by
reading RoBERTa CIs from ../roberta_classifier/results/bootstrap_confidence_intervals.json.

Reads predictions from:
    results/informational_sludge_predictions.csv
    results/process_sludge_predictions.csv

Writes:
    results/bootstrap_confidence_intervals.json
    results/CONFIDENCE_INTERVALS_REPORT.md

Bootstrap method: stratified percentile bootstrap, 1000 iterations, seed 42, 95% CI.
Uses CORRECTED predictions (informational task re-run on correct test IDs, February 2026).
See results/final/CORRECTED_final_metrics.json for correction details.

Dependencies: numpy, csv (stdlib) — no sklearn/torch needed.

Run order:
    1. ../roberta_classifier/compute_bootstrap_ci.py  (generates RoBERTa CIs)
    2. This script  (LLM CIs + combined comparison tables)
"""

import csv
import json
import numpy as np
from pathlib import Path
from datetime import datetime

SCRIPT_DIR = Path(__file__).parent
RESULTS = SCRIPT_DIR / "results"
SML_CI_PATH = SCRIPT_DIR.parent / "roberta_classifier" / "results" / "bootstrap_confidence_intervals.json"
CORRECTED_METRICS_PATH = RESULTS / "llm_final_metrics.json"

N_BOOTSTRAP = 1000
CI_LEVEL = 0.95
SEED = 42


# ── Metric computation (numpy only, no sklearn) ───────────────────────────────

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


# ── CSV loading (stdlib csv, no pandas needed) ────────────────────────────────

def load_csv_columns(path, *col_names):
    """Return {col_name: np.array} for requested columns from a CSV."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = {c: [] for c in col_names}
        for row in reader:
            for c in col_names:
                cols[c].append(int(row[c]))
    return {c: np.array(v) for c, v in cols.items()}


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

def verify_predictions(y_true, y_pred, label, expected_mcc_val, tolerance=0.001):
    """Verify predictions match CORRECTED_final_metrics.json (catches stale CSV issues)."""
    computed = mcc(y_true, y_pred)
    match = abs(computed - expected_mcc_val) < tolerance
    status = "OK" if match else "MISMATCH"
    print(f"  [{status}] {label}: computed MCC={computed:.4f}, expected={expected_mcc_val:.4f}")
    if not match:
        raise ValueError(
            f"MCC mismatch for {label}. "
            f"Expected {expected_mcc_val:.4f} (from CORRECTED_final_metrics.json) "
            f"but got {computed:.4f}. "
            f"Check that the prediction CSV uses CORRECTED predictions."
        )


def ci_overlap(ci1, ci2):
    """Return True if two CIs overlap."""
    return not (ci1["ci_upper"] < ci2["ci_lower"] or ci2["ci_upper"] < ci1["ci_lower"])


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Load prediction CSVs
    print("Loading prediction CSVs...")
    info_cols = load_csv_columns(
        RESULTS / "informational_sludge_predictions.csv",
        "informational_sludge", "claude_pred", "gpt52_pred"
    )
    proc_cols = load_csv_columns(
        RESULTS / "process_sludge_predictions.csv",
        "process_sludge", "claude_pred", "gpt52_pred"
    )

    yt_info       = info_cols["informational_sludge"]
    yp_claude_info = info_cols["claude_pred"]
    yp_gpt_info    = info_cols["gpt52_pred"]

    yt_proc        = proc_cols["process_sludge"]
    yp_claude_proc = proc_cols["claude_pred"]
    yp_gpt_proc    = proc_cols["gpt52_pred"]

    # Verify against CORRECTED_final_metrics.json
    print("Verifying predictions match CORRECTED_final_metrics.json...")
    with open(CORRECTED_METRICS_PATH) as f:
        corrected = json.load(f)

    verify_predictions(yt_info, yp_claude_info, "Claude informational",
                       corrected["informational_sludge"]["claude"]["mcc"])
    verify_predictions(yt_info, yp_gpt_info, "GPT-5.2 informational",
                       corrected["informational_sludge"]["gpt52"]["mcc"])
    verify_predictions(yt_proc, yp_claude_proc, "Claude process",
                       corrected["process_sludge"]["claude"]["mcc"])
    verify_predictions(yt_proc, yp_gpt_proc, "GPT-5.2 process",
                       corrected["process_sludge"]["gpt52"]["mcc"])

    # Compute bootstrap CIs
    print("\nComputing bootstrap CIs...")
    tasks = [
        ("claude_informational",  yt_info, yp_claude_info),
        ("gpt52_informational",   yt_info, yp_gpt_info),
        ("claude_process",        yt_proc, yp_claude_proc),
        ("gpt52_process",         yt_proc, yp_gpt_proc),
    ]
    llm_ci = {}
    for label, yt, yp in tasks:
        print(f"  {label}...")
        llm_ci[label] = stratified_bootstrap_ci(yt, yp)

    # Save JSON
    output = {
        **llm_ci,
        "metadata": {
            "n_bootstrap_iterations": N_BOOTSTRAP,
            "method": "stratified_percentile",
            "ci_level": CI_LEVEL,
            "random_seed": SEED,
            "n_samples_info":  int(len(yt_info)),
            "n_positive_info": int(yt_info.sum()),
            "n_samples_proc":  int(len(yt_proc)),
            "n_positive_proc": int(yt_proc.sum()),
            "models": corrected.get("models", {}),
            "data_source": (
                "CORRECTED predictions — informational task re-run on correct test IDs "
                "(February 2026). See CORRECTED_final_metrics.json for details."
            ),
            "script": "compute_bootstrap_ci.py",
            "generated": datetime.now().isoformat(),
        },
    }

    out_path = RESULTS / "bootstrap_confidence_intervals.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved: {out_path}")

    # Load RoBERTa CIs for comparison tables
    roberta_ci = None
    if SML_CI_PATH.exists():
        with open(SML_CI_PATH) as f:
            roberta_ci = json.load(f)
        print(f"Loaded RoBERTa CIs from: {SML_CI_PATH.name}")
    else:
        print(
            f"WARNING: RoBERTa CI file not found at:\n  {SML_CI_PATH}\n"
            "Run ../roberta_classifier/compute_bootstrap_ci.py first for full comparison tables."
        )

    write_markdown_report(output, roberta_ci)
    print("Done.")


# ── Markdown report ───────────────────────────────────────────────────────────

def write_markdown_report(llm_output, roberta_ci):
    meta = llm_output["metadata"]
    ci   = llm_output

    def fmt(ci_dict, metric):
        """Format as: 0.620 [0.418, 0.793]"""
        c = ci_dict[metric]
        return f"{c['point_estimate']:.3f} [{c['ci_lower']:.3f}, {c['ci_upper']:.3f}]"

    rob_info = roberta_ci.get("roberta_informational") if roberta_ci else None
    rob_proc = roberta_ci.get("roberta_process")       if roberta_ci else None

    na_msg = "N/A — run SML Classifier_v2/compute_bootstrap_ci.py first"
    rob_info_mcc_str = fmt(rob_info, "mcc") if rob_info else na_msg
    rob_proc_mcc_str = fmt(rob_proc, "mcc") if rob_proc else na_msg

    def overlap_label(c1, c2):
        if c1 is None or c2 is None:
            return "N/A"
        return (
            "**YES** — CIs overlap; difference is within chance"
            if ci_overlap(c1["mcc"], c2["mcc"])
            else "NO — CIs do not overlap"
        )

    ov_rob_gpt_info = overlap_label(rob_info, ci["gpt52_informational"])
    ov_rob_cla_info = overlap_label(rob_info, ci["claude_informational"])
    ov_gpt_cla_info = overlap_label(ci["gpt52_informational"], ci["claude_informational"])

    ov_rob_gpt_proc = overlap_label(rob_proc, ci["gpt52_process"])
    ov_rob_cla_proc = overlap_label(rob_proc, ci["claude_process"])
    ov_gpt_cla_proc = overlap_label(ci["gpt52_process"], ci["claude_process"])

    # Values for suggested phrasing — informational
    r_pe = rob_info["mcc"]["point_estimate"] if rob_info else 0
    r_lo = rob_info["mcc"]["ci_lower"]       if rob_info else 0
    r_hi = rob_info["mcc"]["ci_upper"]       if rob_info else 0
    g_pe = ci["gpt52_informational"]["mcc"]["point_estimate"]
    g_lo = ci["gpt52_informational"]["mcc"]["ci_lower"]
    g_hi = ci["gpt52_informational"]["mcc"]["ci_upper"]
    c_pe = ci["claude_informational"]["mcc"]["point_estimate"]
    c_lo = ci["claude_informational"]["mcc"]["ci_lower"]
    c_hi = ci["claude_informational"]["mcc"]["ci_upper"]
    n_pos = meta["n_positive_info"]
    n_tot = meta["n_samples_info"]

    # Values for suggested phrasing — process
    rp_pe = rob_proc["mcc"]["point_estimate"] if rob_proc else 0
    rp_lo = rob_proc["mcc"]["ci_lower"]       if rob_proc else 0
    rp_hi = rob_proc["mcc"]["ci_upper"]       if rob_proc else 0
    gp_pe = ci["gpt52_process"]["mcc"]["point_estimate"]
    gp_lo = ci["gpt52_process"]["mcc"]["ci_lower"]
    gp_hi = ci["gpt52_process"]["mcc"]["ci_upper"]
    cp_pe = ci["claude_process"]["mcc"]["point_estimate"]
    cp_lo = ci["claude_process"]["mcc"]["ci_lower"]
    cp_hi = ci["claude_process"]["mcc"]["ci_upper"]
    n_pos_proc = meta["n_positive_proc"]
    n_tot_proc = meta["n_samples_proc"]

    def full_row(rob, gpt_key, cla_key, metric):
        rob_str = fmt(rob, metric) if rob else "N/A"
        return f"| {metric:<9} | {rob_str:<30} | {fmt(ci[gpt_key], metric):<30} | {fmt(ci[cla_key], metric):<30} |"

    report = f"""\
# Bootstrap Confidence Intervals — LLM Few-Shot Classifiers

Generated: {meta['generated'][:10]}
Method: Stratified percentile bootstrap, {meta['n_bootstrap_iterations']} iterations,
        {int(meta['ci_level'] * 100)}% CI, seed {meta['random_seed']}
Script: `compute_bootstrap_ci.py`
Data:   CORRECTED predictions (informational task re-run on correct test IDs, February 2026)
        See `CORRECTED_final_metrics.json` for correction note.

---

## INFORMATIONAL SLUDGE — Model Comparison  (n={n_tot}, n_positive={n_pos})

> **Important:** With only **{n_pos} positive cases**, confidence intervals are wide.
> Treat bare point-estimate comparisons cautiously — see CI overlap analysis below.

### MCC  (Matthews Correlation Coefficient)

| Model              | Point Est. [95% CI]           |
|--------------------|-------------------------------|
| RoBERTa (baseline) | {rob_info_mcc_str}            |
| GPT-5.2            | {fmt(ci["gpt52_informational"], "mcc")} |
| Claude Sonnet 4.5  | {fmt(ci["claude_informational"], "mcc")} |

**CI Overlap (MCC):**
- RoBERTa vs GPT-5.2:      {ov_rob_gpt_info}
- RoBERTa vs Claude S4.5:  {ov_rob_cla_info}
- GPT-5.2 vs Claude S4.5:  {ov_gpt_cla_info}

### All Metrics — Informational Sludge

| Metric    | RoBERTa baseline               | GPT-5.2                        | Claude Sonnet 4.5              |
|-----------|-------------------------------|-------------------------------|-------------------------------|
{full_row(rob_info, "gpt52_informational", "claude_informational", "mcc")}
{full_row(rob_info, "gpt52_informational", "claude_informational", "f1")}
{full_row(rob_info, "gpt52_informational", "claude_informational", "precision")}
{full_row(rob_info, "gpt52_informational", "claude_informational", "recall")}
{full_row(rob_info, "gpt52_informational", "claude_informational", "accuracy")}

---

## PROCESS SLUDGE — Model Comparison  (n={meta['n_samples_proc']}, n_positive={meta['n_positive_proc']})

### MCC

| Model              | Point Est. [95% CI]           |
|--------------------|-------------------------------|
| RoBERTa (baseline) | {rob_proc_mcc_str}            |
| GPT-5.2            | {fmt(ci["gpt52_process"], "mcc")} |
| Claude Sonnet 4.5  | {fmt(ci["claude_process"], "mcc")} |

**CI Overlap (MCC):**
- RoBERTa vs GPT-5.2:      {ov_rob_gpt_proc}
- RoBERTa vs Claude S4.5:  {ov_rob_cla_proc}
- GPT-5.2 vs Claude S4.5:  {ov_gpt_cla_proc}

### All Metrics — Process Sludge

| Metric    | RoBERTa baseline               | GPT-5.2                        | Claude Sonnet 4.5              |
|-----------|-------------------------------|-------------------------------|-------------------------------|
{full_row(rob_proc, "gpt52_process", "claude_process", "mcc")}
{full_row(rob_proc, "gpt52_process", "claude_process", "f1")}
{full_row(rob_proc, "gpt52_process", "claude_process", "precision")}
{full_row(rob_proc, "gpt52_process", "claude_process", "recall")}
{full_row(rob_proc, "gpt52_process", "claude_process", "accuracy")}

---

## Implications for Paper Reporting

When CIs overlap, avoid language implying one model is definitively better.
Report the CIs and note that observed differences are within the bounds of chance
given the sample size.

### Suggested phrasing — Informational Sludge:

> "RoBERTa achieved MCC = {r_pe:.2f} (95% CI: {r_lo:.2f}–{r_hi:.2f}),
> GPT-5.2 achieved MCC = {g_pe:.2f} (95% CI: {g_lo:.2f}–{g_hi:.2f}), and
> Claude Sonnet 4.5 achieved MCC = {c_pe:.2f} (95% CI: {c_lo:.2f}–{c_hi:.2f}).
> Given the small number of positive cases (n={n_pos}/{n_tot}), confidence intervals
> are wide and overlap across all three models; observed differences in point estimates
> should therefore be interpreted cautiously and are not statistically distinguishable
> at this sample size."

### Suggested phrasing — Process Sludge:

> "RoBERTa achieved MCC = {rp_pe:.2f} (95% CI: {rp_lo:.2f}–{rp_hi:.2f}),
> GPT-5.2 achieved MCC = {gp_pe:.2f} (95% CI: {gp_lo:.2f}–{gp_hi:.2f}), and
> Claude Sonnet 4.5 achieved MCC = {cp_pe:.2f} (95% CI: {cp_lo:.2f}–{cp_hi:.2f}).
> Although the process sludge task has more positive cases (n={n_pos_proc}/{n_tot_proc}) and
> consequently narrower confidence intervals than the informational task,
> the CIs still overlap across all three models; differences in point estimates
> should therefore be interpreted cautiously."

---

## Files

| File | Contents |
|------|----------|
| `bootstrap_confidence_intervals.json` (this folder) | LLM CI data (machine-readable) |
| `llm_final_metrics.json` (this folder) | LLM point estimates and model details |
| `../roberta_classifier/results/bootstrap_confidence_intervals.json` | RoBERTa CI data |
| `../roberta_classifier/results/CONFIDENCE_INTERVALS_REPORT.md` | RoBERTa CI report |
"""

    out_path = RESULTS / "CONFIDENCE_INTERVALS_REPORT.md"
    with open(out_path, "w") as f:
        f.write(report)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
