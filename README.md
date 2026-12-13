# Sludge Classifiers: Code and Data

This repository contains the code and annotated data accompanying the paper:

> **Chesterfield, A., Gillespie, A., Goddard, A. and Krpan, D. (2026). Feeling the Friction: Developing and validating text classifiers for sludge in consumer complaints.** *Behavioural Public Policy.* https://doi.org/10.1017/bpp.2026.10053

It supports two classifiers for detecting *sludge* in consumer financial complaints:
- **Process Sludge**: complaints describing barriers when trying to do something or get help doing it (e.g., procedural steps and human interactions needed to complete tasks and achieve goals)
- **Informational Sludge**: complaints describing barriers when trying to find, access, or understand key information about a product, service, or process

Both classifiers were evaluated using:
1. **RoBERTa-base** fine-tuned on 825 annotated complaints
2. **Few-shot LLM classification** using Claude Sonnet 4 and GPT-5.2

> **Note on the Claude model.** The paper names the Claude model as "Claude Sonnet 4.5".
> The model actually used was **Claude Sonnet 4** (API model ID `claude-sonnet-4-20250514`),
> which has since been retired. The reported results are the predictions this model
> produced; they are included in `llm_classifier/results/`.

**Changes since publication:** the code and data were corrected after the paper was
published. None of the corrections changes a reported result. See
[CHANGELOG.md](CHANGELOG.md) for each fix and why it was made. The repository exactly
as published is tagged [`v1.0.0`](https://github.com/AlexChesterfield/sludge-classifiers/tree/v1.0.0).

---

## Repository Structure

```
sludge-classifiers/
├── CHANGELOG.md                            # Corrections made after publication
├── requirements.txt
├── data/
│   └── cfpb_sludge_annotated_971.csv       # Annotated CFPB complaints (n=971)
├── roberta_classifier/
│   ├── run_process_sludge_final_test.py    # How the published model was trained & tested
│   ├── run_informational_sludge_final_test.py
│   ├── process_sludge_grid_search.ipynb    # Hyperparameter search notebook
│   ├── informational_sludge_grid_search.ipynb
│   ├── compute_bootstrap_ci.py             # Bootstrap CIs for RoBERTa results
│   ├── splits/                             # Pre-computed train/test/fold indices
│   │   ├── process_train_pool_ids.json
│   │   ├── process_test_ids.json
│   │   ├── process_fold_indices.json
│   │   ├── informational_train_pool_ids.json
│   │   ├── informational_test_ids.json
│   │   └── informational_fold_indices.json
│   └── results/
│       ├── process_sludge_test_results.json
│       └── informational_sludge_test_results.json
└── llm_classifier/
    ├── llm_final_evaluation.py             # Run LLM few-shot classification
    ├── calculate_metrics.py                # Compute metrics from LLM predictions
    ├── calculate_irr.py                    # Inter-rater reliability (Claude vs GPT)
    ├── compute_bootstrap_ci.py             # Bootstrap CIs for LLM results
    ├── prompts/
    │   ├── process_sludge_prompt.txt
    │   └── informational_sludge_prompt.txt
    └── results/
        ├── llm_final_metrics.json          # Pre-computed LLM results
        ├── process_sludge_predictions.csv  # Per-complaint predictions
        ├── informational_sludge_predictions.csv
        └── bootstrap_confidence_intervals.json
```

---

## Dataset

`data/cfpb_sludge_annotated_971.csv` contains 971 deduplicated CFPB consumer complaints, a random sample drawn across all product categories, with manual sludge annotations.

All label columns are 0/1 with no missing values (0 = no sludge, 1 = sludge present).

**Columns:**

| Column | Description |
|--------|-------------|
| `Consumer complaint narrative` | Full complaint text |
| `Complaint ID` | CFPB complaint identifier |
| `Sludge yes (1) or no (0)` | Any sludge present (either type) |
| `Process sludge (1 or 0)` | Process sludge label (31.9% positive) |
| `Process sludge (text excerpt)` | Supporting text excerpt from coder |
| `Informational (1 or 0)` | Informational sludge label (16.2% positive) |
| `Informational (text excerpt)` | Supporting text excerpt from coder |
| `process_split` | `train` or `test` for process sludge classifier |
| `informational_split` | `train` or `test` for informational sludge classifier |

**Note on splits:** Each classifier uses its own independently stratified 85/15 split (825 train, 146 test). The two test sets are not identical — they were stratified on their own label to ensure representative class proportions in each held-out set.

---

## Pre-computed Results

If you just want the reported results, see:

- `roberta_classifier/results/` — RoBERTa final test metrics and confusion matrices
- `llm_classifier/results/llm_final_metrics.json` — LLM point estimates for all models
- `llm_classifier/results/bootstrap_confidence_intervals.json` — 95% bootstrap CIs for LLM models
- Run `roberta_classifier/compute_bootstrap_ci.py` to regenerate RoBERTa bootstrap CIs

### Summary of Results (MCC, 95% CI)

| Task | RoBERTa-base | GPT-5.2 | Claude Sonnet 4 |
|------|-------------|---------|------------------|
| Process Sludge | 0.796 [0.693, 0.882] | 0.796 [0.698, 0.889] | 0.766 [0.648, 0.874] |
| Informational Sludge | 0.621 [0.433, 0.789] | 0.706 [0.552, 0.850] | 0.546 [0.433, 0.654] |

All CIs overlap across models; observed differences are within chance at this sample size.

### Model weights (Hugging Face)

The fine-tuned RoBERTa classifiers are published on Hugging Face and can be loaded directly without retraining:

- [AlexChesterfield/sludge-process-roberta](https://huggingface.co/AlexChesterfield/sludge-process-roberta)
- [AlexChesterfield/sludge-informational-roberta](https://huggingface.co/AlexChesterfield/sludge-informational-roberta)

---

## Re-running the RoBERTa Classifier

> **Please note:** the two `run_*_final_test.py` scripts document exactly how the published
> models were trained and tested. They are provided for transparency, not as a supported
> training tool. To *use* the classifiers, load the published weights from Hugging Face
> (see [Applying to Your Own Data](#applying-to-your-own-data)). Retraining with the same
> settings may not reproduce the published weights or numbers exactly on different hardware
> or library versions; the published results are in `roberta_classifier/results/`.

### Requirements

```bash
pip install torch transformers datasets scikit-learn pandas numpy
```

Tested with Python 3.10+, PyTorch 2.x. Uses MPS (Apple Silicon GPU) if available, otherwise CPU.

### Run the final evaluation

The scripts can be run from any folder. For example, from the repository root:

```bash
# Process sludge
python roberta_classifier/run_process_sludge_final_test.py

# Informational sludge
python roberta_classifier/run_informational_sludge_final_test.py
```

Each script:
1. Trains RoBERTa-base on the 825-sample train pool (balanced class weights, 4 epochs, lr=2e-5,
   batch size 8, weight decay 0.01, no learning-rate warmup, max length 512 tokens, seed 42)
2. Evaluates **once** on the 146-sample held-out test set
3. Saves results, per-complaint predictions and model weights to
   `roberta_classifier/results/<task>_final_evaluation/` (model weights are excluded from git)

**To prevent your Mac from sleeping during training:**
```bash
caffeinate -dims python roberta_classifier/run_process_sludge_final_test.py
```

### Re-run the hyperparameter search (optional)

Open the grid search notebooks in Jupyter (they read files relative to the
`roberta_classifier/` folder, which is Jupyter's default working folder for a notebook):

```bash
jupyter notebook roberta_classifier/process_sludge_grid_search.ipynb
jupyter notebook roberta_classifier/informational_sludge_grid_search.ipynb
```

These notebooks search over learning rate, batch size, epochs, and weight decay using cross-validation on the train pool only. The test set is never loaded during this phase.

---

## Re-running the LLM Classifier

### Recompute the reported LLM results (no API keys needed)

The per-complaint predictions behind the reported LLM results are included in
`llm_classifier/results/process_sludge_predictions.csv` and
`llm_classifier/results/informational_sludge_predictions.csv`. The scripts below read these
files and can be run from any folder. For example, from the repository root:

```bash
pip install pandas numpy scikit-learn

# Classification metrics (MCC, F1, Precision, Recall, confusion matrices)
python llm_classifier/calculate_metrics.py

# Inter-rater reliability between Claude and GPT-5.2 (Cohen's kappa, Krippendorff's alpha)
python llm_classifier/calculate_irr.py

# Bootstrap CIs (run the RoBERTa script first; the LLM script uses its output)
python roberta_classifier/compute_bootstrap_ci.py
python llm_classifier/compute_bootstrap_ci.py
```

These write their outputs (`metrics_summary.json`, `irr_analysis.json`,
`bootstrap_confidence_intervals.json`, `CONFIDENCE_INTERVALS_REPORT.md`) to the `results/`
folder next to each script.

### Query the LLMs again (optional)

> **The Claude model used in the paper, Claude Sonnet 4 (`claude-sonnet-4-20250514`), has been
> retired**, so `--model claude` will no longer run as published. GPT-5.2 outputs may also
> differ from the published ones if the provider has updated the model. To try the prompts
> with a current model, change `model_id` in `llm_classifier/llm_final_evaluation.py`; the
> results will not be the published ones.

```bash
pip install anthropic openai pandas python-dotenv
```

Set your API keys:

```bash
export ANTHROPIC_API_KEY="your-key-here"
export OPENAI_API_KEY="your-key-here"
```

Or create a `.env` file in `llm_classifier/`:
```
ANTHROPIC_API_KEY=your-key-here
OPENAI_API_KEY=your-key-here
```

Then, from any folder:

```bash
# Both models, both classifiers (~584 API calls total)
python llm_classifier/llm_final_evaluation.py --model both --classifier both

# Single model/classifier
python llm_classifier/llm_final_evaluation.py --model gpt52 --classifier informational
```

New predictions are saved to `llm_classifier/results/` as `{model}_{classifier}_predictions.json`.
To compute metrics from these instead of the published predictions, add `--source json`:

```bash
python llm_classifier/calculate_metrics.py --source json
python llm_classifier/calculate_irr.py --source json
```

---

## Applying to Your Own Data

To classify your own CFPB complaints (or similar consumer complaint text):

**Option A — LLM (no training required):**
1. Format your complaints as a CSV with a text column
2. Modify `llm_classifier/llm_final_evaluation.py` to load your CSV, and set `model_id` to a
   model that is currently available (the Claude model used in the paper has been retired)
3. The prompts in `llm_classifier/prompts/` can be used as-is

**Option B — RoBERTa (fine-tuned, better performance):**
Load the published model weights directly from Hugging Face — no training required:

```python
from transformers import pipeline

# Process sludge classifier
process_clf = pipeline("text-classification",
                       model="AlexChesterfield/sludge-process-roberta")

# Informational sludge classifier
info_clf = pipeline("text-classification",
                    model="AlexChesterfield/sludge-informational-roberta")

complaint = "I called five times and was transferred each time with no resolution."

# truncation=True, max_length=512 is needed for complaints longer than 512 tokens
# (RoBERTa's limit); without it, long complaints raise an error. The published
# results were produced with the same 512-token truncation.
print(process_clf(complaint, truncation=True, max_length=512))
print(info_clf(complaint, truncation=True, max_length=512))
# LABEL_1 = sludge present, LABEL_0 = sludge absent
```

---

## Codebook

The annotation codebook defining process and informational sludge is provided in the supplementary materials of the paper. Brief definitions:

- **Process Sludge**: Barriers faced when trying to DO something or GET HELP doing it. This includes both procedural steps AND human interactions needed to complete tasks and achieve goals.
- **Informational Sludge**: Barriers when trying to FIND, ACCESS or UNDERSTAND key information about the product, service, or process.

---

## Citation

If you use this code or data, please cite:

```
Chesterfield, A., Gillespie, A., Goddard, A. and Krpan, D. (2026). Feeling the Friction:
Developing and validating text classifiers for sludge in consumer complaints.
Behavioural Public Policy. https://doi.org/10.1017/bpp.2026.10053
```

```bibtex
@article{chesterfield2026sludge,
  author  = {Chesterfield, Alexandra and Gillespie, Alex and Goddard, Alexander and Krpan, Dario},
  title   = {Feeling the Friction: Developing and validating text classifiers for sludge in consumer complaints},
  journal = {Behavioural Public Policy},
  year    = {2026},
  doi     = {10.1017/bpp.2026.10053}
}
```

---

## Contact

Alexandra Chesterfield
Department of Psychological and Behavioural Science
London School of Economics and Political Science
a.m.chesterfield@lse.ac.uk
