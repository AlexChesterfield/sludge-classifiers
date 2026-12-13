# Changelog

This repository accompanies Chesterfield, A., Gillespie, A., Goddard, A. and Krpan, D. (2026).
*Feeling the Friction: Developing and validating text classifiers for sludge in consumer
complaints.* Behavioural Public Policy. https://doi.org/10.1017/bpp.2026.10053

The repository exactly as published is tagged
[`v1.0.0`](https://github.com/AlexChesterfield/sludge-classifiers/tree/v1.0.0).

## v1.1.1: citation fix and Hugging Face model cards (2026-12-13)

**Neither change affects a reported result.**

- `README.md`: in the BibTeX entry, the author name "Goddard, Alex" is corrected to "Goddard, Alexander", to match the paper.
- Both Hugging Face model cards were updated on 2026-12-13
  ([sludge-process-roberta](https://huggingface.co/AlexChesterfield/sludge-process-roberta),
  [sludge-informational-roberta](https://huggingface.co/AlexChesterfield/sludge-informational-roberta)):
  - added the journal and DOI to the citation (and corrected the author name as above);
  - added `truncation=True, max_length=512` to the usage example;
  - corrected the training details: the cards had listed a warmup ratio of 0.1, but the models were trained without learning-rate warmup;
  - stated the output labels (`LABEL_1` = sludge present, `LABEL_0` = sludge absent).

  **The model weights are unchanged.** For each model, `model.safetensors` has the same SHA-256 before and after the update; only `README.md` changed.

## v1.1.0: corrections after publication (2026-12-13)

These changes fix errors that stopped the code from running and correct documentation that
did not match what was actually done. **None of them changes a result reported in the paper.**
The git history was not rewritten; each fix is a separate commit.

### Data (`data/cfpb_sludge_annotated_971.csv`)

| Change | Why |
|---|---|
| Blank cells in `Process sludge (1 or 0)` (217) and `Informational (1 or 0)` (220) filled with 0, and both columns stored as 0/1 instead of 0.0/1.0. | In the annotation file, blank meant "no sludge". Every published model and result used 0 for these cells. Left blank, they are read as missing values, which broke the training and metric scripts. |
| `Sludge yes (1) or no (0)` set to 1 for Complaint IDs 3544476 and 10620701. | Both have a sludge subtype coded 1, so "any sludge" must be 1. No classifier or results script uses this column. |

After these two changes, every label in the file matches, row by row, the processed data
file used to train and evaluate the published models.

### Code

| Change | Why |
|---|---|
| Removed `warmup_ratio=0.1` from `roberta_classifier/run_process_sludge_final_test.py` and `run_informational_sludge_final_test.py`. | The published models were trained without warmup. The setting was added to the public copies during a clean-up before release and was never used. Apart from file paths, it was the only difference from the scripts that trained the published models. |
| RoBERTa scripts now find their files relative to the script, not the current folder. | They previously ran only from inside `roberta_classifier/`, but the README said to run them from the repository root, where they failed. All `.py` scripts can now be run from any folder. |
| Restored the "Train All Configurations" code cell (cell 15) in `roberta_classifier/informational_sludge_grid_search.ipynb`, copied verbatim from the initial release (commit 7808cc8). | A markdown clean-up (commit acfbdc6) accidentally overwrote it with a copy of a heading, so the notebook could not run. |
| `llm_classifier/llm_final_evaluation.py`: Claude model ID set back to `claude-sonnet-4-20250514`. "Claude Sonnet 4.5" changed to "Claude Sonnet 4" in labels and comments across the LLM and bootstrap scripts and `llm_classifier/prompts/README.md`. | This is the model that produced the published predictions. The script had been changed to `claude-sonnet-4-5` during the clean-up, which was never used. The paper names the model "Claude Sonnet 4.5"; it was Claude Sonnet 4, which has since been retired. |
| "zero-shot" changed to "few-shot" (`llm_classifier/compute_bootstrap_ci.py`, `requirements.txt`). | The prompts include labelled examples, so the method is few-shot, as the paper says. |
| `llm_classifier/calculate_metrics.py` and `calculate_irr.py` now read the published prediction CSVs in `llm_classifier/results/` by default, and check them against the data file. `--source json` keeps the old behaviour for new API runs. | They looked for JSON files that are not in the repository and that can no longer be regenerated for Claude, so they produced nothing. |
| Corrected the script name in the usage lines of `llm_final_evaluation.py`. | It named `final_evaluation.py`, which does not exist in this repository. |
| `.gitignore`: model weights (`*.safetensors`, `*.bin`, `*.pt`, …), `final_model/` and `checkpoint-*/` folders, and the notebooks' `*_output/` folders are now ignored in every folder. | The old rule only covered a `results/` folder at the repository root, not where the scripts actually save weights. |

### Documentation

`llm_classifier/prompts/README.md`:

- Corrected the dates. It said both models were "accessed in January 2026". It now says: prompt development in January 2026; final evaluation runs on 20 February 2026 (confirmed against API usage records). The reproducibility note in the same file now matches.

`README.md`:

- Added the journal, DOI and a BibTeX entry.
- The data is described as a random sample across all CFPB product categories (it previously said "debt collection").
- Added `truncation=True, max_length=512` to the Hugging Face usage example. Without it, the example raises an error on complaints longer than 512 tokens (100 of the 971 in this dataset). The published results used the same truncation.
- Corrected the run instructions.
- Stated that the RoBERTa training scripts document how the published models were made and are not a supported training tool.
- Added a note that the paper names the Claude model as Sonnet 4.5 but it was Sonnet 4.
- Display rounding fix in the results table: RoBERTa process sludge MCC is now shown as 0.796 instead of 0.795. The exact value is 0.79552 (`roberta_classifier/results/process_sludge_test_results.json`), which rounds to 0.796. The table had rounded it twice: first to 0.7955, then to 0.795. The underlying result is unchanged. All other numbers in the table were checked against unrounded values and were already correct.

### Deliberately left unchanged

- All results files in `llm_classifier/results/` and `roberta_classifier/results/`. They record the
  model as `"claude-sonnet-4-20250514 (Claude Sonnet 4.5)"`: the ID is correct, and the name in
  brackets follows the paper's naming.

### How "no reported result changes" was checked

All results scripts were run on both `v1.0.0` and this version:

- `roberta_classifier/compute_bootstrap_ci.py`
- `llm_classifier/compute_bootstrap_ci.py`
- `llm_classifier/calculate_metrics.py`
- `llm_classifier/calculate_irr.py`

Every number was compared with the results files in the repository and the README results
table (311 comparisons, 0 differences). In addition, the corrected labels reproduce the
train/test counts and class weights recorded in the RoBERTa results files, and the published
Hugging Face models reproduce the published RoBERTa confusion matrices on the held-out test
sets.
