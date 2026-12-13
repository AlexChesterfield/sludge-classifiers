# LLM Classification Prompts

This folder contains the final few-shot prompts used to classify process and informational
sludge in consumer complaint narratives.

## Models used

| Model | Provider | API model ID | Used for |
|-------|----------|-------------|----------|
| Claude Sonnet 4 | Anthropic | `claude-sonnet-4-20250514` | Process & informational sludge |
| GPT-5.2 | OpenAI | `gpt-5.2` | Process & informational sludge (convergent validation) |

The paper names the Claude model as "Claude Sonnet 4.5". The model actually used
was Claude Sonnet 4 (`claude-sonnet-4-20250514`), which has since been retired by
Anthropic.

Prompt development in January 2026; final evaluation runs on 20 February 2026 (confirmed against API usage records).

## API settings

| Parameter | Value | Notes |
|-----------|-------|-------|
| `temperature` | `0` | Deterministic output — same input always gives same output |
| `max_tokens` / `max_completion_tokens` | `10` | Output is a single digit (0 or 1); capped to minimise cost |

## Prompt design

Prompts were iteratively refined on a 50-sample exploratory subset drawn from the
training data only (test set never seen during development). The final version (v3)
included:

- Conceptual definition of each sludge type, matching the coding manual
- Explicit inclusion and exclusion criteria with edge case guidance
- Labelled few-shot examples with brief explanations

| Prompt file | Sludge type | Few-shot examples |
|-------------|-------------|-------------------|
| `process_sludge_prompt.txt` | Process sludge | 6 |
| `informational_sludge_prompt.txt` | Informational sludge | 7 |

## Output format

Each model was instructed to respond with a single digit:
- `1` — sludge present
- `0` — sludge absent

Responses containing neither `0` nor `1` were recorded as invalid (`-1`) and
excluded from metric calculations (no invalid responses occurred in the final
evaluation run).

## Reproducibility note

LLM providers periodically update their models, which can alter classification
behaviour even when the prompt is unchanged. The results reported in the paper
reflect the specific model versions listed above, as used in the final evaluation
runs on 20 February 2026.
Re-running with later model versions may produce marginally different outputs.
The fine-tuned RoBERTa classifiers are fully reproducible and do not have this
limitation.
