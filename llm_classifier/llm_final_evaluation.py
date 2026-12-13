"""
LLM Sludge Classifier: Final Evaluation Script

This script runs the final evaluation on the held-out test set (146 samples).
Both Claude Sonnet 4 and GPT-5.2 classify all samples for inter-rater reliability analysis.

Note: Claude Sonnet 4 (claude-sonnet-4-20250514) has been retired, so the
Claude half of this script can no longer be re-run as published. The
predictions it produced are in results/*_sludge_predictions.csv.

Usage:
    python llm_final_evaluation.py --model both --classifier both
    python llm_final_evaluation.py --model claude --classifier process
    python llm_final_evaluation.py --model gpt52 --classifier informational

Author: Alexandra Chesterfield
Date: 2026-01-28
"""

import pandas as pd
import numpy as np
import json
import os
import argparse
from pathlib import Path
import time
from typing import List, Dict, Tuple, Literal
from anthropic import Anthropic
from openai import OpenAI
from dotenv import load_dotenv


class SludgeClassifier:
    """LLM-based sludge classifier supporting multiple models."""

    def __init__(self, model_name: Literal["claude", "gpt52"] = "claude"):
        """
        Initialize classifier.

        Args:
            model_name: Which LLM to use ("claude" for Claude Sonnet 4, "gpt52" for GPT-5.2)
        """
        self.model_name = model_name

        if model_name == "claude":
            self.client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
            # Claude Sonnet 4: the model that produced the published predictions.
            # (The paper names it "Claude Sonnet 4.5"; the API model ID actually
            # used was this one.) This model has since been retired by Anthropic,
            # so this call will no longer succeed. The original predictions are
            # saved in results/process_sludge_predictions.csv and
            # results/informational_sludge_predictions.csv.
            self.model_id = "claude-sonnet-4-20250514"
        elif model_name == "gpt52":
            self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            self.model_id = "gpt-5.2"
        else:
            raise ValueError(f"Unknown model: {model_name}")

    def classify_single(self, complaint_text: str, prompt_template: str) -> Tuple[int, str]:
        """
        Classify a single complaint.

        Args:
            complaint_text: The complaint narrative
            prompt_template: The prompt template with {complaint_text} placeholder

        Returns:
            (prediction, raw_response): Prediction (0 or 1) and raw model response
        """
        prompt = prompt_template.replace("{complaint_text}", complaint_text)

        try:
            if self.model_name == "claude":
                response = self.client.messages.create(
                    model=self.model_id,
                    max_tokens=10,
                    temperature=0,
                    messages=[{"role": "user", "content": prompt}]
                )
                raw_response = response.content[0].text.strip()

            elif self.model_name == "gpt52":
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    max_completion_tokens=10,
                    temperature=0,
                    messages=[{"role": "user", "content": prompt}]
                )
                raw_response = response.choices[0].message.content.strip()

            # Parse prediction
            if "1" in raw_response:
                prediction = 1
            elif "0" in raw_response:
                prediction = 0
            else:
                print(f"Warning: Unexpected response: {raw_response}")
                prediction = -1

        except Exception as e:
            print(f"Error during classification: {e}")
            prediction = -1
            raw_response = f"ERROR: {str(e)}"

        return prediction, raw_response

    def classify_batch(self,
                      df: pd.DataFrame,
                      text_column: str,
                      prompt_template: str,
                      delay: float = 0.5) -> List[Dict]:
        """
        Classify a batch of complaints.

        Args:
            df: DataFrame with complaints
            text_column: Name of column containing complaint text
            prompt_template: Prompt template to use
            delay: Delay between API calls (seconds)

        Returns:
            List of prediction dictionaries
        """
        results = []

        print(f"\nClassifying {len(df)} samples with {self.model_name}...")

        for idx, row in df.iterrows():
            complaint_text = row[text_column]

            prediction, raw_response = self.classify_single(complaint_text, prompt_template)

            results.append({
                "index": idx,
                "prediction": prediction,
                "raw_response": raw_response
            })

            # Progress
            if len(results) % 25 == 0:
                print(f"  Progress: {len(results)}/{len(df)}")

            # Rate limiting
            time.sleep(delay)

        print(f"✓ Classification complete!\n")
        return results


def load_test_data(project_root: Path, classifier_type: str = "process") -> pd.DataFrame:
    """Load test set data using the correct held-out split for the given classifier type."""
    # Load annotated dataset (includes process_split and informational_split columns)
    data_path = project_root.parent / "data" / "cfpb_sludge_annotated_971.csv"
    df = pd.read_csv(data_path)

    # Rename columns for easier access
    df = df.rename(columns={
        "Consumer complaint narrative": "complaint_text",
        "Process sludge (1 or 0)": "process_sludge",
        "Informational (1 or 0)": "informational_sludge"
    })

    # Each task has its own stratified held-out split (process_split / informational_split).
    # Using the split column avoids relying on index alignment with a separate JSON file.
    split_col = f"{classifier_type}_split"
    df_test = df[df[split_col] == "test"].copy()

    print(f"Loaded {classifier_type} test set: {len(df_test)} samples")
    print(f"  Process sludge positive: {df_test['process_sludge'].sum()}")
    print(f"  Informational sludge positive: {df_test['informational_sludge'].sum()}")

    return df_test


def load_prompts(project_root: Path) -> Dict[str, str]:
    """Load prompt templates."""
    prompts_dir = project_root / "prompts"

    with open(prompts_dir / "process_sludge_prompt.txt", "r") as f:
        process_prompt = f.read()

    with open(prompts_dir / "informational_sludge_prompt.txt", "r") as f:
        informational_prompt = f.read()

    return {
        "process": process_prompt,
        "informational": informational_prompt
    }


def save_predictions(results: List[Dict],
                    output_path: Path,
                    model_name: str,
                    classifier_type: str,
                    version: str):
    """Save predictions to JSON."""
    output = {
        "model": model_name,
        "classifier_type": classifier_type,
        "prompt_version": version,
        "n_samples": len(results),
        "timestamp": pd.Timestamp.now().isoformat(),
        "predictions": results
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"✓ Saved predictions to: {output_path}")


def main():
    # Load environment variables
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run final LLM evaluation on test set")
    parser.add_argument("--model", choices=["claude", "gpt52", "both"], default="both",
                       help="Which model to use (claude=Claude Sonnet 4, gpt52=GPT-5.2)")
    parser.add_argument("--classifier", choices=["process", "informational", "both"], default="both",
                       help="Which classifier to run")
    parser.add_argument("--text-column", default="complaint_text",
                       help="Name of text column in dataset")
    parser.add_argument("--delay", type=float, default=0.5,
                       help="Delay between API calls (seconds)")

    args = parser.parse_args()

    # Setup paths
    project_root = Path(__file__).parent.resolve()
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("LLM SLUDGE CLASSIFIER - FINAL EVALUATION")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Model(s): {args.model}")
    print(f"  Classifier(s): {args.classifier}")
    print(f"  Text column: {args.text_column}")
    print(f"  API delay: {args.delay}s")
    print()

    # Load prompts (shared across classifier types)
    prompts = load_prompts(project_root)

    # Determine which models and classifiers to run
    models = ["claude", "gpt52"] if args.model == "both" else [args.model]
    classifiers = ["process", "informational"] if args.classifier == "both" else [args.classifier]

    # Run evaluations
    for model_name in models:
        print(f"\n{'=' * 70}")
        print(f"Running {model_name.upper()}")
        print(f"{'=' * 70}")

        classifier = SludgeClassifier(model_name=model_name)

        for classifier_type in classifiers:
            print(f"\n--- {classifier_type.capitalize()} Sludge ---")

            # Load the correct test set for this classifier type
            df_test = load_test_data(project_root, classifier_type=classifier_type)

            results = classifier.classify_batch(
                df=df_test,
                text_column=args.text_column,
                prompt_template=prompts[classifier_type],
                delay=args.delay
            )

            # Save results
            output_filename = f"{model_name}_{classifier_type}_predictions.json"
            save_predictions(results, results_dir / output_filename, model_name, classifier_type, "v3")

    print(f"\n{'=' * 70}")
    print("EVALUATION COMPLETE")
    print(f"{'=' * 70}")
    print(f"\nResults saved to: {results_dir}")
    print(f"\nNext steps:")
    print(f"  1. Run calculate_metrics.py to compute MCC, F1, etc.")
    print(f"  2. Run calculate_irr.py to compute inter-rater reliability")


if __name__ == "__main__":
    main()
