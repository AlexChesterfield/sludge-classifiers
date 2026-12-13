"""
Informational Sludge: Final Test Set Evaluation
================================================
This script trains RoBERTa-base on the full training pool and evaluates
once on the held-out test set.

Configuration:
- Model: RoBERTa-base
- Learning rate: 2e-5
- Batch size: 8
- Epochs: 4 (FULL 4 EPOCHS, NO EARLY STOPPING)
- Max tokens: 512
- Random seed: 42

Data:
- Training: 825 samples (85%)
- Test: 146 samples (15%) - DIFFERENT from process sludge test set

CRITICAL:
- Train for EXACTLY 4 epochs without validation
- Evaluate on test set ONLY ONCE at the end
- This prevents data leakage from the test set
"""

import json
import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    matthews_corrcoef, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer
)
from datasets import Dataset
from datetime import datetime
from pathlib import Path

# Configuration
# Paths are relative to this script, so it can be run from any folder.
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / 'data' / 'cfpb_sludge_annotated_971.csv'
TRAIN_IDS_PATH = SCRIPT_DIR / 'splits' / 'informational_train_pool_ids.json'
TEST_IDS_PATH = SCRIPT_DIR / 'splits' / 'informational_test_ids.json'
LABEL_COL = 'Informational (1 or 0)'
TEXT_COL = 'Consumer complaint narrative'
OUTPUT_DIR = SCRIPT_DIR / 'results' / 'informational_sludge_final_evaluation'

# Baseline configuration
MODEL_NAME = 'roberta-base'
MAX_LENGTH = 512
LEARNING_RATE = 2e-5
BATCH_SIZE = 8
NUM_EPOCHS = 4  # EXACTLY 4 epochs - no early stopping
RANDOM_SEED = 42

# Set random seeds for reproducibility
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

print("="*80)
print("INFORMATIONAL SLUDGE: FINAL TEST EVALUATION")
print("="*80)
print(f"\nConfiguration:")
print(f"  Model: {MODEL_NAME}")
print(f"  Learning rate: {LEARNING_RATE}")
print(f"  Batch size: {BATCH_SIZE}")
print(f"  Epochs: {NUM_EPOCHS} (NO early stopping)")
print(f"  Max length: {MAX_LENGTH}")
print(f"  Random seed: {RANDOM_SEED}")

# Device setup
if torch.backends.mps.is_available():
    device = torch.device("mps")
    use_mps = True
    print(f"  Device: MPS (Apple Silicon GPU)")
else:
    device = torch.device("cpu")
    use_mps = False
    print(f"  Device: CPU")

# Load data
print("\n" + "-"*80)
print("Loading data...")
print("-"*80)
df = pd.read_csv(DATA_PATH)
print(f"✓ Loaded {len(df)} total samples")

# Load train/test splits
with open(TRAIN_IDS_PATH, 'r') as f:
    train_data = json.load(f)
    train_ids = train_data['ids']

with open(TEST_IDS_PATH, 'r') as f:
    test_data = json.load(f)
    test_ids = test_data['ids']

df_train = df.loc[train_ids].reset_index(drop=True)
df_test = df.loc[test_ids].reset_index(drop=True)

train_pos = (df_train[LABEL_COL] == 1).sum()
train_neg = (df_train[LABEL_COL] == 0).sum()
test_pos = (df_test[LABEL_COL] == 1).sum()
test_neg = (df_test[LABEL_COL] == 0).sum()

print(f"\nData splits:")
print(f"  Train: {len(df_train)} samples")
print(f"    - Positive: {train_pos} ({train_pos/len(df_train)*100:.1f}%)")
print(f"    - Negative: {train_neg} ({train_neg/len(df_train)*100:.1f}%)")
print(f"  Test:  {len(df_test)} samples (HELD OUT - will evaluate ONLY ONCE at end)")
print(f"    - Positive: {test_pos} ({test_pos/len(df_test)*100:.1f}%)")
print(f"    - Negative: {test_neg} ({test_neg/len(df_test)*100:.1f}%)")

# Compute class weights
y_train = df_train[LABEL_COL].values
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
print(f"\nClass weights (balanced):")
print(f"  Class 0 (negative): {class_weights[0]:.3f}")
print(f"  Class 1 (positive): {class_weights[1]:.3f}")

# Prepare data
train_texts = df_train[TEXT_COL].tolist()
train_labels = df_train[LABEL_COL].tolist()
test_texts = df_test[TEXT_COL].tolist()
test_labels = df_test[LABEL_COL].tolist()

# Load tokenizer
print("\n" + "-"*80)
print("Loading tokenizer and tokenizing...")
print("-"*80)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Tokenize
train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=MAX_LENGTH)
test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=MAX_LENGTH)
print(f"✓ Tokenized {len(train_texts)} training samples")
print(f"✓ Tokenized {len(test_texts)} test samples")

# Create datasets
train_dataset = Dataset.from_dict({
    'input_ids': train_encodings['input_ids'],
    'attention_mask': train_encodings['attention_mask'],
    'labels': train_labels
})

test_dataset = Dataset.from_dict({
    'input_ids': test_encodings['input_ids'],
    'attention_mask': test_encodings['attention_mask'],
    'labels': test_labels
})

# Load model
print("\n" + "-"*80)
print("Loading model...")
print("-"*80)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    problem_type="single_label_classification"
).to(device)
print(f"✓ Loaded {MODEL_NAME}")

# Training arguments - NO VALIDATION DURING TRAINING
training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    weight_decay=0.01,
    eval_strategy="no",  # NO evaluation during training
    save_strategy="epoch",  # Save at each epoch
    save_total_limit=1,  # Keep only the last checkpoint
    seed=RANDOM_SEED,
    logging_steps=10,
    report_to="none"
)

# Custom trainer with class weights
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        loss_fct = torch.nn.CrossEntropyLoss(
            weight=torch.tensor([class_weights[0], class_weights[1]],
                              dtype=torch.float32).to(device)
        )
        loss = loss_fct(logits, labels)

        return (loss, outputs) if return_outputs else loss

# Initialize trainer - NO eval_dataset (test set not used during training)
trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    # NOTE: NO eval_dataset - we don't evaluate during training
)

# Train
print("\n" + "="*80)
print(f"TRAINING FOR {NUM_EPOCHS} EPOCHS")
print("="*80)
print(f"Training on {len(train_dataset)} samples...")
print(f"Test set is HELD OUT and will be evaluated ONLY ONCE at the end.\n")

training_output = trainer.train()

print(f"\n✓ Training complete!")
print(f"  Final training loss: {training_output.training_loss:.4f}")

# NOW evaluate on test set - ONLY ONCE
print("\n" + "="*80)
print("EVALUATING ON TEST SET (FIRST AND ONLY TIME)")
print("="*80)

predictions = trainer.predict(test_dataset)
y_pred = np.argmax(predictions.predictions, axis=1)
y_true = np.array(test_labels)

# Compute all metrics
mcc = matthews_corrcoef(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
accuracy = (y_pred == y_true).mean()

# Compute ROC-AUC and PR-AUC
y_pred_proba = torch.softmax(torch.tensor(predictions.predictions), dim=1)[:, 1].numpy()
roc_auc = roc_auc_score(y_true, y_pred_proba)
pr_auc = average_precision_score(y_true, y_pred_proba)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

# Classification report
class_report = classification_report(y_true, y_pred, target_names=['Negative', 'Positive'])

# Print results
print("\n" + "="*80)
print("INFORMATIONAL SLUDGE - FINAL TEST RESULTS")
print("="*80)
print(f"\nTest Set: {len(test_dataset)} samples ({test_pos} positive, {test_neg} negative)")
print(f"\nPrimary Metrics:")
print(f"  MCC:       {mcc:.4f}")
print(f"  F1:        {f1:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  Accuracy:  {accuracy:.4f}")
print(f"\nAUC Metrics:")
print(f"  ROC-AUC:   {roc_auc:.4f}")
print(f"  PR-AUC:    {pr_auc:.4f}")
print(f"\nConfusion Matrix:")
print(f"                Predicted")
print(f"               Neg    Pos")
print(f"  Actual Neg   {tn:3d}    {fp:3d}")
print(f"         Pos   {fn:3d}    {tp:3d}")
print(f"\nDetailed Classification Report:")
print(class_report)

# Prepare results dictionary
results = {
    'experiment': 'informational_sludge_final_test_evaluation',
    'classifier': 'Informational Sludge',
    'description': 'RoBERTa-base evaluated on held-out test set',
    'model': MODEL_NAME,
    'hyperparameters': {
        'learning_rate': LEARNING_RATE,
        'batch_size': BATCH_SIZE,
        'num_epochs': NUM_EPOCHS,
        'max_length': MAX_LENGTH,
        'random_seed': RANDOM_SEED,
        'early_stopping': False,
        'class_weighted': True
    },
    'data': {
        'total_samples': len(df),
        'train_size': len(train_dataset),
        'test_size': len(test_dataset),
        'train_positive': int(train_pos),
        'train_negative': int(train_neg),
        'train_positive_rate': float(train_pos / len(train_dataset)),
        'test_positive': int(test_pos),
        'test_negative': int(test_neg),
        'test_positive_rate': float(test_pos / len(test_dataset))
    },
    'class_weights': {
        'class_0': float(class_weights[0]),
        'class_1': float(class_weights[1])
    },
    'training': {
        'final_loss': float(training_output.training_loss)
    },
    'test_metrics': {
        'mcc': float(mcc),
        'f1': float(f1),
        'precision': float(precision),
        'recall': float(recall),
        'accuracy': float(accuracy),
        'roc_auc': float(roc_auc),
        'pr_auc': float(pr_auc)
    },
    'confusion_matrix': {
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'tp': int(tp),
        'matrix': cm.tolist()
    },
    'classification_report': class_report,
    'device': str(device),
    'timestamp': datetime.now().isoformat(),
    'note': 'Test set evaluated ONLY ONCE at the end - no data leakage'
}

# Save results
output_path = Path(OUTPUT_DIR)
output_path.mkdir(parents=True, exist_ok=True)

results_path = output_path / 'test_results.json'
with open(results_path, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n" + "-"*80)
print("Saving outputs...")
print("-"*80)
print(f"✓ Results saved: {results_path}")

# Save model
model_path = output_path / 'final_model'
trainer.save_model(model_path)
tokenizer.save_pretrained(model_path)
print(f"✓ Model saved: {model_path}")

# Save predictions
predictions_df = pd.DataFrame({
    'test_id': test_ids,
    'true_label': y_true,
    'predicted_label': y_pred,
    'predicted_proba_negative': 1 - y_pred_proba,
    'predicted_proba_positive': y_pred_proba,
    'correct': y_true == y_pred
})
predictions_path = output_path / 'test_predictions.csv'
predictions_df.to_csv(predictions_path, index=False)
print(f"✓ Predictions saved: {predictions_path}")

# Cleanup
del model, trainer
if device.type == "mps":
    torch.mps.empty_cache()

print("\n" + "="*80)
print("INFORMATIONAL SLUDGE EVALUATION COMPLETE")
print("="*80)
print(f"\nFinal Test Results:")
print(f"  MCC: {mcc:.4f}")
print(f"  F1:  {f1:.4f}")
print(f"\nAll outputs saved in: {OUTPUT_DIR}")
print("="*80)
