"""
BERT Fine-tuning for Sentiment Analysis — WINDOWS FIXED
========================================================
"""

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import accuracy_score, classification_report

# Enable TF32 — free speed boost on RTX 30/40 series
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ── 1. Load dataset ──────────────────────────────────────────────────────────

print("Loading SST-2 dataset...")
dataset = load_dataset("nyu-mll/glue", "sst2")
print(dataset)

# ── 2. Tokenise ──────────────────────────────────────────────────────────────

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

def tokenize(batch):
    return tokenizer(
        batch["sentence"],
        padding="max_length",
        truncation=True,
        max_length=128,
    )

# num_proc=1 — Windows crashes with num_proc > 1 due to multiprocessing limits
tokenized = dataset.map(tokenize, batched=True, num_proc=1)
tokenized = tokenized.rename_column("label", "labels")
tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# ── 3. Load model ────────────────────────────────────────────────────────────

print("\nLoading bert-base-uncased...")
model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2,
)

# ── 4. Metrics ───────────────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds)}

# ── 5. Training arguments ────────────────────────────────────────────────────

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=2,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=128,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    warmup_steps=200,
    weight_decay=0.01,
    load_best_model_at_end=True,
    logging_steps=50,
    report_to="none",
    fp16=True,
    dataloader_num_workers=0,        # Windows crashes with workers > 0
    dataloader_pin_memory=False,     # disable with workers=0
)

# ── 6. Trainer ───────────────────────────────────────────────────────────────

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    compute_metrics=compute_metrics,
)

print("\nStarting fine-tuning...")
trainer.train()

# ── 7. Save ──────────────────────────────────────────────────────────────────

model.save_pretrained("./bert-sentiment-model")
tokenizer.save_pretrained("./bert-sentiment-model")
print("\nModel saved to ./bert-sentiment-model")

# ── 8. Report ────────────────────────────────────────────────────────────────

preds_output = trainer.predict(tokenized["validation"])
y_pred = np.argmax(preds_output.predictions, axis=-1)
y_true = preds_output.label_ids
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["Negative", "Positive"]))