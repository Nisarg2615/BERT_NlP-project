"""
BERT Fine-tuning for NER — WINDOWS FINAL FIX
=============================================
Fix: wrapped in if __name__ == '__main__' — required on Windows
"""

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    BertTokenizerFast,
    BertForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
)
from seqeval.metrics import f1_score

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# These must be outside main so worker processes can access them
tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

def tokenize_and_align(batch):
    tokenized = tokenizer(
        batch["tokens"],
        truncation=True,
        is_split_into_words=True,
        padding="max_length",
        max_length=128,
    )
    aligned_labels = []
    for i, label_ids in enumerate(batch["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        prev_word_id = None
        label_row = []
        for word_id in word_ids:
            if word_id is None:
                label_row.append(-100)
            elif word_id != prev_word_id:
                label_row.append(label_ids[word_id])
            else:
                label_row.append(-100)
            prev_word_id = word_id
        aligned_labels.append(label_row)
    tokenized["labels"] = aligned_labels
    return tokenized


if __name__ == "__main__":

    # ── 1. Dataset ───────────────────────────────────────────────────────────

    print("Loading few-nerd dataset...")
    raw = load_dataset("dfki-nlp/few-nerd", "supervised")

    label_list = raw["train"].features["ner_tags"].feature.names
    print(f"Labels: {label_list}")

    id2label = {i: l for i, l in enumerate(label_list)}
    label2id = {l: i for i, l in enumerate(label_list)}

    # ── 2. Tokenise ──────────────────────────────────────────────────────────

    print("Tokenizing dataset...")
    tokenized = raw.map(
        tokenize_and_align,
        batched=True,
        num_proc=None   # None = no multiprocessing = Windows safe
    )

    # ── 3. Model ─────────────────────────────────────────────────────────────

    print("Loading bert-base-uncased for token classification...")
    model = BertForTokenClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id,
    )

    # ── 4. Metrics ────────────────────────────────────────────────────────────

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        true_labels, true_preds = [], []
        for pred_row, label_row in zip(preds, labels):
            true_labels.append([id2label[l] for l in label_row if l != -100])
            true_preds.append(
                [id2label[p] for p, l in zip(pred_row, label_row) if l != -100]
            )
        return {"f1": f1_score(true_labels, true_preds)}

    # ── 5. Training ───────────────────────────────────────────────────────────

    training_args = TrainingArguments(
        output_dir="./results-ner",
        num_train_epochs=2,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=128,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        weight_decay=0.01,
        load_best_model_at_end=True,
        logging_steps=50,
        report_to="none",
        fp16=True,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )

    data_collator = DataCollatorForTokenClassification(tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("\nStarting NER fine-tuning...")
    trainer.train()

    # ── 6. Save ──────────────────────────────────────────────────────────────

    model.save_pretrained("./bert-ner-model")
    tokenizer.save_pretrained("./bert-ner-model")
    print("\nNER model saved to ./bert-ner-model")

    # ── 7. Inference demo ────────────────────────────────────────────────────

    from transformers import pipeline

    nlp = pipeline(
        "ner",
        model="./bert-ner-model",
        tokenizer="./bert-ner-model",
        aggregation_strategy="simple",
    )

    sentences = [
        "Elon Musk is the CEO of Tesla and SpaceX, headquartered in Austin.",
        "The Eiffel Tower is located in Paris, France.",
        "Sundar Pichai leads Google, which is based in Mountain View, California.",
    ]

    print("\n" + "=" * 60)
    print("  NER Predictions")
    print("=" * 60)
    for sent in sentences:
        print(f"\nText : {sent}")
        entities = nlp(sent)
        if entities:
            for entity in entities:
                print(f"  {entity['word']:25s} → {entity['entity_group']:15s} ({entity['score']:.2%})")
        else:
            print("  No entities found")