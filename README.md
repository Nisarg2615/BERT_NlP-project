# BERT Fine-tuning Project

Fine-tune `bert-base-uncased` for:
1. **Sentiment Analysis** — binary classification (positive / negative)
2. **Named Entity Recognition (NER)** — span-level entity tagging

---

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.8+ and PyTorch. A GPU is strongly recommended (CUDA or Apple MPS).

---

## Files

| File | Purpose |
|---|---|
| `train.py` | Fine-tune BERT for sentiment analysis (SST-2 dataset) |
| `predict.py` | Run inference with the saved sentiment model |
| `ner_train.py` | Fine-tune BERT for NER (CoNLL-2003 dataset) |
| `requirements.txt` | Python dependencies |

---

## Sentiment Analysis

### Train
```bash
python train.py
```
- Dataset: GLUE SST-2 (~67K movie review sentences)
- Epochs: 3 | Batch: 16 | LR: 2e-5
- Expected accuracy: ~93% on validation set
- Saves model to `./bert-sentiment-model/`

### Predict
```bash
python predict.py
```

---

## NER

### Train
```bash
python ner_train.py
```
- Dataset: CoNLL-2003 (English news, 4 entity types: PER, ORG, LOC, MISC)
- Epochs: 3 | Batch: 16 | LR: 2e-5
- Expected F1: ~90% on validation set
- Saves model to `./bert-ner-model/`

---

## Key Concepts

| Concept | Explanation |
|---|---|
| `[CLS]` token | First token — captures the whole sentence meaning; used for classification |
| `[MASK]` token | Used during pre-training; BERT learns to predict masked words from both directions |
| Learning rate | Keep between 2e-5 and 5e-5 — too high destroys pre-trained weights |
| Epochs | 2–4 is usually enough; more leads to overfitting |
| `BertForSequenceClassification` | Adds a linear head on top of `[CLS]` output |
| `BertForTokenClassification` | Adds a linear head on top of every token's output |

---

## Expected Training Time

| Hardware | Sentiment (3 epochs) | NER (3 epochs) |
|---|---|---|
| GPU (T4/A10) | ~10–20 min | ~15–25 min |
| CPU only | ~3–5 hours | ~4–6 hours |

---

## References

- [BERT paper](https://arxiv.org/abs/1810.04805) — Devlin et al., 2018
- [HuggingFace Transformers docs](https://huggingface.co/docs/transformers)
- [SST-2 dataset](https://huggingface.co/datasets/glue)
- [CoNLL-2003 dataset](https://huggingface.co/datasets/conll2003)
