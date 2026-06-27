"""
BERT Sentiment — Interactive Prediction
Run after train.py has completed.
"""

import torch
from transformers import BertTokenizer, BertForSequenceClassification

MODEL_PATH = "./bert-sentiment-model"

print("Loading sentiment model...")
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"Running on: {device}\n")

LABELS = {0: "Negative 😞", 1: "Positive 😊"}

def predict(text: str) -> dict:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=-1).squeeze()
    pred_idx = torch.argmax(probs).item()

    return {
        "label": LABELS[pred_idx],
        "confidence": round(probs[pred_idx].item() * 100, 2),
    }


if __name__ == "__main__":
    print("=" * 50)
    print("   BERT Sentiment Analysis — Live Demo")
    print("   Type your sentence and press Enter")
    print("   Type 'quit' or 'exit' to stop")
    print("=" * 50)

    while True:
        print()
        user_input = input("You: ").strip()

        if not user_input:
            print("Please enter some text.")
            continue

        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        result = predict(user_input)
        print(f"Sentiment  : {result['label']}")
        print(f"Confidence : {result['confidence']}%")