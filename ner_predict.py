"""
BERT NER — Interactive Prediction
Run after ner_train.py has completed.
"""

import torch
from transformers import pipeline

if __name__ == "__main__":

    print("Loading NER model...")
    nlp = pipeline(
        "ner",
        model="./bert-ner-model",
        tokenizer="./bert-ner-model",
        aggregation_strategy="simple",
        device=0 if torch.cuda.is_available() else -1,
    )
    print(f"Running on: {'GPU' if torch.cuda.is_available() else 'CPU'}\n")

    print("=" * 55)
    print("   BERT Named Entity Recognition — Live Demo")
    print("   Type a sentence and press Enter")
    print("   Type 'quit' or 'exit' to stop")
    print("=" * 55)

    while True:
        print()
        user_input = input("You: ").strip()

        if not user_input:
            print("Please enter some text.")
            continue

        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        entities = nlp(user_input)

        if not entities:
            print("No named entities found.")
        else:
            print(f"Found {len(entities)} entity/entities:\n")
            print(f"  {'Word':<25} {'Type':<15} {'Confidence'}")
            print(f"  {'-'*25} {'-'*15} {'-'*10}")
            for ent in entities:
                print(f"  {ent['word']:<25} {ent['entity_group']:<15} {ent['score']*100:.1f}%")