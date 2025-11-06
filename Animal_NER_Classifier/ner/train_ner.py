# Minimal NER training for "animal" entities.
# - no eval strategy, no fancy args -> works on wide range of transformers versions
# - synthetic data ("There is a cat in the picture", etc.)
# - saves model + labels
# - quick inference demo at the end
#
# Requirements (already used in your project):
#   pip install torch transformers datasets

import os
os.environ["TRANSFORMERS_NO_TF"] = "1"   # make Transformers ignore TF/Keras and use PyTorch only

from pathlib import Path
import random
import json

import torch
from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
    pipeline,
)

# Config
SEED = 42
random.seed(SEED)  # fix randomness for reproducibility

# Paths: save everything under ner/outputs
THIS_DIR = Path(__file__).resolve().parent              # .../Animal_NER_Classifier/ner
OUT_DIR  = THIS_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = OUT_DIR / "ner_distilbert"                  # final saved model folder
LABELS_JSON = OUT_DIR / "labels.json"                   # id2label mapping

# Base encoder and training hyperparameters
MODEL_NAME = "distilbert-base-uncased"
TRAIN_SAMPLES = 600
VAL_SAMPLES = 100
EPOCHS = 2
BATCH_SIZE = 16
LR = 5e-5

# Label space for token classification (BIO-ish but only B/I for ANIMAL)
LABEL_LIST = ["O", "B-ANIMAL", "I-ANIMAL"]
LABEL2ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

# Animal vocabulary we will generate in synthetic sentences
ANIMALS = [
    "cat", "dog", "horse", "cow", "sheep",
    "elephant", "chicken", "butterfly", "spider", "squirrel",
]

# Simple templates to produce synthetic training texts
TEMPLATES = [
    "there is a {a} in the picture",
    "i can clearly see a {a}",
    "this looks like a {a}",
    "it might be a {a}",
    "the image contains a {a}",
    "a photo of a {a}",
    "i think this is a {a}",
]


#  Data generation
def make_example() -> tuple[list[str], list[int]]:
    """
    Create one synthetic sentence and labels.
    Returns:
      - tokens: list[str], produced by string.split()
      - labels_ids: list[int], same length as tokens, B-ANIMAL for the animal token else O
    """
    a = random.choice(ANIMALS)          # pick an animal
    tpl = random.choice(TEMPLATES)      # pick a sentence template
    sent = tpl.format(a=a).split()      # tokenize by whitespace (simple but OK here)

    # Start with all tokens labeled as "O"
    labels = ["O"] * len(sent)

    # Find the token that equals the animal word and mark it as B-ANIMAL
    for i, w in enumerate(sent):
        if w.lower() == a:
            labels[i] = "B-ANIMAL"
            # If animal had multiple tokens we could mark next as I-ANIMAL (not needed here)
            break

    # Convert string labels to ids
    labels_ids = [LABEL2ID[l] for l in labels]
    return sent, labels_ids


def build_split(n: int) -> dict:
    """
    Build a dataset split with n synthetic examples.
    Returns a dict compatible with `datasets.Dataset.from_dict`.
    """
    toks, labs = [], []
    for _ in range(n):
        t, l = make_example()
        toks.append(t)
        labs.append(l)
    return {"tokens": toks, "ner_tags": labs}


# ------------------ Tokenization & alignment ------------------
def tokenize_and_align(example, tokenizer):
    """
    Tokenize pre-split tokens and align word-level labels to subword tokens.
    - We set label for the *first* sub-token of each word.
    - For the remaining sub-tokens of the same word we put -100 so they don't affect the loss.
    """
    tokens = example["tokens"]            # list[str]
    word_labels = example["ner_tags"]     # list[int], one label per word

    enc = tokenizer(
        tokens,
        is_split_into_words=True,         # tell tokenizer we pass tokens, not raw string
        truncation=True,
        return_offsets_mapping=False,
    )
    word_ids = enc.word_ids()             # maps each sub-token to its source word index (or None for special tokens)

    labels = []
    current_word = None
    for wi in word_ids:
        if wi is None:
            # special token ([CLS], [SEP], etc.) -> ignore in loss
            labels.append(-100)
        elif wi != current_word:
            # first sub-token of a new word -> copy that word's label
            labels.append(int(word_labels[wi]))
            current_word = wi
        else:
            # inside the same word (second+ sub-token) -> ignore in loss
            labels.append(-100)

    enc["labels"] = labels
    return enc


#  Main
def main():
    print(" Generating synthetic NER data…")
    # Build small synthetic train/val datasets
    train_data = build_split(TRAIN_SAMPLES)
    val_data = build_split(VAL_SAMPLES)

    # Wrap into HuggingFace Dataset objects
    train_ds = Dataset.from_dict(train_data)
    val_ds = Dataset.from_dict(val_data)

    # Load tokenizer for the chosen base model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # map -> tokenize+align for each sample
    def _tok_map(ex):
        return tokenize_and_align(ex, tokenizer)

    train_enc = train_ds.map(_tok_map)
    val_enc = val_ds.map(_tok_map)

    # Load model head for token classification (num_labels must match our label set)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # Collator pads inputs and aligns labels correctly for batches
    data_collator = DataCollatorForTokenClassification(tokenizer)

    # Minimal training args:
    # - no evaluation loop (do_eval=False) to avoid version-specific args
    # - no checkpoint saving per step/epoch (save_strategy="no") to keep it simple
    args = TrainingArguments(
        output_dir=str(OUT_DIR / "runs"),
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        logging_steps=20,
        report_to="none",
        seed=SEED,
        save_strategy="no",   # do not save intermediate checkpoints
        do_eval=False,        # skip built-in evaluation loop
    )

    # Trainer handles the training loop
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_enc,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print(" Training…")
    trainer.train()

    # Save final model + tokenizer + id2label mapping
    print(" Saving model & labels…")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    with LABELS_JSON.open("w", encoding="utf-8") as f:
        json.dump(ID2LABEL, f, indent=2)

    # quick inference demo (local pipeline on a few example texts)
    print("▶ Inference demo:")
    nlp = pipeline(
        "token-classification",
        model=str(MODEL_DIR),
        tokenizer=str(MODEL_DIR),
        aggregation_strategy="simple",  # merge sub-tokens into whole words
        device=0 if torch.cuda.is_available() else -1,
    )

    demo_texts = [
        "There is a cow in the picture.",
        "I think this is a cat.",
        "Looks like an elephant to me.",
        "Probably a butterfly here.",
    ]
    for t in demo_texts:
        out = nlp(t)
        # Show (word, entity_group, score) tuples for quick check
        ents = [(e["word"], e["entity_group"], round(e["score"], 3)) for e in out]
        print(f"  {t}\n    => {ents}")

    # Final paths info
    print(f" Done. Model dir: {MODEL_DIR.resolve()}")
    print(f" Labels: {LABELS_JSON.resolve()}")


if __name__ == "__main__":
    main()
