from pathlib import Path
import json
import random

OUT_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

animals = [
    "dog", "cat", "horse", "cow", "elephant",
    "butterfly", "chicken", "sheep", "spider", "squirrel"
]

# Simple sentence templates (with {animal} placeholder)
templates = [
    "There is a {animal} in the picture.",
    "I think the image shows a {animal}.",
    "This photo contains a {animal}.",
    "The animal here is a {animal}.",
    "Looks like a {animal} to me.",
    "Is this a {animal}?",
]

def bio_tag(sentence: str, animal: str):
    """Very basic BIO tagging: mark the single token equal to 'animal' as B-ANIMAL."""
    tokens = sentence.split()
    tags = ["O"] * len(tokens)
    for i, tok in enumerate(tokens):
        # strip punctuation and compare in lowercase
        if tok.lower().strip(".,!?") == animal:
            tags[i] = "B-ANIMAL"
    return tokens, tags

def main(n_per_class=120, seed=42):
    random.seed(seed)
    data = []

    # Build examples: (tokens, BIO tags)
    for a in animals:
        for _ in range(n_per_class):
            s = random.choice(templates).format(animal=a)
            tokens, tags = bio_tag(s, a)
            data.append({"tokens": tokens, "tags": tags})

    random.shuffle(data)

    # 80/10/10 split
    n = len(data)
    train = data[: int(0.8 * n)]
    val   = data[int(0.8 * n): int(0.9 * n)]
    test  = data[int(0.9 * n):]

    for name, split in [("train", train), ("val", val), ("test", test)]:
        with open(OUT_DIR / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(split, f, ensure_ascii=False, indent=2)

    # Labels for BIO scheme (I-ANIMAL is unused here, but kept for completeness)
    labels = ["O", "B-ANIMAL", "I-ANIMAL"]
    with open(OUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)

    print(f"Saved splits and labels to: {OUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
