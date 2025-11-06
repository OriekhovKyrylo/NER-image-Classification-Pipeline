from __future__ import annotations
import argparse
from pathlib import Path
from typing import Set
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification

# Set of animal words we care about in the final result.
ANIMAL_WORDS = {
    "dog", "cat", "cow", "horse", "sheep",
    "elephant", "chicken", "butterfly", "spider", "squirrel"
}

# Files that must exist inside a locally saved 🤗 Transformers model folder.
REQUIRED_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.txt",
    "special_tokens_map.json",
]


def ensure_local_model_dir(model_dir: Path) -> None:
    """
    Validate that `model_dir` looks like a proper local Transformers model:
    - the folder exists
    - all REQUIRED_FILES are present
    Raises FileNotFoundError with a helpful message otherwise.
    """
    if not model_dir.exists():
        raise FileNotFoundError(f"Model folder not found: {model_dir}")
    missing = [f for f in REQUIRED_FILES if not (model_dir / f).exists()]
    if missing:
        listing = "\n".join(p.name for p in model_dir.iterdir())
        raise FileNotFoundError(
            f"Missing files in '{model_dir}': {missing}\nListing:\n{listing}"
        )


def resolve_model_dir(cli_path: Path | None) -> Path:
    """
    Decide which model folder to use:
    1) If user passed --model, try that path.
    2) Fallback to '<this_script_dir>/outputs/ner_distilbert'.
    3) If user passed a relative path, also try it as absolute from cwd.

    Returns the first valid folder that passes `ensure_local_model_dir`.
    Raises FileNotFoundError if none work.
    """
    candidates = []
    if cli_path:
        candidates.append(cli_path)

    # Fallback: a default 'outputs/ner_distilbert' next to this script.
    here = Path(__file__).resolve().parent
    candidates.append(here / "outputs" / "ner_distilbert")

    # Also try absolute version of a relative CLI path.
    if cli_path and not cli_path.is_absolute():
        candidates.append(Path.cwd() / cli_path)

    for c in candidates:
        c = c.resolve()
        try:
            ensure_local_model_dir(c)
            return c
        except FileNotFoundError:
            continue

    # If nothing worked, tell the user what we tried.
    raise FileNotFoundError(
        "Could not locate a valid model folder.\nTried:\n"
        + "\n".join(str(p.resolve()) for p in candidates)
    )


def get_animals(text: str, model_dir: Path) -> Set[str]:
    """
    Run a local token-classification pipeline over the input `text`
    using the model in `model_dir`. We aggregate sub-tokens and
    keep only entities labeled as some '*ANIMAL*'.

    Returns a set of lowercase animal words intersected with ANIMAL_WORDS
    (so any unknown words are dropped).
    """
    tok = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, use_fast=True, trust_remote_code=False
    )
    mdl = AutoModelForTokenClassification.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    nlp = pipeline(
        "token-classification",
        model=mdl,
        tokenizer=tok,
        aggregation_strategy="simple",  # merge subword pieces
        device=-1,  # CPU; change to 0 for GPU if available
    )
    ents = nlp(text)

    # Keep only detected words that have "ANIMAL" in their entity group,
    # normalize to lowercase, and intersect with our known list.
    return {e.get("word", "").lower() for e in ents if "ANIMAL" in e.get("entity_group", "")} & ANIMAL_WORDS


def main():
    """
    CLI entry:
      --text  : input sentence to extract animal names from
      --model : optional path to a local model folder (otherwise use fallback)
    Prints sorted list of detected animals.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument(
        "--model",
        default=None,
        help="Path to folder with config.json/model.safetensors/tokenizer files",
    )
    args = ap.parse_args()

    model_dir = resolve_model_dir(Path(args.model) if args.model else None)
    print(sorted(get_animals(args.text, model_dir)))


if __name__ == "__main__":
    main()
