from __future__ import annotations
import argparse
from pathlib import Path

from .ner.infer_ner import get_animals, resolve_model_dir as _resolve_ner_dir
from .ner.infer_image import predict_image

def run_pipeline(text: str, image_path: Path, ner_model_dir: Path | None = None) -> dict:

    # ----- NER -----
    ner_dir = _resolve_ner_dir(ner_model_dir)
    animals_from_text = get_animals(text, ner_dir)

    # ----- CNN -----
    pred_label, pred_conf = predict_image(Path(image_path))


    agrees = (len(animals_from_text) == 0) or (pred_label in animals_from_text)
    decision = pred_label if agrees else f"{pred_label} (⚠️ conflicts with text: {sorted(animals_from_text)})"

    return {
        "text": text,
        "image": str(image_path),
        "ner_animals": sorted(animals_from_text),
        "cnn_label": pred_label,
        "cnn_conf": round(pred_conf, 3),
        "agrees": agrees,
        "final_decision": decision,
    }

def main():
    ap = argparse.ArgumentParser(description="Simple text+image pipeline")
    ap.add_argument("--text", required=True, help='e.g. "There is a cow in the picture."')
    ap.add_argument("--image", required=True, help="Path to an image file")
    ap.add_argument("--ner-model", default=None, help="(optional) path to NER model folder")
    args = ap.parse_args()

    result = run_pipeline(args.text, Path(args.image), Path(args.ner_model) if args.ner_model else None)


    print(f"Text animals (NER): {result['ner_animals']}")
    print(f"Image (CNN):        {result['cnn_label']}  (conf={result['cnn_conf']})")
    print(f"Agree?:             {result['agrees']}")
    print(f"Final decision:     {result['final_decision']}")

if __name__ == "__main__":
    main()
