
# Goal: load a saved Keras CNN model and predict the animal class for a single image
# Files it expects:
#   - models/animal_cnn_best.keras   (the trained model)
#   - models/labels.json             (mapping from class name -> index)
#
# Usage example
#   python Animal_NER_Classifier/ner/infer_image.py --image "path/to/image.jpg"

from pathlib import Path
import json
import argparse
import numpy as np
from PIL import Image
import tensorflow as tf

#  Paths (relative to package folder)
# PKG_ROOT points to: .../Animal_NER_Classifier
PKG_ROOT = Path(__file__).resolve().parents[1]

# Model folder: .../Animal_NER_Classifier/models
MODEL_DIR = PKG_ROOT / "models"

# Full paths to model and labels
MODEL_PATH = MODEL_DIR / "animal_cnn_best.keras"
LABELS_PATH = MODEL_DIR / "labels.json"

# Image size used during training (must match training script)
IMG_SIZE = (128, 128)


def load_model_and_labels():
    """
    Load the trained Keras model and the class index mapping.
    labels.json is expected to be: {"cat": 0, "dog": 1, ...}
    We invert it to get index -> class name.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Labels not found: {LABELS_PATH}")

    # Load keras model from disk
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load mapping class_name -> index
    with LABELS_PATH.open("r", encoding="utf-8") as f:
        class_to_idx = json.load(f)

    # Invert to index -> class_name for easy lookup after argmax
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    return model, idx_to_class


def preprocess_image(image_path: Path) -> np.ndarray:
    """
    Open image, convert to RGB, resize to the model input size,
    scale pixels to [0, 1], and add batch dimension.
    Returns: numpy array with shape (1, H, W, 3).
    """
    img = Image.open(image_path).convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32) / 255.0  # scale to [0, 1]
    arr = np.expand_dims(arr, axis=0)                # add batch dim -> (1, H, W, 3)
    return arr


def predict_image(image_path: Path) -> tuple[str, float]:
    """
    Run model inference on a single image.
    Returns:
      (predicted_label, confidence_score)
    """
    model, idx_to_class = load_model_and_labels()

    # Prepare the image for the model
    x = preprocess_image(image_path)

    # Model outputs probabilities for each class -> shape (1, num_classes)
    probs = model.predict(x, verbose=0)[0]  # take first (and only) item -> (num_classes,)

    # Take the index with the highest probability
    pred_idx = int(np.argmax(probs))

    # Convert index back to class name
    pred_label = idx_to_class[pred_idx]

    # Confidence is the probability at the predicted index
    pred_conf = float(probs[pred_idx])
    return pred_label, pred_conf


def main():
    """
    Parse CLI args, check the image exists, run prediction, print result.
    """
    parser = argparse.ArgumentParser(description="Image classification inference (animals).")
    parser.add_argument("--image", required=True, help="Path to an image file")
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    label, conf = predict_image(img_path)
    # One-line, simple output (good for piping or logs)
    print(f"{label} {conf:.3f}")


if __name__ == "__main__":
    main()
