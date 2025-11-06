# Task 2 — Animal NER + Image Classification Pipeline

## A small project that combines NLP (named entity recognition) and Computer Vision (image classification) to check whether a user’s text about an animal matches the content of an image.

## 1)Project structure
``` Task2_Animals_NER_CV/
├─ Animal_NER_Classifier/
│  ├─ __init__.py
│  ├─ pipeline.py                 # glue script: text + image → boolean decision
│  ├─ train_cnn.py                # train simple Keras CNN on Animals-10
│  ├─ infer_image.py              # predict class for a single image using the CNN
│  └─ ner/
│     ├─ __init__.py
│     ├─ train_ner.py            # fine-tune DistilBERT on synthetic “animal” phrases
│     ├─ infer_ner.py            # extract animal words from text with the NER model
│     └─ outputs/
│        └─ ner_animals_model/   # saved tokenizer + model files (created after training)
├─ models/
│  ├─ animal_cnn_best.keras      # best CNN checkpoint (created after training)
│  └─ labels.json                # class→index mapping for the CNN
├─ data/
│  └─ raw/
│     └─ animals10/              # dataset root (10 folders = 10 classes)
├─ notebooks/
│  └─ EDA.ipynb                  # quick exploratory data analysis
└─ requirements.txt 
```

## 2) Environment & installation
```python -m venv .venv```

```.\.venv\Scripts\activate```

```pip install --upgrade pip```

```pip install -r requirements.txt```

Tested with Python 3.x, TensorFlow 2.20+, PyTorch (CPU), transformers, and datasets

## 3)Dataset
Download / prepare Animals-10 and place it under:

Task2_Animals_NER_CV/data/raw/animals10/
The CNN loader expects exactly one folder per class, images inside
If your folders are not in English (e.g., Italian labels) or contain variants, normalize them:

``` python -m Animal_NER_Classifier.scripts.normalize_label --root "Animal_NER_Classifier\data\raw-img"```

## 4) Training
### 4.1 NER (text)
Fine-tunes DistilBERT on synthetic sentences like “there is a cat in the picture”

```python -m Animal_NER_Classifier.ner.train_ner```

This creates:
```
Animal_NER_Classifier/ner/outputs/ner_animals_model/
  config.json
  model.safetensors
  tokenizer_config.json
  tokenizer.json
  vocab.txt
  special_tokens_map.json
```
### 4.2 Image classifier (CNN)
Trains a small Keras CNN on Animals-10.

```python -m Animal_NER_Classifier.train_cnn```

This creates:
```
models/animal_cnn_best.keras
models/labels.json
```
## 5) Inference
### 5.1 NER only
```
python -m Animal_NER_Classifier.ner.infer_ner --text "There is a cow in the picture."
```
Example output: ['cow']
```
python -m Animal_NER_Classifier.ner.infer_image --image "E:\ds_fresh\cnn_ner_test_task\Animal_NER_Classifier\data\raw-img\horse\OIP---MGqQIhmz3OEPYP-46_xwHaFj.jpeg"
```
Example output:  Pred: horse (conf=0.837)
## 6) Full pipeline (text + image → boolean)
```
python -m Animal_NER_Classifier.pipeline --text "There is a cow in the picture." --image "Animal_NER_Classifier\data\raw-img\horse\OIP---MGqQIhmz3OEPYP-46_xwHaFj.jpeg"

```
```python -m Animal_NER_Classifier.pipeline --text "There is a cow in the picture." --image "Animal_NER_Classifier\data\raw-img\horse\OIP---MGqQIhmz3OEPYP-46_xwHaFj.jpeg"```

# What’s inside the code 

train_ner.py: builds tiny synthetic dataset → tokenization + label alignment → trains DistilBERT (PyTorch) → saves model & tokenizer

infer_ner.py: loads the saved model & tokenizer, returns a Python list of animal words found in text

train_cnn.py: ImageDataGenerator with light augmentations → small CNN → callbacks (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint)

infer_image.py: loads Keras model, resizes/normalizes image, prints predicted class + confidence

pipeline.py: glue function. Calls NER on text + CNN on image; prints both and returns the final boolean decision

# Requirements

All libraries are listed in requirements.txt. Install with:
```
pip install -r requirements.txt
```