#
# Simple CNN classifier for Animals-10.
# - Loads images from folders via ImageDataGenerator
# - Small and readable CNN architecture
# - Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
# - Prints classification report and saves model + label map

from pathlib import Path
import json
import numpy as np

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from sklearn.metrics import classification_report


#  Config
PKG_ROOT   = Path(__file__).resolve().parent                 # .../Animal_NER_Classifier
DATA_DIR   = PKG_ROOT / "data" / "raw-img"                   # .../Animal_NER_Classifier/data/raw-img
OUT_DIR    = PKG_ROOT / "models"                             # .../Animal_NER_Classifier/models
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH  = OUT_DIR / "animal_cnn_best.keras"
LABELS_PATH = OUT_DIR / "labels.json"
IMG_SIZE = (128, 128)                     # resize all images to this size
BATCH_SIZE = 32
EPOCHS = 20                               # EarlyStopping will stop earlier if needed
LR = 1e-3
SEED = 42




#  Data generators
def build_data_generators():
    """
    train_gen — training data with light augmentations,
    val_gen   — validation data with only rescaling (no augmentations).
    """
    train_datagen = ImageDataGenerator(
        rescale=1./255,         # normalize pixels from [0..255] -> [0..1]
        validation_split=0.2,   # 20% for validation
        rotation_range=10,      # small random rotations
        width_shift_range=0.1,  # small horizontal shifts
        height_shift_range=0.1, # small vertical shifts
        horizontal_flip=True,   # random horizontal flip
        zoom_range=0.1,         # slight zoom
        brightness_range=(0.9, 1.1),  # slight brightness variation
    )

    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        directory=str(DATA_DIR),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",  # one-hot labels for multi-class
        subset="training",
        seed=SEED,
        shuffle=True,
    )

    val_gen = val_datagen.flow_from_directory(
        directory=str(DATA_DIR),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        seed=SEED,
        shuffle=False,  # keep order for correct evaluation/report
    )

    return train_gen, val_gen


#  Model
def build_model(num_classes: int):
    """

    [Conv2D(32) → MaxPool] → [Conv2D(64) → MaxPool] → Flatten → Dense(128) → Dense(num_classes)
    """
    model = Sequential([
        Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        Conv2D(32, 3, activation="relu"),
        MaxPooling2D(),

        Conv2D(64, 3, activation="relu"),
        MaxPooling2D(),

        Flatten(),
        Dense(128, activation="relu"),
        Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=Adam(LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


#  Train & evaluate
def main():
    print(f" Dataset: {DATA_DIR.resolve()}")

    # 4.1 Data
    train_gen, val_gen = build_data_generators()
    class_names = list(train_gen.class_indices.keys())
    num_classes = len(class_names)
    print(" Classes:", class_names)

    # Save class→index map for future inference
    with LABELS_PATH.open("w", encoding="utf-8") as f:
        json.dump(train_gen.class_indices, f, indent=2)

    # 4.2 Model
    model = build_model(num_classes)
    model.summary()

    # 4.3 Callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",      # can also monitor "val_loss"
            patience=3,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        )
    ]

    # 4.4 Train
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # 4.5 Evaluate & report
    val_gen.reset()
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    print(f"\n Validation — Loss: {val_loss:.4f} | Accuracy: {val_acc:.4f}")

    preds = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(preds, axis=1)
    y_true = val_gen.classes

    print("\n Classification report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    print(f"\n Best model saved to: {MODEL_PATH.resolve()}")
    print(f" Labels saved to: {LABELS_PATH.resolve()}")


if __name__ == "__main__":
    main()
