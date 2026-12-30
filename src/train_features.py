import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models

from src.config import (
    RANDOM_SEED,
    OUTPUT_ROOT,
    EARLY_STOPPING_PATIENCE,
    REDUCE_LR_PATIENCE,
    REDUCE_LR_FACTOR,
    MIN_LEARNING_RATE,
    create_output_directories,
)


FEATURE_DIR = OUTPUT_ROOT / "features"
MODEL_DIR = OUTPUT_ROOT / "models"
REPORT_DIR = OUTPUT_ROOT / "reports"

TRAIN_FEATURES_PATH = (
    FEATURE_DIR / "mobilenetv2_train_features.npz"
)

VAL_FEATURES_PATH = (
    FEATURE_DIR / "mobilenetv2_val_features.npz"
)

MODEL_PATH = (
    MODEL_DIR / "mobilenetv2_feature_head.keras"
)

HISTORY_PATH = (
    REPORT_DIR / "mobilenetv2_feature_history.json"
)

LEARNING_RATE = 1e-3
BATCH_SIZE = 32
EPOCHS = 50


def load_features(path):
    """Load and validate cached features and labels."""

    if not path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {path}"
        )

    with np.load(path, allow_pickle=False) as data:
        features = data["features"].astype(np.float32)
        labels = data["labels"].astype(np.float32)

    if features.ndim != 2 or features.shape[1] != 1280:
        raise ValueError(
            f"Unexpected feature shape: {features.shape}"
        )

    if features.shape[0] != labels.shape[0]:
        raise ValueError(
            "Feature and label counts do not match."
        )

    if not np.isfinite(features).all():
        raise ValueError("Non-finite feature values detected.")

    if not set(np.unique(labels)).issubset({0.0, 1.0}):
        raise ValueError("Unexpected class labels detected.")

    return features, labels


def build_classification_head():
    """Build the trainable MobileNetV2 classification head."""

    inputs = layers.Input(
        shape=(1280,),
        name="mobilenet_features",
    )

    x = layers.Dense(
        128,
        activation="relu",
        name="classification_dense",
    )(inputs)

    x = layers.Dropout(
        0.4,
        name="classification_dropout",
    )(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="dr_probability",
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="MobileNetV2_Feature_Classifier",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    return model


def main():

    tf.keras.utils.set_random_seed(RANDOM_SEED)

    create_output_directories()

    print("========== FEATURE-BASED TRAINING ==========")

    print("\nLoading cached features...")

    train_features, train_labels = load_features(
        TRAIN_FEATURES_PATH
    )

    val_features, val_labels = load_features(
        VAL_FEATURES_PATH
    )

    print("Training feature shape:", train_features.shape)
    print("Validation feature shape:", val_features.shape)

    print("\nBuilding classification head...")

    model = build_classification_head()

    model.summary()

    print("\n========== TRAINING CONFIGURATION ==========")
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Input features:", 1280)
    print("Backbone training: No")
    print("Test dataset: Not accessed")

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=MIN_LEARNING_RATE,
            verbose=1,
        ),
    ]

    print("\nStarting classification-head training...")

    start_time = time.perf_counter()

    history = model.fit(
        train_features,
        train_labels,
        validation_data=(
            val_features,
            val_labels,
        ),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    elapsed = time.perf_counter() - start_time

    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    with open(
        HISTORY_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            history_data,
            file,
            indent=4,
        )

    best_epoch = (
        int(np.argmax(history_data["val_auc"])) + 1
    )

    print("\n========== TRAINING SUMMARY ==========")
    print("Elapsed time (seconds):", round(elapsed, 2))
    print("Completed epochs:", len(history.epoch))
    print("Best epoch:", best_epoch)
    print(
        "Best validation AUC:",
        round(max(history_data["val_auc"]), 5),
    )
    print(
        "Best validation accuracy:",
        round(history_data["val_accuracy"][best_epoch - 1], 5),
    )
    print(
        "Best validation loss:",
        round(history_data["val_loss"][best_epoch - 1], 5),
    )

    print("\nModel saved to:", MODEL_PATH)
    print("History saved to:", HISTORY_PATH)

    print("\nFeature-based training completed.")


if __name__ == "__main__":
    main()