import argparse
import json
import time

import tensorflow as tf

from src.config import (
    CNN_IMAGE_SIZE,
    CNN_BATCH_SIZE,
    CNN_EPOCHS,
    MOBILENET_IMAGE_SIZE,
    MOBILENET_BATCH_SIZE,
    MOBILENET_EPOCHS,
    CNN_MODEL_PATH,
    MOBILENET_MODEL_PATH,
    EARLY_STOPPING_PATIENCE,
    REDUCE_LR_PATIENCE,
    REDUCE_LR_FACTOR,
    MIN_LEARNING_RATE,
    TRAIN_DIR,
    VAL_DIR,
    create_output_directories,
)

from src.data_loader import load_dataset
from src.models import build_custom_cnn, build_mobilenetv2


def train_model(model_type: str, pilot: bool = False):

    tf.keras.utils.set_random_seed(42)

    create_output_directories()

    if model_type == "cnn":
        image_size = CNN_IMAGE_SIZE
        batch_size = CNN_BATCH_SIZE
        epochs = CNN_EPOCHS
        model = build_custom_cnn()
        model_path = CNN_MODEL_PATH

    elif model_type == "mobilenet":
        image_size = MOBILENET_IMAGE_SIZE
        batch_size = MOBILENET_BATCH_SIZE
        epochs = MOBILENET_EPOCHS
        model, _ = build_mobilenetv2()
        model_path = MOBILENET_MODEL_PATH

    else:
        raise ValueError(f"Unsupported model: {model_type}")

    train_ds = load_dataset(
        directory=TRAIN_DIR,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
    )

    val_ds = load_dataset(
        directory=VAL_DIR,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

    callbacks = []

    if pilot:
        epochs = 1
        steps_per_epoch = 10
        validation_steps = None

        print("\nPILOT MODE")
        print("Training batches:", steps_per_epoch)
        print("Validation batches:", validation_steps)
        print("No model checkpoint will be saved.")

    else:
        steps_per_epoch = None
        validation_steps = None

        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(model_path),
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

    print("\n========== TRAINING CONFIGURATION ==========")
    print("Model:", model_type)
    print("Image size:", image_size)
    print("Batch size:", batch_size)
    print("Epochs:", epochs)
    print("Pilot:", pilot)

    start_time = time.perf_counter()

    history = model.fit(
        train_ds,
        shuffle=False,
        validation_data=val_ds,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1,
    )

    elapsed = time.perf_counter() - start_time

    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    history_name = (
        f"{model_type}_pilot_history.json"
        if pilot
        else f"{model_type}_history.json"
    )

    history_path = (
        model_path.parent.parent / "reports" / history_name
    )

    history_path.parent.mkdir(parents=True, exist_ok=True)

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history_data, file, indent=4)

    print("\n========== TRAINING SUMMARY ==========")
    print("Elapsed time (seconds):", round(elapsed, 2))
    print("Completed epochs:", len(history.epoch))
    print("Final training loss:", history_data["loss"][-1])
    print("Final validation loss:", history_data["val_loss"][-1])
    print("Final validation AUC:", history_data["val_auc"][-1])
    print("History saved to:", history_path)

    if not pilot:
        print("Best model checkpoint:", model_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train the diabetic retinopathy classifiers."
    )

    parser.add_argument(
        "--model",
        choices=["cnn", "mobilenet"],
        required=True,
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run a short training pilot instead of full training.",
    )

    args = parser.parse_args()

    train_model(
        model_type=args.model,
        pilot=args.pilot,
    )
