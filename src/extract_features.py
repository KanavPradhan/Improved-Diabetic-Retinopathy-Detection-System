import argparse
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models

from src.config import (
    TRAIN_DIR,
    VAL_DIR,
    MOBILENET_IMAGE_SIZE,
    MOBILENET_BATCH_SIZE,
    CLASS_NAMES,
    RANDOM_SEED,
    OUTPUT_ROOT,
    create_output_directories,
)

from src.data_loader import load_dataset


FEATURE_OUTPUT_DIR = OUTPUT_ROOT / "features"


def build_feature_extractor():
    """
    Build a frozen MobileNetV2 feature extractor.

    Input:
        RGB images with pixel values between 0 and 255.

    Output:
        1280-dimensional feature vectors.
    """

    inputs = layers.Input(
        shape=(*MOBILENET_IMAGE_SIZE, 3),
        name="retinal_image",
    )

    x = layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1.0,
        name="mobilenet_preprocessing",
    )(inputs)

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(*MOBILENET_IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )

    backbone.trainable = False

    x = backbone(
        x,
        training=False,
    )

    features = layers.GlobalAveragePooling2D(
        name="global_average_pooling",
    )(x)

    extractor = models.Model(
        inputs=inputs,
        outputs=features,
        name="MobileNetV2_Feature_Extractor",
    )

    return extractor


def extract_split_features(
    extractor,
    dataset,
    split_name,
):
    """Extract features and labels for one dataset split."""

    feature_batches = []
    label_batches = []

    total_images = 0

    print(f"\nExtracting {split_name} features...")

    for images, labels in dataset:

        batch_features = extractor(
            images,
            training=False,
        )

        feature_batches.append(
            batch_features.numpy().astype(np.float32)
        )

        label_batches.append(
            labels.numpy().reshape(-1).astype(np.int32)
        )

        total_images += int(images.shape[0])

    features = np.concatenate(
        feature_batches,
        axis=0,
    )

    labels = np.concatenate(
        label_batches,
        axis=0,
    )

    if not np.isfinite(features).all():
        raise ValueError(
            f"Non-finite features detected in {split_name}."
        )

    print("Images:", total_images)
    print("Feature shape:", features.shape)
    print("Label shape:", labels.shape)
    print("Feature range:",
          float(features.min()),
          "to",
          float(features.max()))

    return features, labels


def save_features(
    features,
    labels,
    split_name,
    force=False,
):
    """Save extracted features and labels."""

    FEATURE_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        FEATURE_OUTPUT_DIR
        / f"mobilenetv2_{split_name}_features.npz"
    )

    if output_path.exists() and not force:
        raise FileExistsError(
            f"Feature cache already exists: {output_path}\n"
            "Use --force to replace it."
        )

    np.savez_compressed(
        output_path,
        features=features,
        labels=labels,
    )

    print("Saved:", output_path)
    print(
        "File size (MB):",
        round(output_path.stat().st_size / (1024 * 1024), 2),
    )


def main(force=False):

    tf.keras.utils.set_random_seed(RANDOM_SEED)

    create_output_directories()

    print("========== MOBILENETV2 FEATURE EXTRACTION ==========")

    print("Image size:", MOBILENET_IMAGE_SIZE)
    print("Batch size:", MOBILENET_BATCH_SIZE)
    print("Classes:", CLASS_NAMES)

    print("\nBuilding feature extractor...")

    extractor = build_feature_extractor()

    print("Extractor output shape:", extractor.output_shape)
    print("Total parameters:", extractor.count_params())
    print("Trainable parameters:", len(extractor.trainable_weights))

    print("\nLoading training dataset...")

    train_dataset = load_dataset(
        directory=TRAIN_DIR,
        image_size=MOBILENET_IMAGE_SIZE,
        batch_size=MOBILENET_BATCH_SIZE,
        shuffle=False,
    )

    print("\nLoading validation dataset...")

    val_dataset = load_dataset(
        directory=VAL_DIR,
        image_size=MOBILENET_IMAGE_SIZE,
        batch_size=MOBILENET_BATCH_SIZE,
        shuffle=False,
    )

    start_time = time.perf_counter()

    train_features, train_labels = extract_split_features(
        extractor,
        train_dataset,
        "train",
    )

    val_features, val_labels = extract_split_features(
        extractor,
        val_dataset,
        "val",
    )

    save_features(
        train_features,
        train_labels,
        "train",
        force,
    )

    save_features(
        val_features,
        val_labels,
        "val",
        force,
    )

    elapsed = time.perf_counter() - start_time

    print("\n========== EXTRACTION SUMMARY ==========")
    print("Training images:", len(train_labels))
    print("Validation images:", len(val_labels))
    print("Feature dimensions:", train_features.shape[1])
    print("Elapsed time (seconds):", round(elapsed, 2))
    print("Test dataset: Not loaded or accessed.")
    print("\nFeature extraction completed successfully.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Extract frozen MobileNetV2 image features."
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing feature cache files.",
    )

    args = parser.parse_args()

    main(force=args.force)