import tensorflow as tf

from pathlib import Path

from src.config import (
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
    CLASS_NAMES,
    RANDOM_SEED,
)


def load_dataset(
    directory: Path,
    image_size: tuple,
    batch_size: int,
    shuffle: bool = False,
):
    """
    Load a binary retinal image dataset from a directory.

    Expected structure:
        directory/
            No_DR/
            DR/

    Labels:
        No_DR = 0
        DR = 1
    """

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {directory}"
        )

    for class_name in CLASS_NAMES:
        class_directory = directory / class_name

        if not class_directory.is_dir():
            raise FileNotFoundError(
                f"Missing class directory: {class_directory}"
            )

        if not any(class_directory.glob("*.png")):
            raise ValueError(
                f"No PNG images found in: {class_directory}"
            )

    dataset = tf.keras.utils.image_dataset_from_directory(
        directory=str(directory),
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=shuffle,
        seed=RANDOM_SEED if shuffle else None,
        interpolation="bilinear",
    )

    options = tf.data.Options()
    options.experimental_deterministic = True

    dataset = dataset.with_options(options)

    dataset = dataset.prefetch(
        buffer_size=tf.data.AUTOTUNE
    )

    return dataset


def load_all_datasets(
    image_size: tuple,
    batch_size: int,
):
    """
    Load training, validation and testing datasets.
    """

    train_dataset = load_dataset(
        directory=TRAIN_DIR,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
    )

    val_dataset = load_dataset(
        directory=VAL_DIR,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

    test_dataset = load_dataset(
        directory=TEST_DIR,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_dataset, val_dataset, test_dataset


def inspect_dataset(dataset, dataset_name: str):
    """
    Print basic information about a loaded dataset.
    """

    total_images = 0
    class_counts = {name: 0 for name in CLASS_NAMES}

    for images, labels in dataset:
        total_images += int(images.shape[0])

        label_values = labels.numpy().reshape(-1).astype(int)

        for label in label_values:
            class_counts[CLASS_NAMES[label]] += 1

    print(f"\n========== {dataset_name.upper()} ==========")
    print("Total images:", total_images)

    for class_name, count in class_counts.items():
        print(f"{class_name}: {count}")

    return total_images, class_counts


if __name__ == "__main__":

    from src.config import (
        CNN_IMAGE_SIZE,
        CNN_BATCH_SIZE,
    )

    print("Loading dataset for CNN configuration...")

    train_ds, val_ds, test_ds = load_all_datasets(
        image_size=CNN_IMAGE_SIZE,
        batch_size=CNN_BATCH_SIZE,
    )

    inspect_dataset(train_ds, "Training")
    inspect_dataset(val_ds, "Validation")
    inspect_dataset(test_ds, "Testing")

    images, labels = next(iter(train_ds))

    print("\n========== BATCH VALIDATION ==========")
    print("Image batch shape:", images.shape)
    print("Image data type:", images.dtype)
    print("Pixel range:", float(tf.reduce_min(images)),
          "to", float(tf.reduce_max(images)))
    print("Label batch shape:", labels.shape)
    print("Unique labels:", sorted(
        set(labels.numpy().reshape(-1).astype(int).tolist())
    ))
