import tensorflow as tf

from tensorflow.keras import layers

from src.config import (
    ROTATION_FACTOR,
    ZOOM_FACTOR,
    CONTRAST_FACTOR,
)


def build_augmentation():
    """
    Create conservative augmentation for retinal fundus images.

    Augmentation is active only during model training.
    """

    augmentation = tf.keras.Sequential(
        [
            layers.RandomRotation(
                factor=ROTATION_FACTOR,
                fill_mode="reflect",
            ),

            layers.RandomZoom(
                height_factor=(-ZOOM_FACTOR, ZOOM_FACTOR),
                width_factor=(-ZOOM_FACTOR, ZOOM_FACTOR),
                fill_mode="reflect",
            ),

            layers.RandomContrast(
                factor=CONTRAST_FACTOR,
            ),
        ],
        name="retinal_image_augmentation",
    )

    return augmentation


def preprocess_cnn(images):
    """
    Scale RGB images from [0, 255] to [0, 1].
    """

    images = tf.cast(images, tf.float32)

    return images / 255.0


def preprocess_mobilenet(images):
    """
    Apply MobileNetV2-specific preprocessing.

    Converts pixel values from [0, 255] to [-1, 1].
    """

    images = tf.cast(images, tf.float32)

    return tf.keras.applications.mobilenet_v2.preprocess_input(
        images
    )


if __name__ == "__main__":

    from src.config import (
        CNN_IMAGE_SIZE,
        CNN_BATCH_SIZE,
    )

    from src.data_loader import load_dataset, TRAIN_DIR

    print("Loading a sample batch...")

    dataset = load_dataset(
        directory=TRAIN_DIR,
        image_size=CNN_IMAGE_SIZE,
        batch_size=CNN_BATCH_SIZE,
        shuffle=False,
    )

    images, labels = next(iter(dataset))

    print("\n========== ORIGINAL IMAGES ==========")
    print("Shape:", images.shape)
    print("Range:",
          float(tf.reduce_min(images)),
          "to",
          float(tf.reduce_max(images)))

    cnn_images = preprocess_cnn(images)

    print("\n========== CNN PREPROCESSING ==========")
    print("Shape:", cnn_images.shape)
    print("Range:",
          float(tf.reduce_min(cnn_images)),
          "to",
          float(tf.reduce_max(cnn_images)))

    mobilenet_images = preprocess_mobilenet(images)

    print("\n========== MOBILENETV2 PREPROCESSING ==========")
    print("Shape:", mobilenet_images.shape)
    print("Range:",
          float(tf.reduce_min(mobilenet_images)),
          "to",
          float(tf.reduce_max(mobilenet_images)))

    augmentation = build_augmentation()

    augmented_images = augmentation(
        images,
        training=True,
    )

    print("\n========== AUGMENTATION ==========")
    print("Output shape:", augmented_images.shape)
    print("Output data type:", augmented_images.dtype)
    print("All outputs finite:",
          bool(tf.reduce_all(tf.math.is_finite(augmented_images))))

    print("\nPreprocessing checks completed.")
