import tensorflow as tf

from tensorflow.keras import layers, models

from src.config import (
    CNN_IMAGE_SIZE,
    MOBILENET_IMAGE_SIZE,
    NUM_CLASSES,
)

from src.preprocessing import (
    build_augmentation,
    preprocess_cnn,
    preprocess_mobilenet,
)


def compile_binary_model(model, learning_rate):
    """Compile a binary classification model."""

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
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


def build_custom_cnn():
    """
    Build a CNN classifier trained from scratch.
    """

    inputs = layers.Input(
        shape=(*CNN_IMAGE_SIZE, 3),
        name="retinal_image",
    )

    x = build_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255.0)(x)

    # Convolutional block 1
    x = layers.Conv2D(
        32, (3, 3), padding="same", activation="relu"
    )(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Convolutional block 2
    x = layers.Conv2D(
        64, (3, 3), padding="same", activation="relu"
    )(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Convolutional block 3
    x = layers.Conv2D(
        128, (3, 3), padding="same", activation="relu"
    )(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Feature extraction and classification
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        128,
        activation="relu",
    )(x)

    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="dr_probability",
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="Custom_CNN",
    )

    return compile_binary_model(
        model,
        learning_rate=1e-3,
    )


def build_mobilenetv2():
    """
    Build an ImageNet-pretrained MobileNetV2 classifier.

    The pretrained convolutional base is initially frozen.
    """

    inputs = layers.Input(
        shape=(*MOBILENET_IMAGE_SIZE, 3),
        name="retinal_image",
    )

    x = build_augmentation()(inputs)

    x = layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1.0,
        name="mobilenet_preprocessing",
    )(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*MOBILENET_IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )

    base_model.trainable = False

    x = base_model(
        x,
        training=False,
    )

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        128,
        activation="relu",
    )(x)

    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="dr_probability",
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="MobileNetV2_DR_Classifier",
    )

    model = compile_binary_model(
        model,
        learning_rate=1e-4,
    )

    return model, base_model


if __name__ == "__main__":

    from src.config import CNN_LEARNING_RATE

    print("========== BUILDING CUSTOM CNN ==========")

    cnn_model = build_custom_cnn()
    cnn_model.summary()

    print("\nCustom CNN parameters:")
    print("Total:", cnn_model.count_params())

    print("\n========== BUILDING MOBILENETV2 ==========")

    mobilenet_model, backbone = build_mobilenetv2()

    mobilenet_model.summary()

    print("\nMobileNetV2 parameters:")
    print("Total:", mobilenet_model.count_params())
    print("Backbone trainable:", backbone.trainable)

    print("\nModel construction completed.")
