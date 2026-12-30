
import tensorflow as tf

from src.config import (
    MOBILENET_MODEL_PATH,
    OUTPUT_ROOT,
)

# Existing trained classifier head
HEAD_PATH = OUTPUT_ROOT / "models" / "mobilenetv2_feature_head.keras"

# New complete image-to-prediction model
PIPELINE_PATH = OUTPUT_ROOT / "models" / "mobilenetv2_feature_extraction.keras"


def build_pipeline():
    if not HEAD_PATH.exists():
        raise FileNotFoundError(HEAD_PATH)

    print("Loading trained classification head...")
    classifier_head = tf.keras.models.load_model(HEAD_PATH)

    print("Loading frozen MobileNetV2 backbone...")
    backbone = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
    )
    backbone.trainable = False

    inputs = tf.keras.Input(
        shape=(224, 224, 3),
        name="retinal_image",
    )

    # Match preprocessing used during feature extraction.
    x = tf.keras.layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1,
        name="mobilenet_preprocessing",
    )(inputs)

    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(
        name="global_average_pooling",
    )(x)

    outputs = classifier_head(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="MobileNetV2_DR_Detection",
    )

    model.save(PIPELINE_PATH)

    print("\nComplete pipeline saved:", PIPELINE_PATH)
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Total parameters:", model.count_params())
    print(
        "Trainable parameters:",
        sum(
            tf.keras.backend.count_params(w)
            for w in model.trainable_weights
        ),
    )

    return model


if __name__ == "__main__":
    build_pipeline()
