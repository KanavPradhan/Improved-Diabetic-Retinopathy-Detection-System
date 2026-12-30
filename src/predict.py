
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import CLASS_NAMES, OUTPUT_ROOT


MODEL_PATH = (
    OUTPUT_ROOT
    / "models"
    / "mobilenetv2_feature_extraction.keras"
)

IMAGE_SIZE = (224, 224)
THRESHOLD = 0.30


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(image_path):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if not image_path.is_file():
        raise ValueError(
            f"Path is not a file: {image_path}"
        )

    try:
        image = tf.keras.utils.load_img(
            image_path,
            color_mode="rgb",
            target_size=IMAGE_SIZE,
            interpolation="bilinear",
        )

        image_array = tf.keras.utils.img_to_array(image)

    except Exception as exc:
        raise ValueError(
            f"Could not read image '{image_path}': {exc}"
        ) from exc

    if image_array.shape != (224, 224, 3):
        raise ValueError(
            f"Unexpected image shape: {image_array.shape}"
        )

    if not np.isfinite(image_array).all():
        raise ValueError(
            "Image contains non-finite pixel values."
        )

    return image_array.astype(np.float32)


def predict_images(model, image_paths):
    valid_images = []
    valid_paths = []
    errors = []

    for image_path in image_paths:
        try:
            image_array = preprocess_image(image_path)
            valid_images.append(image_array)
            valid_paths.append(Path(image_path))

        except (FileNotFoundError, ValueError) as exc:
            errors.append({
                "image": str(image_path),
                "error": str(exc),
            })

    if not valid_images:
        return [], errors

    image_batch = np.stack(valid_images, axis=0)

    probabilities = model.predict(
        image_batch,
        verbose=0,
    ).reshape(-1)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Model returned non-finite predictions."
        )

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError(
            "Model returned probabilities outside [0, 1]."
        )

    results = []

    for image_path, dr_probability in zip(
        valid_paths,
        probabilities,
    ):
        dr_probability = float(dr_probability)

        predicted_index = (
            1 if dr_probability >= THRESHOLD else 0
        )

        results.append({
            "image": str(image_path.resolve()),
            "predicted_class": CLASS_NAMES[predicted_index],
            "dr_probability": dr_probability,
            "no_dr_probability": 1.0 - dr_probability,
            "threshold": THRESHOLD,
        })

    return results, errors


def save_json(results, errors, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "model": "MobileNetV2 Feature Extraction",
        "model_path": str(MODEL_PATH),
        "threshold": THRESHOLD,
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "results": results,
        "errors": errors,
        "successful_predictions": len(results),
        "failed_predictions": len(errors),
    }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Predict diabetic retinopathy classification "
            "from one or more retinal fundus images."
        )
    )

    parser.add_argument(
        "images",
        type=Path,
        nargs="+",
        help="One or more retinal image paths.",
    )

    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save prediction results as JSON.",
    )

    args = parser.parse_args()

    try:
        print("Loading MobileNetV2 pipeline...")
        model = load_model()

        print(
            f"Processing {len(args.images)} image(s)..."
        )

        results, errors = predict_images(
            model,
            args.images,
        )

        print("\n========== PREDICTION RESULTS ==========")

        for result in results:
            print("\nImage:", result["image"])
            print("Predicted class:", result["predicted_class"])
            print(
                "DR probability:",
                f'{result["dr_probability"]:.4%}',
            )
            print(
                "No_DR probability:",
                f'{result["no_dr_probability"]:.4%}',
            )
            print("Threshold:", result["threshold"])

        if errors:
            print("\n========== INPUT ERRORS ==========")

            for error in errors:
                print("Image:", error["image"])
                print("Error:", error["error"])

        print("\n========== SUMMARY ==========")
        print("Successful predictions:", len(results))
        print("Failed predictions:", len(errors))

        if args.json_out is not None:
            output_path = save_json(
                results,
                errors,
                args.json_out,
            )
            print("\nJSON report saved:", output_path)

        print(
            "\nResearch/educational output only. "
            "This model is not clinically validated "
            "and must not be used as a medical diagnosis."
        )

        if errors:
            sys.exit(1)

    except (FileNotFoundError, ValueError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
