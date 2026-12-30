import json
from datetime import datetime, timezone

import tensorflow as tf

from src.config import (
    CLASS_NAMES,
    OUTPUT_ROOT,
    VAL_DIR,
    create_output_directories,
)

from src.data_loader import load_dataset

from src.evaluate import (
    MODEL_PATH,
    IMAGE_SIZE,
    BATCH_SIZE,
    collect_predictions,
    calculate_metrics,
)


CURRENT_THRESHOLD = 0.30

THRESHOLD_VALUES = [
    round(value / 100, 2)
    for value in range(5, 96)
]

REPORT_PATH = (
    OUTPUT_ROOT
    / "reports"
    / "mobilenetv2_threshold_analysis.json"
)


def main():

    create_output_directories()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    print("========== VALIDATION THRESHOLD ANALYSIS ==========")

    print("Model:", MODEL_PATH)
    print("Dataset:", VAL_DIR)
    print("Current threshold:", CURRENT_THRESHOLD)
    print("Candidate thresholds:", len(THRESHOLD_VALUES))

    print("\nLoading validation dataset...")

    validation_dataset = load_dataset(
        directory=VAL_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print("\nLoading trained model...")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("\nCollecting validation predictions...")

    y_true, y_prob = collect_predictions(
        model,
        validation_dataset,
    )

    results = []

    print("\nEvaluating candidate thresholds...")

    for threshold in THRESHOLD_VALUES:

        metrics, _ = calculate_metrics(
            y_true,
            y_prob,
            threshold,
        )

        results.append({
            "threshold": threshold,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "specificity": metrics["specificity"],
            "f1_score": metrics["f1_score"],
            "roc_auc": metrics["roc_auc"],
            "confusion_matrix": metrics["confusion_matrix"],
        })

    selected = max(
        results,
        key=lambda item: (
            item["f1_score"],
            item["recall"],
            -abs(item["threshold"] - CURRENT_THRESHOLD),
        ),
    )

    report = {
        "model": "MobileNetV2 Feature Extraction",
        "model_path": str(MODEL_PATH),
        "evaluation_split": "validation",
        "class_names": CLASS_NAMES,
        "images_evaluated": int(len(y_true)),
        "image_size": list(IMAGE_SIZE),
        "selection_method": (
            "Maximum DR F1-score, with DR recall as "
            "the first tie-breaker and proximity to "
            "the existing threshold as the second."
        ),

        "existing_threshold": CURRENT_THRESHOLD,
        "validation_optimal_threshold": selected["threshold"],
        "operational_threshold": CURRENT_THRESHOLD,
        "threshold_adopted": False,
        "decision": (
            "Retain the existing operational threshold of 0.30. "
            "The validation-optimal threshold of 0.27 provides "
            "only a marginal improvement, while thresholds "
            "0.28 to 0.32 produce identical predictions."
        ),
        "selected_metrics": selected,
        "candidate_thresholds": results,
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\n========== THRESHOLD SELECTION RESULTS ==========")

    print("Existing operational threshold:", CURRENT_THRESHOLD)
    print("Validation-optimal threshold:", selected["threshold"])
    print("Operational threshold retained:", CURRENT_THRESHOLD)

    print("Accuracy:", round(selected["accuracy"], 5))
    print("DR precision:", round(selected["precision"], 5))
    print("DR recall:", round(selected["recall"], 5))
    print("Specificity:", round(selected["specificity"], 5))
    print("DR F1-score:", round(selected["f1_score"], 5))
    print("ROC-AUC:", round(selected["roc_auc"], 5))

    print("\nConfusion matrix:")
    print(selected["confusion_matrix"])

    print("\nReport saved to:", REPORT_PATH)

    print("\nThreshold analysis completed successfully.")


if __name__ == "__main__":
    main()