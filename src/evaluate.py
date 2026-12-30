
import argparse
import json
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    CLASS_NAMES,
    OUTPUT_ROOT,
    VAL_DIR,
    TEST_DIR,
    create_output_directories,
)
from src.data_loader import load_dataset


MODEL_PATH = (
    OUTPUT_ROOT
    / "models"
    / "mobilenetv2_feature_extraction.keras"
)

THRESHOLD = 0.30
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16


def collect_predictions(model, dataset):
    all_labels = []
    all_probabilities = []

    for images, labels in dataset:
        probabilities = model.predict(
            images,
            verbose=0,
        ).reshape(-1)

        all_labels.extend(
            labels.numpy().reshape(-1).astype(int)
        )
        all_probabilities.extend(probabilities)

    y_true = np.asarray(all_labels, dtype=int)
    y_prob = np.asarray(all_probabilities, dtype=float)

    if len(y_true) == 0:
        raise ValueError("The evaluation dataset is empty.")

    if not np.isfinite(y_prob).all():
        raise ValueError("Predictions contain non-finite values.")

    if np.any((y_prob < 0) | (y_prob > 1)):
        raise ValueError("Predictions fall outside the [0, 1] range.")

    return y_true, y_prob


def calculate_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    specificity = (
        float(tn / (tn + fp))
        if (tn + fp) > 0
        else 0.0
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "threshold": float(threshold),
        "images_evaluated": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(report["DR"]["precision"]),
        "recall": float(report["DR"]["recall"]),
        "specificity": specificity,
        "f1_score": float(report["DR"]["f1-score"]),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "classification_report": report,
    }

    return metrics, y_pred


def save_confusion_matrix(y_true, y_pred, output_path, split_name):
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(matrix, interpolation="nearest")
    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title=f"{split_name.title()} Confusion Matrix (Threshold = {THRESHOLD:.2f})",
    )

    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_roc_curve(y_true, y_prob, output_path, split_name):
    false_positive_rate, true_positive_rate, _ = roc_curve(
        y_true,
        y_prob,
    )

    auc_value = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"MobileNetV2 (AUC = {auc_value:.4f})",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier",
    )

    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=f"{split_name.title()} ROC Curve",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )

    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the MobileNetV2 DR detection model."
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
        help="Dataset split to evaluate. Defaults to validation.",
    )

    args = parser.parse_args()
    split_name = args.split

    dataset_dir = (
        VAL_DIR if split_name == "validation" else TEST_DIR
    )

    create_output_directories()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    print("Evaluation split:", split_name.upper())
    print("Model:", MODEL_PATH)
    print("Threshold:", THRESHOLD)

    print("\nLoading evaluation dataset...")

    evaluation_dataset = load_dataset(
        directory=dataset_dir,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print("\nLoading complete MobileNetV2 pipeline...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Collecting predictions...")

    y_true, y_prob = collect_predictions(
        model,
        evaluation_dataset,
    )

    metrics, y_pred = calculate_metrics(
        y_true,
        y_prob,
        THRESHOLD,
    )

    report_dir = OUTPUT_ROOT / "reports"
    plots_dir = OUTPUT_ROOT / "plots"

    report_path = (
        report_dir / f"mobilenetv2_{split_name}_report.json"
    )

    confusion_path = (
        plots_dir
        / f"mobilenetv2_{split_name}_confusion_matrix.png"
    )

    roc_path = (
        plots_dir / f"mobilenetv2_{split_name}_roc.png"
    )

    report = {
        "model": "MobileNetV2 Feature Extraction",
        "model_path": str(MODEL_PATH),
        "evaluation_split": split_name,
        "class_names": CLASS_NAMES,
        "image_size": list(IMAGE_SIZE),
        "threshold": THRESHOLD,
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "metrics": metrics,
    }

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    save_confusion_matrix(
        y_true,
        y_pred,
        confusion_path,
        split_name,
    )

    save_roc_curve(
        y_true,
        y_prob,
        roc_path,
        split_name,
    )

    print(f"\n========== {split_name.upper()} EVALUATION ==========")
    print("Images:", metrics["images_evaluated"])
    print("Threshold:", metrics["threshold"])
    print("Accuracy:", round(metrics["accuracy"], 5))
    print("ROC-AUC:", round(metrics["roc_auc"], 5))
    print("DR precision:", round(metrics["precision"], 5))
    print("DR recall:", round(metrics["recall"], 5))
    print("Specificity:", round(metrics["specificity"], 5))
    print("DR F1-score:", round(metrics["f1_score"], 5))

    print("\nConfusion matrix:")
    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        )
    )

    print("\n========== SAVED OUTPUTS ==========")
    print("Report:", report_path)
    print("Confusion matrix:", confusion_path)
    print("ROC curve:", roc_path)

    print(f"\n{split_name.title()} evaluation completed successfully.")


if __name__ == "__main__":
    main()
