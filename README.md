# Improved Diabetic Retinopathy Detection System

A deep learning project exploring binary classification of retinal fundus images into **Diabetic Retinopathy (DR)** and **No Diabetic Retinopathy (No_DR)** using convolutional neural networks and transfer learning.

This repository contains a structured reimplementation and improvement of an academic project originally developed collaboratively in Autumn 2024. The current implementation introduces a cleaned dataset, reproducible training modules, an optimized MobileNetV2 feature-extraction pipeline, evaluation reports, and command-line inference.

> **Research and educational use only. This project is not clinically validated and must not be used to diagnose or make medical decisions.**

## Project Overview

Diabetic retinopathy is an eye disease associated with diabetes that can affect vision. This project investigates whether deep learning models can distinguish retinal fundus images labelled as DR from those labelled as No_DR.

The current implementation focuses on:

- Preparing a binary retinal image classification dataset.
- Developing a custom convolutional neural network baseline.
- Applying ImageNet-pretrained MobileNetV2 through transfer learning.
- Optimizing MobileNetV2 training using frozen-backbone feature extraction.
- Comparing model performance using validation metrics.
- Evaluating the selected model on a held-out test set.
- Providing single-image and batch prediction through a command-line interface.

## Dataset

The project uses retinal fundus images from the APTOS 2019 Blindness Detection dataset.

The original dataset contained 3,662 images organized into training, validation, and testing directories.

### Dataset preparation

The original image collection was audited before creating the current binary dataset.

The preparation process included:

1. Matching image filenames against diagnosis metadata.
2. Mapping diagnosis grade 0 to `No_DR`.
3. Mapping diagnosis grades 1–4 to `DR`.
4. Computing SHA-256 hashes to identify duplicate image contents.
5. Identifying duplicates across the original dataset splits.
6. Excluding duplicate groups with conflicting binary labels.
7. Retaining one deterministic representative for unambiguous duplicate groups.
8. Creating a new stratified 70/15/15 train, validation, and test split using random seed 42.

The resulting dataset contains **3,530 unique image contents**.

### Final dataset distribution

| Dataset split | No_DR | DR | Total |
|---|---:|---:|---:|
| Training | 1,257 | 1,214 | 2,471 |
| Validation | 269 | 260 | 529 |
| Test | 270 | 260 | 530 |
| **Total** | **1,796** | **1,734** | **3,530** |

Images are stored as 224 × 224 RGB PNG files.

The split manifest is stored locally at:

`data/aptos_binary/split_manifest.csv`

**Dataset limitation:** Patient identifiers were unavailable. Duplicate image contents were removed across splits, but patient-level separation cannot be guaranteed.

The original APTOS 2019 image collection is included in the Git repository under `ImageDirectories/`. The diagnosis metadata CSV (`train.csv`) must be obtained separately. The cleaned and processed binary dataset is generated locally under `data/aptos_binary/` using the dataset preparation module and is excluded from Git tracking.

Expected dataset structure:

```text
data/
└── aptos_binary/
    ├── train/
    │   ├── DR/
    │   └── No_DR/
    ├── val/
    │   ├── DR/
    │   └── No_DR/
    ├── test/
    │   ├── DR/
    │   └── No_DR/
    └── split_manifest.csv
```

## Models and Methodology

### 1. Custom CNN

A convolutional neural network trained from scratch as the baseline model.

Architecture components:

- Convolutional layers with 32, 64, and 128 filters.
- Max-pooling layers.
- Global average pooling.
- Dense classification layer.
- Dropout regularization.
- Sigmoid output for binary classification.

Input resolution: 128 × 128 RGB.

### 2. MobileNetV2 Feature Extraction

The primary model uses ImageNet-pretrained MobileNetV2 as a frozen feature extractor.

Architecture:

1. RGB image input at 224 × 224.
2. MobileNetV2-compatible input scaling.
3. Frozen ImageNet-pretrained MobileNetV2 backbone.
4. Global average pooling.
5. Dense classification head with 128 units.
6. Dropout regularization.
7. Sigmoid binary classification output.

The feature extractor generates deterministic 1,280-dimensional feature vectors for training and validation images. These features are cached locally, allowing the classification head to be trained independently without repeatedly executing the MobileNetV2 backbone.

The trained feature extractor and classification head are subsequently combined into a single image-to-prediction Keras model.

The test split is reserved for final evaluation and is not used for feature extraction, model training, or threshold selection.

### Model comparison

| Model | Training approach | Validation accuracy | Validation ROC-AUC |
|---|---|---:|---:|
| Custom CNN | Trained from scratch | 85.82% | 0.95820 |
| MobileNetV2 | Frozen backbone + trained classification head | 94.90% | 0.98532 |

The comparison is encouraging, but the training procedures are not identical: the Custom CNN uses online image augmentation, whereas the cached MobileNetV2 feature pipeline uses deterministic extracted features. Therefore, the difference should not be interpreted as a perfectly controlled architecture-only comparison.

## Final Evaluation Results

The MobileNetV2 feature-extraction pipeline was selected using validation performance.

A classification threshold of **0.30** was selected on the validation set and kept fixed for final test evaluation.

### Held-out test performance

| Metric | Result |
|---|---:|
| Test images | 530 |
| Accuracy | **96.23%** |
| ROC-AUC | **0.98822** |
| DR precision | **96.51%** |
| DR recall | **95.77%** |
| Specificity | **96.67%** |
| DR F1-score | **0.96139** |

### Test confusion matrix

| Actual / Predicted | No_DR | DR |
|---|---:|---:|
| No_DR | 261 | 9 |
| DR | 11 | 249 |

The model correctly classified 510 of the 530 test images.

These results represent performance on this particular held-out image dataset. They do not establish clinical effectiveness, generalization to other populations, or suitability for medical screening.

### Evaluation artefacts

Generated locally under `outputs/`:

- Validation and test classification reports in JSON.
- Confusion matrix plots.
- ROC curve plots.
- Model training history.
- Saved model checkpoints.
- Cached MobileNetV2 feature vectors.

Generated outputs are excluded from Git tracking.

## Repository Structure

```text
Improved-Diabetic-Retinopathy-Detection-System/
│
├── ImageDirectories/             # Original APTOS image collection
│
├── notebooks/
│   └── B2_MajorProject_Autumn2024.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── train.py
│   ├── extract_features.py
│   ├── train_features.py
│   ├── build_mobilenet_pipeline.py
│   ├── evaluate.py
│   ├── predict.py
│   └── prepare_dataset.py
│
├── tests/
│   └── test_prepare_dataset.py
│
├── data/                         # Generated processed dataset; not tracked
├── outputs/                      # Generated models, reports and plots; not tracked
│
├── .gitignore
├── requirements.txt
└── README.md
```

The original academic notebook is preserved separately from the current modular implementation. The `ImageDirectories/` folder contains the original image collection, while the processed dataset and generated model outputs are stored locally and excluded from Git tracking.

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Windows, Linux, or macOS
- Sufficient RAM and storage for TensorFlow and the retinal image dataset

The current development environment was tested with TensorFlow 2.22.1 on CPU.

### 1. Clone the repository

```bash
git clone https://github.com/KanavPradhan/Improved-Diabetic-Retinopathy-Detection-System.git

cd Improved-Diabetic-Retinopathy-Detection-System
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv

.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3.12 -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

### 4. Prepare the dataset

The original APTOS 2019 retinal fundus image collection is included in `ImageDirectories/`.

The APTOS 2019 diagnosis metadata CSV (`train.csv`) must be obtained separately.

#### Run the dataset audit

**Windows PowerShell:**

```powershell
.\.venv\Scripts\python.exe -m src.prepare_dataset --metadata-csv "path\to\train.csv"
```

**Linux / macOS:**

```bash
python -m src.prepare_dataset --metadata-csv "path/to/train.csv"
```

The script runs in dry-run mode by default. It validates the source images, identifies duplicates and conflicting records, and displays the proposed dataset distribution without creating or modifying files.

#### Generate the processed dataset

After reviewing the audit, run the command again with the `--materialize` flag.

**Windows PowerShell:**

```powershell
.\.venv\Scripts\python.exe -m src.prepare_dataset --metadata-csv "path\to\train.csv" --materialize
```

**Linux / macOS:**

```bash
python -m src.prepare_dataset --metadata-csv "path/to/train.csv" --materialize
```

The processed dataset is generated under `data/aptos_binary/`, including the `split_manifest.csv` file.

Optional arguments include `--source-dir` to specify the source image directory, `--output-dir` to specify the output directory, and `--seed` to set the random seed for reproducible splitting.

## Training

### Train the Custom CNN

```bash
python -m src.train --model cnn
```

### Run a MobileNetV2 end-to-end pilot

```bash
python -m src.train --model mobilenet --pilot
```

The pilot is intended for a quick feasibility check, not final model comparison.

### Extract MobileNetV2 features

```bash
python -m src.extract_features
```

### Train the feature classification head

```bash
python -m src.train_features
```

### Assemble the complete image-to-prediction model

```bash
python -m src.build_mobilenet_pipeline
```

The complete model is saved locally as:

`outputs/models/mobilenetv2_feature_extraction.keras`

## Model Evaluation

Evaluate on the validation split:

```bash
python -m src.evaluate --split validation
```

Evaluate on the test split:

```bash
python -m src.evaluate --split test
```

The evaluator uses the configured classification threshold of 0.30.

The test split should only be used for final evaluation after model selection and threshold selection have been completed.

## Prediction

The project includes a command-line inference module.

### Single-image prediction

```bash
python -m src.predict "path/to/retinal_image.png"
```

### Batch prediction

```bash
python -m src.predict "path/to/image1.png" "path/to/image2.png"
```

### Export predictions to JSON

```bash
python -m src.predict \
    "path/to/image1.png" \
    "path/to/image2.png" \
    --json-out outputs/reports/predictions.json
```

The prediction module:

- Loads the saved MobileNetV2 pipeline.
- Converts images to RGB.
- Resizes images to 224 × 224.
- Produces DR and No_DR scores.
- Applies the selected 0.30 classification threshold.
- Supports multiple images in one execution.
- Records invalid image paths and processing errors.
- Optionally exports results to JSON.

## Technologies Used

- Python 3.12
- TensorFlow / Keras
- MobileNetV2
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- XGBoost
- OpenPyXL
- Joblib

## Limitations and Future Work

### Current limitations

- The dataset is relatively small.
- Patient-level separation cannot be guaranteed.
- The model has not been externally validated on independent retinal datasets.
- The classification threshold is selected from validation performance, not clinical requirements.
- Model probability scores have not undergone calibration.
- The project is not clinically validated.
- The original academic notebook contains historical experiments that are not all independently reproducible.

### Potential future improvements

- External validation using independent retinal image datasets.
- Patient-level dataset separation where patient identifiers are available.
- Calibration analysis of model probability scores.
- More comprehensive error analysis and image-quality assessment.
- Explainability methods such as Grad-CAM.
- Comparison with additional architectures and controlled augmentation strategies.
- A lightweight user interface for research demonstrations.

## Testing

The project includes automated unit tests for the dataset preparation module. These tests cover metadata validation, image auditing, duplicate detection, representative selection, dataset splitting, and safe dataset materialization.

Run the test suite from the repository root.

**Windows PowerShell:**

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Linux / macOS:**

```bash
python -m unittest discover -s tests -v
```

All tests should pass before making changes to the dataset preparation pipeline.

## Original Academic Project

The original project was developed collaboratively as an academic major project in Autumn 2024.

The original notebook is retained at:

`notebooks/B2_MajorProject_Autumn2024.ipynb`

The current implementation is a structured reimplementation and improvement of that work. It should not be interpreted as an independently authored replacement for the original collaborative project.

The historical notebook reported a MobileNetV2 accuracy of 91.68%. That result has not been independently reproduced and is separate from the results reported for the current implementation.

## Disclaimer

This project is intended strictly for educational and research purposes.

It is not a medical device or clinically validated diagnostic system. Predictions must not be used as a substitute for professional medical advice, diagnosis, screening, or treatment.

## Author

**Kanav Pradhan**

GitHub: [@KanavPradhan](https://github.com/KanavPradhan)
