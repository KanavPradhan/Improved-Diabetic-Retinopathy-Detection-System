# Improved Diabetic Retinopathy Detection System

A deep learning and machine learning project exploring automated classification of retinal fundus images into two categories: **Diabetic Retinopathy (DR)** and **No Diabetic Retinopathy (No_DR)**.

The project compares convolutional neural networks, transfer learning, and traditional machine learning approaches using a labelled retinal image dataset.

## Project Overview

Diabetic retinopathy is an eye condition associated with diabetes. This project explores image-based classification techniques that can distinguish retinal images labelled as DR from those labelled as No_DR.

The project was developed as an academic major project and includes experimentation with multiple models.

## Dataset

The repository contains 3,662 retinal fundus images organised into training, validation, and testing splits.

| Dataset split | DR | No_DR | Total |
|---|---:|---:|---:|
| Training | 1,223 | 1,189 | 2,412 |
| Validation | 372 | 361 | 733 |
| Testing | 262 | 255 | 517 |
| **Total** | **1,857** | **1,805** | **3,662** |

The dataset is approximately balanced between the two classes.

### Dataset structure

```text
ImageDirectories/
├── train/
│   ├── DR/
│   └── No_DR/
├── val/
│   ├── DR/
│   └── No_DR/
└── test/
    ├── DR/
    └── No_DR/

```

## Repository Structure

```text
Improved-Diabetic-Retinopathy-Detection-System/
├── ImageDirectories/
│   ├── train/
│   ├── val/
│   └── test/
├── notebooks/
│   └── B2_MajorProject_Autumn2024.ipynb
├── .gitignore
├── README.md
└── requirements.txt

```

## Models and Techniques

The notebook explores:

- **Custom CNN:** A convolutional neural network developed for retinal image classification.
- **MobileNetV2:** Transfer learning using ImageNet-pretrained weights.
- **Random Forest:** A traditional machine learning classification approach.
- **Support Vector Machine (SVM):** Classification using a support vector machine.
- **XGBoost:** Gradient-boosted decision trees.

Additional techniques include image preprocessing, data augmentation, model evaluation, and visualisation.

## Reported Results

The original notebook records a test accuracy of **91.68% for MobileNetV2** on the 517-image test split.

This result is reported in the notebook and has not been independently reproduced.

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- XGBoost
- OpenPyXL
- Joblib
- Jupyter Notebook / Google Colab

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Jupyter Notebook, JupyterLab, or Visual Studio Code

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

### 4. Open the notebook

Open:

`notebooks/B2_MajorProject_Autumn2024.ipynb`

To install and launch Jupyter Notebook:

```bash
python -m pip install notebook
python -m notebook
```

**Note:** The original notebook was developed with Google Colab workflows and contains Google Drive-specific mounting and file paths. These references need to be adapted before running locally. Installing dependencies alone does not guarantee that every notebook cell will execute without modification.

## Limitations

- This is an academic classification experiment, not a clinically validated diagnostic system.
- The reported accuracy has not been independently reproduced.
- Model performance may vary with image quality, dataset characteristics, preprocessing, and evaluation methodology.
- Independent validation and professional medical evaluation would be necessary before considering real-world clinical application.

## Disclaimer

This project is intended for educational and research purposes only. It must not be used as a substitute for professional medical advice, diagnosis, or treatment.

## Author

**Kanav Pradhan**

GitHub: [@KanavPradhan](https://github.com/KanavPradhan)
