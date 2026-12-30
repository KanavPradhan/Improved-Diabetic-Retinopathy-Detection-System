from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_ROOT / "data" / "aptos_binary"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

MODEL_OUTPUT_DIR = OUTPUT_ROOT / "models"
PLOT_OUTPUT_DIR = OUTPUT_ROOT / "plots"
REPORT_OUTPUT_DIR = OUTPUT_ROOT / "reports"

# ============================================================
# DATASET CONFIGURATION
# ============================================================

CLASS_NAMES = ["No_DR", "DR"]

CLASS_TO_INDEX = {
    "No_DR": 0,
    "DR": 1,
}

NUM_CLASSES = 2
RANDOM_SEED = 42

TRAIN_DIR = DATASET_ROOT / "train"
VAL_DIR = DATASET_ROOT / "val"
TEST_DIR = DATASET_ROOT / "test"

# ============================================================
# CUSTOM CNN CONFIGURATION
# ============================================================

CNN_IMAGE_SIZE = (128, 128)
CNN_BATCH_SIZE = 16
CNN_EPOCHS = 20
CNN_LEARNING_RATE = 1e-3

# ============================================================
# MOBILENETV2 CONFIGURATION
# ============================================================

MOBILENET_IMAGE_SIZE = (224, 224)
MOBILENET_BATCH_SIZE = 8
MOBILENET_EPOCHS = 15
MOBILENET_LEARNING_RATE = 1e-4

# ============================================================
# TRAINING CALLBACK CONFIGURATION
# ============================================================

EARLY_STOPPING_PATIENCE = 5
REDUCE_LR_PATIENCE = 2
REDUCE_LR_FACTOR = 0.2
MIN_LEARNING_RATE = 1e-7

# ============================================================
# DATA AUGMENTATION
# ============================================================

ROTATION_FACTOR = 0.05
ZOOM_FACTOR = 0.10
CONTRAST_FACTOR = 0.10

# ============================================================
# OUTPUT FILES
# ============================================================

CNN_MODEL_PATH = MODEL_OUTPUT_DIR / "custom_cnn.keras"
MOBILENET_MODEL_PATH = MODEL_OUTPUT_DIR / "mobilenetv2.keras"

CNN_HISTORY_PATH = REPORT_OUTPUT_DIR / "cnn_history.json"
MOBILENET_HISTORY_PATH = REPORT_OUTPUT_DIR / "mobilenet_history.json"


def create_output_directories():
    """Create directories required for model and report outputs."""

    for directory in [
        MODEL_OUTPUT_DIR,
        PLOT_OUTPUT_DIR,
        REPORT_OUTPUT_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    print("Project root:", PROJECT_ROOT)
    print("Dataset root:", DATASET_ROOT)
    print("Training directory:", TRAIN_DIR)
    print("Validation directory:", VAL_DIR)
    print("Testing directory:", TEST_DIR)

    print("\nCustom CNN input:", CNN_IMAGE_SIZE)
    print("MobileNetV2 input:", MOBILENET_IMAGE_SIZE)

    print("\nDataset exists:", DATASET_ROOT.exists())
    print("Training directory exists:", TRAIN_DIR.exists())
    print("Validation directory exists:", VAL_DIR.exists())
    print("Testing directory exists:", TEST_DIR.exists())
