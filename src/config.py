from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
ACCIDENT_DIR = RAW_DATA_DIR / "Crash-1500"
NORMAL_DIR = RAW_DATA_DIR / "Normal-002"
ACCIDENT_ANNOTATION_FILE = ACCIDENT_DIR / "Crash-1500.txt"

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
DATASET_INDEX_CSV = METADATA_DIR / "dataset_index.csv"
SPLIT_SUMMARY_CSV = METADATA_DIR / "split_summary.csv"
CHECK_REPORT_CSV = METADATA_DIR / "check_report.csv"

MODEL_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODEL_DIR / "best_model.pth"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
PLOTS_DIR = OUTPUTS_DIR / "plots"

NUM_FRAMES = 50
IMAGE_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
PATIENCE = 5
NUM_WORKERS = 0
USE_AMP = True
ALLOW_CPU_TRAINING = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
