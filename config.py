
from pathlib import Path

# ==================================================
# Project Directories
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

# Local processed data directory.
OUTPUT_DIR = PROJECT_DIR / "processed_data"


# ==================================================
# Environment Detection and Storage Paths
# ==================================================

KAGGLE_DATA_DIR = Path(
    "/kaggle/input/datasets/adithyavenkatesh/"
    "safm-code-files/processed_data"
)

KAGGLE_WORKING_DIR = Path("/kaggle/working")

try:
    if not KAGGLE_DATA_DIR.is_dir() or not KAGGLE_WORKING_DIR.is_dir():
        raise FileNotFoundError

    IS_KAGGLE = True
    DATA_DIR = KAGGLE_DATA_DIR
    RESULTS_DIR = KAGGLE_WORKING_DIR / "safm_results"

except FileNotFoundError:
    IS_KAGGLE = False
    DATA_DIR = OUTPUT_DIR
    RESULTS_DIR = PROJECT_DIR / "safm_results"


# Output subdirectories.
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
HISTORY_DIR = RESULTS_DIR / "histories"
HEAD_DIR = RESULTS_DIR / "task_heads"

# Legacy/single-task checkpoint path.
CHECKPOINT_PATH = CHECKPOINT_DIR / "imdb_baseline_best.pt"

# Create writable output directories.
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_DIR.mkdir(parents=True, exist_ok=True)
HEAD_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# Model Configuration
# ==================================================

MODEL_NAME = "bert-base-uncased"

BOTTLENECK_DIM = 64
NUM_LABELS = 2


# ==================================================
# Dataset Configuration
# ==================================================

TRAIN_SIZE = 5000
VAL_SIZE = 750
TEST_SIZE = 750

MAX_LENGTH = 384

TASKS = [
    "imdb",
    "sst2",
    "yelp",
    "amazon",
    "rotten_tomatoes"
]


# ==================================================
# General Training Configuration
# ==================================================

BATCH_SIZE = 16

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01

ITA_LEARNING_RATE = 1e-2

GRADIENT_CLIP_NORM = 1.0

SEED = 42


# ==================================================
# Baseline Training Configuration
# ==================================================

MAX_EPOCHS = 20
PATIENCE = 3
MIN_DELTA = 0.001

# Initial SI settings. These are exposed here for easy adjustment.
SI_LAMBDA = 1.0
SI_XI = 5e-8


# ==================================================
# SAFM Training Configuration
# ==================================================

# Keep SAFM-specific warmup, search, and tuning settings here
# when we finalize the SAFM implementation.

WARMUP_EPOCHS = 1
SEARCH_EPOCHS = 3
ENTROPY_WEIGHT = 0.01

EMPTY_LOGIT = 0.11
OLD_LOGIT = 0.08
NEW_LOGIT = -0.08


# ==================================================
# Environment Information
# ==================================================

print("=" * 50)
print("Environment:", "Kaggle" if IS_KAGGLE else "Local")
print("Data directory:", DATA_DIR)
print("Results directory:", RESULTS_DIR)
print("Checkpoint directory:", CHECKPOINT_DIR)
print("History directory:", HISTORY_DIR)
print("=" * 50)
