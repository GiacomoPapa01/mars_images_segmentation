"""
config.py
---------
Central configuration file for the Martian Terrain Segmentation project.
All hyperparameters, paths, and constants are defined here so that
changing a value in one place propagates across the entire codebase.
"""

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42

# ── Dataset paths ─────────────────────────────────────────────────────────────
# The main .npz file contains 'training_set' and 'test_set'.
# 'training_set' holds paired (image, mask) arrays; 'test_set' holds images only.
# Set these to wherever the files live on your machine / Kaggle / Drive.

MAIN_NPZ      = "/kaggle/input/martemarte/mars_for_students.npz"
BIGROCKS_NPZ  = "/kaggle/input/martemarte/updated_dataset_orrible.npz"
BIGROCKS2_NPZ = "/kaggle/input/martemarte/updated_dataset.npz"

# ── Segmentation classes ──────────────────────────────────────────────────────
# 5 terrain classes found on the Martian surface.
# Key = integer pixel label stored in the mask arrays.
# Value = human-readable name used in plots and reports.
CLASSES = {
    0: "Background",
    1: "Soil",
    2: "Bedrock",
    3: "Sand",
    4: "Big Rock",
}
NUM_CLASSES = len(CLASSES)

# ── Image dimensions ──────────────────────────────────────────────────────────
# All images are grayscale with a single channel added explicitly.
IMAGE_H      = 64
IMAGE_W      = 128
IMAGE_SHAPE  = (IMAGE_H, IMAGE_W, 1)   # height × width × channels

# ── Dataset split ─────────────────────────────────────────────────────────────
# Number of images held out for validation (carved from the training set).
VAL_SIZE = 350

# ── Big Rock augmentation ─────────────────────────────────────────────────────
# Big Rock (class 4) is extremely rare at the pixel level.
# The corrected Big Rock images from the hand-labelled datasets are
# augmented N_BIGROCK_AUG times with paired flips to balance the class.
N_BIGROCK_AUG = 4

# Index of a known bad sample in the first corrected dataset that must be
# removed before merging (mislabelled during the manual correction process).
BAD_SAMPLE_IDX = 21

# ── Training hyperparameters ──────────────────────────────────────────────────
BATCH_SIZE    = 32
LEARNING_RATE = 1e-3
EPOCHS        = 350

# ── Model ─────────────────────────────────────────────────────────────────────
# L2 regularisation coefficient applied to Conv2D layers in the decoder
# and ASPP block to prevent overfitting on the small dataset.
L2_LAMBDA = 5e-4

# ── Focal loss ────────────────────────────────────────────────────────────────
# Per-class alpha weights for CategoricalFocalCrossentropy.
# Background (class 0) is ignored (alpha=0) because it dominates pixel counts
# and its misclassification carries no semantic meaning.
# Big Rock (class 4) receives a very high weight (50) because it is the rarest
# and most important class to detect correctly.
FOCAL_ALPHA = [0., 4., 5., 5.5, 50.]

# Focal loss gamma: focuses learning on hard misclassified pixels.
# gamma=2 means the loss for an easy pixel (high confidence) is down-weighted
# by (1-p)^2, forcing the model to focus on the rare/confused classes.
FOCAL_GAMMA = 2.0

# ── Callbacks ─────────────────────────────────────────────────────────────────
ES_PATIENCE  = 20     # early stopping patience (epochs)
LR_PATIENCE  = 12     # ReduceLROnPlateau patience
LR_FACTOR    = 0.1    # learning rate reduction factor on plateau
LR_MIN_DELTA = 0.0015 # minimum improvement to reset the patience counter
LR_MIN       = 1e-5   # absolute floor for the learning rate

# ── Output paths ─────────────────────────────────────────────────────────────
MODEL_PATH = "outputs/UNet_{iou}.keras"   # {iou} filled at runtime
