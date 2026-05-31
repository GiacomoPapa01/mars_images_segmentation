"""
train.py
--------
Entry point for the Martian Terrain Segmentation training pipeline.

    python train.py

Pipeline steps
--------------
  1. Load main dataset (images + masks)
  2. Outlier removal (alien mask at index 79)
  3. Normalise (add channel dim, rescale to [0, 1])
  4. Label refinement (replace original images with corrected Big Rock labels)
  5. Big Rock augmentation (4× flip augmentation to balance the rare class)
  6. Train / validation split
  7. Build tf.data pipelines
  8. Build and compile U-Net with ASPP bottleneck
  9. Train with EarlyStopping + ReduceLROnPlateau
 10. Plot training curves
 11. Evaluate on validation set (Mean IoU per class)
 12. Visualise sample predictions

Platform notes
--------------
By default DATA paths in config.py point to Kaggle (/kaggle/input/martemarte/).
To run on Google Colab:
  1. Uncomment the drive.mount block below
  2. Update MAIN_NPZ / BIGROCKS_NPZ / BIGROCKS2_NPZ in src/config.py
"""

import os
import random
import logging
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import tensorflow as tf
from tensorflow import keras as tfk
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle as sk_shuffle

# ── Seed everything before any TF objects are created ────────────────────────
from src.config import (
    SEED, EPOCHS, MODEL_PATH,
    BIGROCKS_NPZ, BIGROCKS2_NPZ, VAL_SIZE,
)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["PYTHONHASHSEED"] = str(SEED)
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)
tf.autograph.set_verbosity(0)
tf.get_logger().setLevel(logging.ERROR)
logging.getLogger("tensorflow").setLevel(logging.ERROR)

# ── Project modules ───────────────────────────────────────────────────────────
from src.data_loader  import (load_dataset, load_corrected_bigrocks,
                               remove_alien_outlier, replace_with_corrected,
                               normalise, plot_samples, plot_class_distribution)
from src.augmentation import (augment_bigrocks, make_train_dataset, make_val_dataset)
from src.model        import build_unet, get_callbacks
from src.evaluation   import (plot_training_curves, evaluate_on_val,
                               plot_predictions, plot_class_iou)


# ── Optional: Google Colab Drive mount ────────────────────────────────────────
# from google.colab import drive
# drive.mount('/gdrive')


def main():
    print("=" * 60)
    print("  Mars Terrain Segmentation — Training Pipeline")
    print("=" * 60)
    print(f"\nTensorFlow : {tf.__version__}")
    print(f"GPU devices: {tf.config.list_physical_devices('GPU')}\n")

    # ── Step 1: Load data ─────────────────────────────────────────────────────
    print("── Step 1: Loading dataset ─────────────────────────────────")
    X_train, y_train, X_test = load_dataset()

    # ── Step 2: Remove outlier ────────────────────────────────────────────────
    print("\n── Step 2: Removing alien outlier ──────────────────────────")
    X_train, y_train = remove_alien_outlier(X_train, y_train)

    # Visualise samples and class distribution before processing
    plot_samples(X_train, y_train, n=4, title="Raw training samples")
    plot_class_distribution(y_train, title="Pixel distribution (raw)")

    # ── Step 3: Normalise ─────────────────────────────────────────────────────
    print("\n── Step 3: Normalising ─────────────────────────────────────")
    X_train, y_train, X_test = normalise(X_train, y_train, X_test)

    # ── Step 4: Label refinement ──────────────────────────────────────────────
    print("\n── Step 4: Label refinement (corrected Big Rock datasets) ──")

    # Dataset 1: general label corrections (one bad sample removed)
    X0, Y0 = load_corrected_bigrocks(BIGROCKS_NPZ, drop_bad=True)
    X_train, y_train = replace_with_corrected(X_train, y_train, X0, Y0)

    # Dataset 2: focused Big Rock boundary corrections
    X1, Y1 = load_corrected_bigrocks(BIGROCKS2_NPZ, drop_bad=False)
    X_train, y_train = replace_with_corrected(X_train, y_train, X1, Y1)

    print(f"Training set after label refinement: {len(X_train):,} images")

    # ── Step 5: Big Rock augmentation ────────────────────────────────────────
    print("\n── Step 5: Augmenting Big Rock class ───────────────────────")
    # Use the second (cleaner) corrected dataset as the source for augmentation
    X_br_aug, Y_br_aug = augment_bigrocks(X1, Y1)
    X_train = np.concatenate([X_train, X_br_aug], axis=0)
    y_train = np.concatenate([y_train, Y_br_aug], axis=0)
    X_train, y_train = sk_shuffle(X_train, y_train, random_state=SEED)

    plot_class_distribution(y_train, title="Pixel distribution (after augmentation)")
    print(f"Final training size: {len(X_train):,}")

    # ── Step 6: Train / val split ─────────────────────────────────────────────
    print("\n── Step 6: Train / validation split ───────────────────────")
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=VAL_SIZE, random_state=SEED
    )
    print(f"Train: {len(X_train):,}  |  Val: {len(X_val):,}")

    # ── Step 7: tf.data pipelines ─────────────────────────────────────────────
    print("\n── Step 7: Building tf.data pipelines ─────────────────────")
    train_ds = make_train_dataset(X_train, y_train)
    val_ds   = make_val_dataset(X_val, y_val)

    # ── Step 8: Build model ───────────────────────────────────────────────────
    print("\n── Step 8: Building U-Net with ASPP bottleneck ────────────")
    model = build_unet()
    model.summary(expand_nested=False)

    # ── Step 9: Train ─────────────────────────────────────────────────────────
    print("\n── Step 9: Training ────────────────────────────────────────")
    history = model.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=val_ds,
        callbacks=get_callbacks(),
        verbose=1,
    ).history

    best_iou = round(max(history["val_mean_iou"]) * 100, 2)
    model_path = MODEL_PATH.format(iou=best_iou)
    model.save(model_path)
    print(f"\nBest val Mean IoU: {best_iou}%")
    print(f"Model saved to: {model_path}")

    # ── Step 10: Training curves ──────────────────────────────────────────────
    print("\n── Step 10: Plotting training curves ───────────────────────")
    plot_training_curves(history)

    # ── Step 11: Evaluate ─────────────────────────────────────────────────────
    print("\n── Step 11: Evaluating on validation set ───────────────────")
    evaluate_on_val(model, X_val, y_val)
    plot_class_iou(model, X_val, y_val)

    # ── Step 12: Visualise predictions ───────────────────────────────────────
    print("\n── Step 12: Visualising sample predictions ─────────────────")
    plot_predictions(model, X_val, y_val, n=4,
                     title="Validation set — Input / Ground Truth / Prediction")

    print("\nPipeline complete.")
    return model


if __name__ == "__main__":
    main()
