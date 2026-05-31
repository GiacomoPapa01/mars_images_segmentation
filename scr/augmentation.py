"""
augmentation.py
---------------
Data augmentation and tf.data pipeline for the segmentation task.

Segmentation augmentation is fundamentally different from classification:
every spatial transformation (flip, rotation, crop) must be applied
*identically* to both the image and its mask.  If the image is flipped
horizontally but the mask is not, the model learns on misaligned data.

This module implements paired augmentation functions that guarantee
image and mask always receive the same random transformation.

Functions
---------
  random_flip_lr(image, label)     – paired horizontal flip
  random_flip_ud(image, label)     – paired vertical flip
  random_contrast(image, label)    – contrast jitter (image only)
  random_brightness(image, label)  – brightness jitter (image only)
  flipping(image, label)           – combined lr + ud flip
  augment_bigrocks(X, Y)           – 4× flip augmentation of Big Rock images
  one_hot_encode(image, label)     – converts integer mask to one-hot tensor
  make_train_dataset(X, y)         – full tf.data pipeline with augmentation
  make_val_dataset(X, y)           – tf.data pipeline without augmentation
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras as tfk
from tensorflow.keras import layers as tfkl
from sklearn.utils import shuffle as sk_shuffle

from config import SEED, BATCH_SIZE, NUM_CLASSES, N_BIGROCK_AUG


# ── Paired spatial augmentation ───────────────────────────────────────────────

@tf.function
def random_flip_lr(image: tf.Tensor, label: tf.Tensor,
                   flip_seed: int = None) -> tuple:
    """
    Apply the same random horizontal flip to both image and mask.

    A single random probability is drawn and shared between image and mask.
    This guarantees that if the image is flipped, the mask is flipped too,
    preserving spatial correspondence.

    Horizontal flipping is valid for Mars terrain images because the
    geological features (rocks, sand patches) have no inherent left/right
    orientation — a mirrored image is equally realistic.

    Parameters
    ----------
    image      : tf.Tensor, shape (H, W, 1)
    label      : tf.Tensor, shape (H, W, 1)
    flip_seed  : optional integer seed for reproducibility

    Returns
    -------
    image, label : both either flipped or unchanged
    """
    if flip_seed is None:
        flip_seed = np.random.randint(0, 1_000_000)

    flip_prob = tf.random.uniform([], seed=flip_seed)
    image = tf.cond(flip_prob > 0.5,
                    lambda: tf.image.flip_left_right(image),
                    lambda: image)
    label = tf.cond(flip_prob > 0.5,
                    lambda: tf.image.flip_left_right(label),
                    lambda: label)
    return image, label


@tf.function
def random_flip_ud(image: tf.Tensor, label: tf.Tensor) -> tuple:
    """
    Apply the same random vertical flip to both image and mask.

    Vertical flipping makes the model invariant to upside-down orientations,
    which can occur when rover camera angles vary.

    Parameters
    ----------
    image, label : tf.Tensors of shape (H, W, 1)

    Returns
    -------
    image, label : both either flipped or unchanged
    """
    flip_prob = tf.random.uniform([])
    image = tf.cond(flip_prob > 0.5,
                    lambda: tf.image.flip_up_down(image),
                    lambda: image)
    label = tf.cond(flip_prob > 0.5,
                    lambda: tf.image.flip_up_down(label),
                    lambda: label)
    return image, label


@tf.function
def random_contrast(image: tf.Tensor, label: tf.Tensor) -> tuple:
    """
    Apply a small random contrast adjustment to the image only.

    Contrast jitter simulates variations in lighting conditions on the
    Martian surface (dust in atmosphere, angle of sunlight).
    The mask is not changed because contrast does not affect spatial layout.

    Factor range [0.85, 1.15] is conservative to avoid over-distorting
    the grayscale gradient information the model uses for classification.

    Parameters
    ----------
    image  : tf.Tensor, shape (H, W, 1)
    label  : tf.Tensor — returned unchanged

    Returns
    -------
    image (contrast-adjusted), label (unchanged)
    """
    contrast_factor = tf.random.uniform([], 0.85, 1.15)
    image = tf.image.adjust_contrast(image, contrast_factor)
    return image, label


@tf.function
def random_brightness(image: tf.Tensor, label: tf.Tensor) -> tuple:
    """
    Apply a small random brightness shift to the image only.

    Brightness jitter simulates global exposure variations.
    The delta range [-0.1, 0.1] is small enough that textures remain
    clearly visible while adding meaningful variation.

    Parameters
    ----------
    image  : tf.Tensor, shape (H, W, 1)
    label  : tf.Tensor — returned unchanged

    Returns
    -------
    image (brightness-adjusted), label (unchanged)
    """
    delta = tf.random.uniform([], -0.1, 0.1)
    image = tf.image.adjust_brightness(image, delta)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


@tf.function
def flipping(image: tf.Tensor, label: tf.Tensor) -> tuple:
    """
    Apply both horizontal and vertical flips (each with probability 0.5).

    This is the primary spatial augmentation used in the tf.data pipeline.
    Combining lr and ud flips gives 4 possible orientations per image,
    effectively quadrupling the diversity of spatial configurations seen
    during training at negligible computational cost.

    Parameters
    ----------
    image, label : tf.Tensors of shape (H, W, 1)

    Returns
    -------
    image, label : both transformed consistently
    """
    image, label = random_flip_lr(image, label)
    image, label = random_flip_ud(image, label)
    return image, label


# ── Big Rock offline augmentation ─────────────────────────────────────────────

def augment_bigrocks(X: np.ndarray, Y: np.ndarray) -> tuple:
    """
    Generate N_BIGROCK_AUG augmented copies of the corrected Big Rock images.

    Motivation
    ----------
    Big Rock (class 4) is the rarest class in the dataset at the pixel level.
    The hand-labelled corrected datasets provide accurate masks for Big Rock
    regions, but there are too few such images to balance the class.
    This function multiplies those images 4× by applying paired flips,
    giving the model more diverse examples of Big Rock without introducing
    any label noise.

    The augmentation is done *offline* (before building the tf.data pipeline)
    rather than online because Big Rock images need to be replicated many
    times, and doing this inside the pipeline would require complex sampling
    logic.

    Parameters
    ----------
    X : np.ndarray, shape (N, H, W, 1), float32 in [0, 1]
    Y : np.ndarray, shape (N, H, W, 1), int32

    Returns
    -------
    X_aug_arr : np.ndarray of augmented images
    Y_aug_arr : np.ndarray of corresponding masks
    """
    ds = (
        tf.data.Dataset.from_tensor_slices((X, Y))
        .map(flipping, num_parallel_calls=tf.data.AUTOTUNE)
    )

    # Materialise the augmented tensors into NumPy arrays
    X_aug = np.stack([x.numpy() for x, _ in ds])
    Y_aug = np.stack([y.numpy() for _, y in ds])

    # Repeat N_BIGROCK_AUG times and concatenate
    X_repeated = np.concatenate([X_aug] * N_BIGROCK_AUG, axis=0)
    Y_repeated = np.concatenate([Y_aug] * N_BIGROCK_AUG, axis=0)

    print(f"Big Rock augmentation  →  {len(X_repeated)} new samples ({N_BIGROCK_AUG}× {len(X)} originals)")
    return X_repeated, Y_repeated


# ── One-hot encoding ──────────────────────────────────────────────────────────

def one_hot_encode(image: tf.Tensor, label: tf.Tensor) -> tuple:
    """
    Convert the integer mask to a one-hot encoded tensor.

    The loss function (CategoricalFocalCrossentropy) and the MeanIoU metric
    both expect one-hot labels rather than integer class indices.

    tf.one_hot(label, depth=5) converts a pixel with label k into a vector
    [0, 0, ..., 1, ..., 0] with a 1 in position k.

    Parameters
    ----------
    image : tf.Tensor, shape (H, W, 1)
    label : tf.Tensor, shape (H, W, 1), integer values in {0, 1, 2, 3, 4}

    Returns
    -------
    image : unchanged
    label : tf.Tensor, shape (H, W, NUM_CLASSES), float32 one-hot
    """
    label = tf.squeeze(label, axis=-1)           # (H, W, 1) → (H, W)
    label = tf.one_hot(label, depth=NUM_CLASSES) # (H, W) → (H, W, 5)
    return image, label


# ── tf.data pipelines ─────────────────────────────────────────────────────────

def make_train_dataset(X: np.ndarray, y: np.ndarray) -> tf.data.Dataset:
    """
    Build the tf.data pipeline for training.

    Pipeline steps:
      1. from_tensor_slices: load from in-memory NumPy arrays
      2. shuffle: randomise order within a buffer to prevent the model from
         learning any ordering artefacts
      3. map(flipping): apply paired horizontal + vertical flips on-the-fly
      4. map(one_hot_encode): convert integer masks to one-hot
      5. batch: group into batches of BATCH_SIZE
      6. prefetch(AUTOTUNE): TensorFlow automatically decides how many batches
         to prefetch so the GPU is never idle waiting for data

    Parameters
    ----------
    X : image array, shape (N, H, W, 1), float32 in [0, 1]
    y : mask array,  shape (N, H, W, 1), int32

    Returns
    -------
    tf.data.Dataset ready for model.fit()
    """
    ds = (
        tf.data.Dataset.from_tensor_slices((X, y))
        .shuffle(buffer_size=BATCH_SIZE * 3, seed=SEED)
        .map(flipping,         num_parallel_calls=tf.data.AUTOTUNE)
        .map(one_hot_encode,   num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )
    return ds


def make_val_dataset(X: np.ndarray, y: np.ndarray) -> tf.data.Dataset:
    """
    Build the tf.data pipeline for validation.

    No shuffling or augmentation: the validation set must be deterministic
    so that MeanIoU values are comparable across epochs and can reliably
    drive early stopping and learning-rate scheduling.

    Parameters
    ----------
    X : image array, shape (N, H, W, 1)
    y : mask array,  shape (N, H, W, 1), int32

    Returns
    -------
    tf.data.Dataset ready for model.fit(validation_data=...)
    """
    ds = (
        tf.data.Dataset.from_tensor_slices((X, y))
        .map(one_hot_encode, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    return ds
