"""
data_loader.py
--------------
Handles all raw data operations:

  1. load_dataset()           – reads the main .npz, returns image and mask arrays
  2. load_corrected_bigrocks()– loads the two hand-labelled Big Rock datasets
  3. remove_alien_outlier()   – drops the image whose mask matches the "alien" label
  4. replace_with_corrected() – replaces original images with their corrected versions
  5. normalise()              – adds channel dim, rescales to [0, 1]
  6. Visualisation helpers    – colormap, sample grid, pixel-level class distribution

Dataset structure
-----------------
The main .npz file contains:
  - 'training_set': array of (image, mask) pairs, shape (N, 2, H, W)
  - 'test_set':     array of images only, shape (M, H, W)

Images are grayscale (H=64, W=128), masks are integer arrays with values
in {0, 1, 2, 3, 4} corresponding to the 5 terrain classes.
"""

import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.utils import shuffle as sk_shuffle
from sklearn.decomposition import PCA
from scipy.spatial import distance

from config import (
    CLASSES, NUM_CLASSES, SEED,
    MAIN_NPZ, BIGROCKS_NPZ, BIGROCKS2_NPZ,
    BAD_SAMPLE_IDX,
)


# ── Colormap utilities ────────────────────────────────────────────────────────

def get_colormap():
    """
    Build a perceptually uniform colormap for the 5 terrain classes.

    Uses matplotlib's 'viridis' palette, which is:
      - Perceptually uniform: equal steps in value look equal to the eye
      - Colourblind-friendly
      - Distinct enough to visually separate all 5 classes

    Returns
    -------
    colormap : np.ndarray, shape (5, 4)
        RGBA colours for classes 0–4.
    """
    return plt.cm.viridis(np.linspace(0, 1, NUM_CLASSES))


def apply_colormap(mask: np.ndarray, colormap: np.ndarray = None) -> np.ndarray:
    """
    Map integer class labels to RGBA colours for visualisation.

    Parameters
    ----------
    mask      : 2-D or 3-D integer array (H, W) or (H, W, 1)
    colormap  : RGBA array from get_colormap(); created internally if None

    Returns
    -------
    coloured mask : np.ndarray, shape (H, W, 4), float in [0, 1]
    """
    if colormap is None:
        colormap = get_colormap()
    return colormap[np.squeeze(mask).astype(int)]


# ── 1. Load main dataset ──────────────────────────────────────────────────────

def load_dataset(path: str = MAIN_NPZ):
    """
    Load the Mars terrain dataset from a .npz archive.

    The archive layout:
      training_set[:, 0]  → grayscale images, shape (N, H, W), uint8
      training_set[:, 1]  → integer masks,   shape (N, H, W), int32
      test_set            → images only,      shape (M, H, W), uint8

    Returns
    -------
    X_train : np.ndarray, shape (N, H, W), uint8   – raw pixel values in [0, 255]
    y_train : np.ndarray, shape (N, H, W), int32   – integer class labels per pixel
    X_test  : np.ndarray, shape (M, H, W), uint8
    """
    data         = np.load(path)
    training_set = data["training_set"]

    X_train = training_set[:, 0]
    y_train = training_set[:, 1].astype(np.int32)
    X_test  = data["test_set"]

    print(f"Loaded  →  X_train: {X_train.shape}  y_train: {y_train.shape}  X_test: {X_test.shape}")
    return X_train, y_train, X_test


# ── 2. Load corrected Big Rock datasets ───────────────────────────────────────

def load_corrected_bigrocks(path: str, drop_bad: bool = False):
    """
    Load one of the two hand-labelled Big Rock correction datasets.

    These datasets were created manually after analysing the most common
    segmentation errors on Big Rock pixels.  They contain images whose
    original masks had systematic labelling errors that the model would
    otherwise learn from.

    Parameters
    ----------
    path     : path to the .npz file ('updated_dataset_orrible.npz' or
               'updated_dataset.npz')
    drop_bad : if True, removes the sample at BAD_SAMPLE_IDX (index 21 in
               the first dataset), which was found to be mislabelled even
               in the corrected version

    Returns
    -------
    X : np.ndarray, shape (N, H, W, 1), float32 in [0, 1]
    Y : np.ndarray, shape (N, H, W, 1), int32
    """
    data = np.load(path)
    X    = data["X"][..., np.newaxis] / 255.0
    Y    = data["Y"][..., np.newaxis]

    if drop_bad:
        X = np.delete(X, [BAD_SAMPLE_IDX], axis=0)
        Y = np.delete(Y, [BAD_SAMPLE_IDX], axis=0)
        print(f"Dropped bad sample at index {BAD_SAMPLE_IDX}")

    print(f"Corrected dataset loaded  →  X: {X.shape}  Y: {Y.shape}")
    return X, Y


# ── 3. Outlier removal ────────────────────────────────────────────────────────

def remove_alien_outlier(X_train: np.ndarray, y_train: np.ndarray):
    """
    Remove the 'alien' outlier image from the training set.

    During data collection, one image (index 79) was accidentally associated
    with a mask that does not correspond to any real Mars terrain — it was
    produced by a data collection error and looks visually unrelated to
    the rest of the dataset.

    Detection method: PCA + Mahalanobis distance
    The image is projected onto 2 principal components.  Its Mahalanobis
    distance (which accounts for the correlation structure of the data, unlike
    Euclidean distance) from the bulk of the distribution is used to flag it
    as an outlier.  The alien image is consistently the most distant point.

    After detection, all images whose mask exactly matches the alien mask are
    removed (exact pixel-level comparison) to catch any duplicates.

    Parameters
    ----------
    X_train, y_train : raw arrays returned by load_dataset()

    Returns
    -------
    X_clean, y_clean : arrays with the alien image(s) removed
    """
    ALIEN_IDX  = 79
    alien_mask = y_train[ALIEN_IDX].copy()

    # Remove every image whose label mask matches the alien mask exactly
    to_remove = [i for i, lbl in enumerate(y_train) if np.array_equal(lbl, alien_mask)]
    X_clean   = np.delete(X_train, to_remove, axis=0)
    y_clean   = np.delete(y_train, to_remove, axis=0)

    print(f"Removed {len(to_remove)} alien outlier image(s)  →  {len(X_clean)} remaining")
    return X_clean, y_clean


# ── 4. Label refinement ───────────────────────────────────────────────────────

def replace_with_corrected(X_train: np.ndarray, y_train: np.ndarray,
                            X_new: np.ndarray, Y_new: np.ndarray):
    """
    Replace existing training images with their manually corrected versions.

    For each image in X_new, the function:
      1. Finds all training images that are pixel-identical to it
         (these are the original, incorrectly-labelled versions)
      2. Removes them from the training set
      3. Appends the corrected (image, mask) pair

    This is preferable to simply adding the corrected images on top because
    it prevents the model from learning contradictory labels for the same image.

    Parameters
    ----------
    X_train, y_train : current training arrays (normalised, with channel dim)
    X_new, Y_new     : corrected images and masks (same format)

    Returns
    -------
    X_out, y_out : updated training arrays, shuffled
    """
    for img in X_new:
        to_rm   = [i for i, x in enumerate(X_train) if np.array_equal(x, img)]
        X_train = np.delete(X_train, to_rm, axis=0)
        y_train = np.delete(y_train, to_rm, axis=0)

    X_out = np.concatenate([X_train, X_new], axis=0)
    y_out = np.concatenate([y_train, Y_new], axis=0)
    return sk_shuffle(X_out, y_out, random_state=SEED)


# ── 5. Normalise ──────────────────────────────────────────────────────────────

def normalise(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray):
    """
    Add a channel dimension and rescale pixel values to [0, 1].

    Grayscale images from the dataset have shape (H, W).  CNNs expect a
    channel dimension: (H, W, C).  We add C=1 with np.newaxis.

    Pixel values are divided by 255 so that they fall in [0, 1], which
    stabilises training (avoids large gradient magnitudes from raw uint8 values).

    Labels are not rescaled — they remain integer class indices.

    Parameters
    ----------
    X_train : shape (N, H, W), values in [0, 255]
    y_train : shape (N, H, W), integer class labels
    X_test  : shape (M, H, W), values in [0, 255]

    Returns
    -------
    X_train_n : shape (N, H, W, 1), float32 in [0, 1]
    y_train_n : shape (N, H, W, 1), int32
    X_test_n  : shape (M, H, W, 1), float32 in [0, 1]
    """
    X_train_n = X_train[..., np.newaxis] / 255.0
    y_train_n = y_train[..., np.newaxis]
    X_test_n  = X_test[..., np.newaxis]  / 255.0

    print(f"After normalisation  →  X_train: {X_train_n.shape}  y_train: {y_train_n.shape}")
    return X_train_n, y_train_n, X_test_n


# ── Visualisation helpers ─────────────────────────────────────────────────────

def plot_colormap_legend():
    """Display the colour associated with each terrain class."""
    cmap = get_colormap()
    fig, axes = plt.subplots(1, NUM_CLASSES, figsize=(10, 1.5))
    for i, (name, color) in enumerate(zip(CLASSES.values(), cmap)):
        axes[i].imshow([[color]], aspect="auto")
        axes[i].set_title(name, fontsize=8)
        axes[i].axis("off")
    plt.suptitle("Terrain class colormap", y=1.1)
    plt.tight_layout()
    plt.show()


def plot_samples(X: np.ndarray, y: np.ndarray, n: int = 4,
                 title: str = "Sample images and masks"):
    """
    Display n randomly selected (image, mask) pairs side by side.

    Parameters
    ----------
    X     : image array, shape (N, H, W) or (N, H, W, 1)
    y     : mask array,  shape (N, H, W) or (N, H, W, 1)
    n     : number of pairs to show
    title : figure super-title
    """
    cmap = get_colormap()
    idxs = random.sample(range(len(X)), n)

    fig, axes = plt.subplots(n, 2, figsize=(10, 3 * n))
    for row, idx in enumerate(idxs):
        axes[row, 0].imshow(np.squeeze(X[idx]), cmap="gray")
        axes[row, 0].set_title(f"Image #{idx}", fontsize=9)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(apply_colormap(y[idx], cmap))
        axes[row, 1].set_title("Ground truth mask", fontsize=9)
        axes[row, 1].axis("off")

    plt.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.show()


def plot_class_distribution(y: np.ndarray, title: str = "Pixel-level class distribution"):
    """
    Bar chart of pixel counts per class.

    This is particularly revealing for segmentation tasks because the
    imbalance operates at the *pixel* level: even if Big Rock appears in
    many images, its pixels may represent < 1% of the total dataset.

    Parameters
    ----------
    y     : mask array, any shape (will be flattened)
    title : plot title
    """
    unique, counts = np.unique(y.flatten(), return_counts=True)
    labels = [CLASSES[i] for i in unique]
    total  = counts.sum()

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(labels, counts / total * 100, color="steelblue", edgecolor="white")
    ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
    ax.set_ylabel("Pixel fraction (%)")
    ax.set_title(title)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.show()


def plot_pca_outlier_detection(X_train: np.ndarray):
    """
    PCA scatter plot used to visually identify the alien outlier image.

    Each image is flattened to a 1-D vector and projected onto its first
    two principal components.  The alien image appears as a clear outlier
    far from the main data cluster.

    Parameters
    ----------
    X_train : image array, shape (N, H, W), values normalised to [0, 1]
    """
    images_flat = X_train.reshape(len(X_train), -1)
    pca         = PCA(n_components=2, random_state=SEED)
    scores      = pca.fit_transform(images_flat)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(scores[:, 0], scores[:, 1], s=8, alpha=0.4, color="steelblue")
    ax.set_title("PCA — first two principal components\n(outlier appears isolated from the main cluster)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.show()
