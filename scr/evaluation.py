"""
evaluation.py
-------------
Post-training analysis for the segmentation model.

  plot_training_curves(history)
      Three-panel plot: loss, accuracy, and Mean IoU over epochs.

  evaluate_on_val(model, X_val, y_val)
      Compute Mean IoU on the validation set and print per-class IoU.

  plot_predictions(model, X, y, n)
      Side-by-side comparison: input image / ground truth / prediction.

  plot_class_iou(model, X_val, y_val)
      Bar chart of IoU per terrain class to identify where the model
      fails (typically Big Rock and Sand boundaries).
"""

import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras as tfk

from data_loader import apply_colormap, get_colormap
from config import CLASSES, NUM_CLASSES


# ── Training curves ───────────────────────────────────────────────────────────

def plot_training_curves(history: dict):
    """
    Plot loss, accuracy, and Mean IoU training/validation curves.

    Three panels make it easy to see:
      - Loss: overall optimisation progress
      - Accuracy: per-pixel classification rate (biased toward majority classes)
      - Mean IoU: the true evaluation metric (excludes Background)

    Dashed line = training metric; solid line = validation metric.
    A growing gap between the two indicates overfitting.

    Parameters
    ----------
    history : dict returned by model.fit().history
    """
    metrics = [
        ("loss",     "val_loss",     "Loss (Focal CE)"),
        ("accuracy", "val_accuracy", "Accuracy"),
        ("mean_iou", "val_mean_iou", "Mean IoU (excl. Background)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    for ax, (tr, vl, title) in zip(axes, metrics):
        ax.plot(history[tr], label="Train", color="#ff7f0e", alpha=0.8,
                linewidth=1.5, linestyle="--")
        ax.plot(history[vl], label="Val",   color="#5a9aa5", linewidth=1.8)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


# ── Quantitative evaluation ───────────────────────────────────────────────────

def evaluate_on_val(model: tfk.Model,
                    X_val: np.ndarray,
                    y_val: np.ndarray) -> float:
    """
    Compute Mean IoU on the validation set and print per-class IoU.

    MeanIoU is computed per class as:
        IoU_k = TP_k / (TP_k + FP_k + FN_k)

    where TP_k = pixels correctly labelled as class k,
          FP_k = pixels wrongly predicted as class k,
          FN_k = pixels of class k that were missed.

    Background (class 0) is excluded from the mean because it is trivially
    easy to predict (it occupies most pixels) and its inclusion would
    artificially inflate the score.

    Parameters
    ----------
    model : trained tfk.Model
    X_val : image array, shape (N, H, W, 1), float32
    y_val : integer mask array, shape (N, H, W, 1)

    Returns
    -------
    mean_iou_score : float
    """
    # One-hot encode y_val for the metric
    y_oh = tf.one_hot(tf.squeeze(y_val, axis=-1), depth=NUM_CLASSES).numpy()

    # Predict in batches
    y_pred_prob = model.predict(X_val, verbose=0, batch_size=32)

    # Compute MeanIoU via Keras metric (handles ignore_class=0)
    metric = tfk.metrics.MeanIoU(
        num_classes=NUM_CLASSES, ignore_class=0,
        sparse_y_pred=False, sparse_y_true=False,
    )
    metric.update_state(y_oh, y_pred_prob)
    mean_iou = float(metric.result().numpy())

    print("\n── Validation Results ───────────────────────────────────")
    print(f"  Mean IoU (excl. Background): {mean_iou * 100:.2f}%")

    # Per-class IoU from the confusion matrix
    cm = metric.total_confusion_matrix.numpy()
    print("\n  Per-class IoU:")
    for k in range(NUM_CLASSES):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        denom = tp + fp + fn
        iou_k = tp / denom if denom > 0 else 0.0
        flag = "  ← ignored" if k == 0 else ""
        print(f"    {CLASSES[k]:<22}: {iou_k * 100:6.2f}%{flag}")
    print("─────────────────────────────────────────────────────────\n")

    return mean_iou


# ── Qualitative visualisation ─────────────────────────────────────────────────

def plot_predictions(model: tfk.Model,
                     X: np.ndarray,
                     y: np.ndarray,
                     n: int = 4,
                     title: str = "Predictions vs Ground Truth"):
    """
    Show n randomly selected examples: input image / ground truth / prediction.

    This is the most informative visualisation for a segmentation model:
    it reveals not just *whether* predictions are wrong, but *where* and
    *which classes* are confused.  Common failure patterns:
      - Big Rock predicted as Bedrock (similar texture, different scale)
      - Sand/Soil boundary errors (gradual transitions)
      - Background misclassified at image edges

    Parameters
    ----------
    model : trained tfk.Model
    X     : image array, shape (N, H, W, 1)
    y     : mask array,  shape (N, H, W, 1), integer labels
    n     : number of examples to show
    title : figure super-title
    """
    cmap = get_colormap()
    idxs = random.sample(range(len(X)), n)

    fig, axes = plt.subplots(n, 3, figsize=(12, 3.5 * n))
    for col, header in enumerate(["Input image", "Ground truth", "Prediction"]):
        axes[0, col].set_title(header, fontweight="bold", fontsize=10)

    for row, idx in enumerate(idxs):
        img  = X[idx]
        gt   = y[idx]
        pred = np.argmax(
            model.predict(img[np.newaxis], verbose=0)[0], axis=-1
        )

        axes[row, 0].imshow(np.squeeze(img), cmap="gray")
        axes[row, 1].imshow(apply_colormap(gt,   cmap))
        axes[row, 2].imshow(apply_colormap(pred, cmap))
        for col in range(3):
            axes[row, col].axis("off")

    plt.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.show()


def plot_class_iou(model: tfk.Model,
                   X_val: np.ndarray,
                   y_val: np.ndarray):
    """
    Bar chart of per-class IoU on the validation set.

    Visualising IoU per class is essential for segmentation models:
    a high mean IoU might mask a very low IoU on a specific class
    (e.g. Big Rock) that is critical for the task.

    Parameters
    ----------
    model : trained tfk.Model
    X_val : image array, shape (N, H, W, 1)
    y_val : integer mask array, shape (N, H, W, 1)
    """
    y_oh       = tf.one_hot(tf.squeeze(y_val, axis=-1), depth=NUM_CLASSES).numpy()
    y_pred_prob = model.predict(X_val, verbose=0, batch_size=32)
    y_pred_int  = np.argmax(y_pred_prob, axis=-1)

    iou_per_class = []
    for k in range(NUM_CLASSES):
        gt_k   = (np.squeeze(y_val, axis=-1) == k).flatten()
        pred_k = (y_pred_int == k).flatten()
        tp     = (gt_k & pred_k).sum()
        fp     = (~gt_k & pred_k).sum()
        fn     = (gt_k & ~pred_k).sum()
        denom  = tp + fp + fn
        iou_per_class.append(tp / denom if denom > 0 else 0.0)

    labels = list(CLASSES.values())
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(labels, [v * 100 for v in iou_per_class],
                  color=["#aaa" if i == 0 else "steelblue" for i in range(NUM_CLASSES)],
                  edgecolor="white")
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("IoU (%)")
    ax.set_title("Per-class IoU — Validation Set\n(Background shown in grey: excluded from mean)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.show()
