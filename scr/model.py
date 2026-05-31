"""
model.py
--------
Defines the U-Net segmentation model with an ASPP bottleneck.

Architecture overview
---------------------

  Input (64 × 128 × 1)
        │
        ▼
  ┌─────────────────────────────┐
  │  Encoder (downsampling)     │
  │  Block 1: Conv×2 → 32 ch   │── skip connection ──┐
  │  MaxPool ↓2                 │                      │
  │  Block 2: Conv×2 → 64 ch   │── skip connection ──┐│
  │  MaxPool ↓2                 │                     ││
  │  Block 3: Conv×2 → 128 ch  │── skip connection ─┐││
  │  MaxPool ↓2                 │                    │││
  └─────────────────────────────┘                    │││
        │                                            │││
        ▼                                            │││
  ┌─────────────────────────────────────────────┐    │││
  │  ASPP Bottleneck (256 channels)             │    │││
  │  · Conv 1×1      (rate 1)                  │    │││
  │  · Conv 3×3      (rate 6)   ─── concat ───▶│    │││
  │  · Conv 3×3      (rate 12)                  │    │││
  │  · Conv 3×3      (rate 18)                  │    │││
  │  · GlobalAvgPool branch                     │    │││
  └─────────────────────────────────────────────┘    │││
        │                                            │││
        ▼                                            │││
  ┌─────────────────────────────┐                    │││
  │  Decoder (upsampling)       │                    │││
  │  UpSample + Conv → 128 ch   │◀── skip ───────────┘││
  │  UpSample + Conv →  64 ch   │◀── skip ────────────┘│
  │  UpSample + Conv →  32 ch   │◀── skip ─────────────┘
  └─────────────────────────────┘
        │
        ▼
  Conv 1×1 → 5 classes (softmax)
  Output (64 × 128 × 5)

Key design choices
------------------
  - U-Net skip connections: preserve fine-grained spatial detail lost during
    downsampling.  Critical for accurate boundary segmentation.
  - ASPP bottleneck: captures multi-scale context simultaneously.
    Dilation rates 6/12/18 correspond to receptive fields of
    13×13, 25×25, and 37×37 pixels without increasing parameter count.
  - HeNormal initialisation: variance-preserving for ReLU activations.
  - L2 regularisation in decoder + ASPP: prevents overfitting on the
    relatively small dataset.
  - Focal Loss (gamma=2, per-class alpha): focuses gradient updates on
    hard-to-classify pixels and rare classes (especially Big Rock).

Public API
----------
  unet_block(x, filters, ...)   → encoder/decoder conv block
  aspp_block(x, filters, ...)   → ASPP bottleneck
  build_unet()                  → compiled Keras model
  get_callbacks()               → EarlyStopping + ReduceLROnPlateau
"""

import tensorflow as tf
from tensorflow import keras as tfk
from tensorflow.keras import layers as tfkl

from config import (
    SEED, IMAGE_SHAPE, NUM_CLASSES, L2_LAMBDA,
    LEARNING_RATE, FOCAL_ALPHA, FOCAL_GAMMA,
    ES_PATIENCE, LR_PATIENCE, LR_FACTOR, LR_MIN_DELTA, LR_MIN,
)


# ── Building blocks ───────────────────────────────────────────────────────────

def unet_block(x: tf.Tensor, filters: int,
               kernel_size: int = 3,
               stack: int = 2,
               initializer=None,
               regularizer=None,
               name: str = "",
               dilation: int = 1) -> tf.Tensor:
    """
    Standard U-Net convolutional block: Conv2D → BatchNorm → ReLU, repeated `stack` times.

    Why BatchNormalization?
    -----------------------
    Normalises activations to zero mean and unit variance after each conv,
    which accelerates convergence (allows larger learning rates) and acts
    as a mild regulariser by introducing noise from batch statistics.

    Why stack=2?
    ------------
    Two conv layers per block give the network enough representational capacity
    to learn the mapping at each resolution without the depth (and risk of
    vanishing gradients) of a single very deep stack.

    Parameters
    ----------
    x          : input tensor
    filters    : number of output feature maps
    kernel_size: convolution kernel size (default 3×3)
    stack      : number of Conv→BN→ReLU repetitions
    initializer: kernel weight initialiser (HeNormal recommended for ReLU)
    regularizer: L2 weight regulariser
    name       : prefix for layer names (for debugging and visualisation)
    dilation   : dilation rate for dilated convolutions (rate>1 expands the
                 receptive field without reducing spatial resolution)

    Returns
    -------
    x : output tensor, same spatial size as input
    """
    for i in range(stack):
        x = tfkl.Conv2D(
            filters, kernel_size,
            padding="same",
            dilation_rate=dilation,
            kernel_initializer=initializer,
            kernel_regularizer=regularizer,
            name=f"{name}conv{i+1}",
        )(x)
        x = tfkl.BatchNormalization(name=f"{name}bn{i+1}")(x)
        x = tfkl.Activation("relu", name=f"{name}act{i+1}")(x)
    return x


def aspp_block(x: tf.Tensor, filters: int,
               initializer, regularizer) -> tf.Tensor:
    """
    Atrous Spatial Pyramid Pooling (ASPP) bottleneck.

    Why ASPP?
    ---------
    After three MaxPooling layers the feature map is 8×16 pixels.
    A standard 3×3 conv at this resolution sees a very limited context window.
    ASPP addresses this by running multiple parallel convolutions with
    different dilation rates, each capturing a different spatial scale:

      Rate  1  →  standard 3×3, effective receptive field 3×3
      Rate  6  →  dilated  3×3, effective receptive field 13×13
      Rate 12  →  dilated  3×3, effective receptive field 25×25
      Rate 18  →  dilated  3×3, effective receptive field 37×37

    The global average pooling branch captures image-level context
    (overall scene statistics), which helps disambiguate classes that
    look similar locally (e.g. Sand vs Soil).

    All 5 branches are concatenated and fused by a 1×1 conv.

    This is the same design used in DeepLab v3+, adapted here for the
    smaller resolution of the Mars dataset.

    Parameters
    ----------
    x           : input tensor from the last encoder MaxPool
    filters     : number of channels in each ASPP branch (256)
    initializer : kernel weight initialiser
    regularizer : L2 weight regulariser

    Returns
    -------
    output tensor, same spatial size as x, with `filters` channels
    """
    def _branch(drate):
        k = 1 if drate == 1 else 3
        h = tfkl.Conv2D(filters, k, padding="same", dilation_rate=drate,
                        kernel_initializer=initializer,
                        kernel_regularizer=regularizer)(x)
        h = tfkl.BatchNormalization()(h)
        return tfkl.Activation("relu")(h)

    b1 = _branch(1)
    b2 = _branch(6)
    b3 = _branch(12)
    b4 = _branch(18)

    # Global average pooling branch: captures image-level context
    gap = tfkl.GlobalAveragePooling2D()(x)
    gap = tfkl.Reshape((1, 1, gap.shape[-1]))(gap)
    gap = tfkl.Conv2D(filters, 1, kernel_initializer=initializer,
                      kernel_regularizer=regularizer, padding="same")(gap)
    gap = tfkl.BatchNormalization()(gap)
    gap = tfkl.Activation("relu")(gap)
    # Upsample back to the spatial size of x before concatenation
    gap = tfkl.UpSampling2D(size=(x.shape[1], x.shape[2]),
                             interpolation="nearest")(gap)

    merged = tfkl.Concatenate()([b1, b2, b3, b4, gap])

    # Fuse with a 1×1 conv to reduce the concatenated channels back to `filters`
    out = tfkl.Conv2D(filters, 1, kernel_initializer=initializer,
                      kernel_regularizer=regularizer, padding="same")(merged)
    out = tfkl.BatchNormalization()(out)
    return tfkl.Activation("relu")(out)


# ── Full model ────────────────────────────────────────────────────────────────

def build_unet(input_shape: tuple = IMAGE_SHAPE,
               num_classes: int   = NUM_CLASSES) -> tfk.Model:
    """
    Build and compile the U-Net segmentation model.

    Encoder path
    ------------
    Three downsampling stages, each doubling the number of channels while
    halving the spatial resolution via MaxPooling.  The feature maps before
    each MaxPool are stored as skip connections.

    Decoder path
    ------------
    Three upsampling stages.  Each stage:
      1. UpSampling2D (nearest-neighbour) to double spatial resolution
      2. Conv2D to project channels to the target number
      3. Concatenate with the corresponding encoder skip connection
      4. unet_block to process the merged features

    The skip connections feed encoder feature maps directly into the decoder,
    allowing fine-grained spatial information (edges, textures) to bypass the
    bottleneck and reach the output layer.  Without skip connections, the
    decoder would only have the coarse semantic information from the bottleneck.

    Loss: CategoricalFocalCrossentropy
    -----------------------------------
    Standard cross-entropy treats all pixels equally.  With class imbalance
    (Background > Soil > Bedrock > Sand >> Big Rock), the model would learn
    to classify most pixels as Background and ignore rare classes.

    Focal Loss addresses this by down-weighting easy pixels:
      FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    where p_t is the model's confidence for the correct class.
    (1 - p_t)^gamma is the modulating factor: gamma=2 means that a pixel
    classified with 90% confidence contributes only 1% as much to the loss
    as a pixel classified with 50% confidence.

    The per-class alpha values [0, 4, 5, 5.5, 50] further amplify the
    gradient for rare classes, especially Big Rock (alpha=50).

    Metric: MeanIoU (ignoring Background)
    --------------------------------------
    Accuracy is not a good metric for segmentation with class imbalance:
    a model that predicts "Background" everywhere would achieve > 80% accuracy.
    Mean IoU (Intersection over Union) evaluates each class independently:
      IoU_k = TP_k / (TP_k + FP_k + FN_k)
    Background (class 0) is excluded from the mean because it is trivially
    easy to predict and would inflate the metric.

    Returns
    -------
    model : compiled tfk.Model
    """
    tf.random.set_seed(SEED)
    init = tfk.initializers.HeNormal(seed=SEED)
    reg  = tfk.regularizers.l2(L2_LAMBDA)

    inp = tfkl.Input(shape=input_shape, name="input")

    # ── Encoder ──────────────────────────────────────────────────────────────
    d1 = unet_block(inp, 32,  initializer=init, name="enc1_")
    d2 = unet_block(tfkl.MaxPooling2D()(d1), 64,  initializer=init, name="enc2_")
    d3 = unet_block(tfkl.MaxPooling2D()(d2), 128, initializer=init, name="enc3_")

    # ── Bottleneck ────────────────────────────────────────────────────────────
    bottleneck = aspp_block(tfkl.MaxPooling2D()(d3), 256, init, reg)

    # ── Decoder ──────────────────────────────────────────────────────────────
    def up_block(x, skip, filters, name):
        x = tfkl.UpSampling2D(size=(2, 2), interpolation="nearest")(x)
        x = tfkl.Conv2D(filters, 3, padding="same", kernel_initializer=init)(x)
        x = tfkl.Concatenate()([x, skip])
        return unet_block(x, filters, initializer=init, regularizer=reg, name=name)

    u1 = up_block(bottleneck, d3, 128, "dec1_")
    u2 = up_block(u1,         d2,  64, "dec2_")
    u3 = up_block(u2,         d1,  32, "dec3_")

    out = tfkl.Conv2D(num_classes, 1, padding="same",
                      activation="softmax", name="output")(u3)

    model = tfk.Model(inputs=inp, outputs=out, name="UNet_ASPP")

    # ── Loss ──────────────────────────────────────────────────────────────────
    loss = tfk.losses.CategoricalFocalCrossentropy(
        alpha=FOCAL_ALPHA,
        gamma=FOCAL_GAMMA,
        from_logits=False,
        name="focal_ce",
    )

    # ── Metric ────────────────────────────────────────────────────────────────
    mean_iou = tfk.metrics.MeanIoU(
        num_classes=NUM_CLASSES,
        ignore_class=0,          # ignore Background: too easy, would inflate score
        sparse_y_pred=False,
        sparse_y_true=False,
        name="mean_iou",
    )

    model.compile(
        optimizer=tfk.optimizers.Adam(LEARNING_RATE),
        loss=loss,
        metrics=["accuracy", mean_iou],
    )
    return model


# ── Callbacks ─────────────────────────────────────────────────────────────────

def get_callbacks() -> list:
    """
    Return the standard callback list for training.

    EarlyStopping (patience=ES_PATIENCE=20)
    ----------------------------------------
    Monitors val_mean_iou in 'max' mode.  Stops training if the IoU does
    not improve for 20 consecutive epochs and restores the best weights.
    The high patience (vs 10 in the classification task) accounts for the
    slower and noisier convergence typical of segmentation models.

    ReduceLROnPlateau (patience=LR_PATIENCE=12)
    ---------------------------------------------
    Reduces the learning rate by a factor of 0.1 if val_mean_iou does not
    improve by at least LR_MIN_DELTA for 12 consecutive epochs.
    This gives the model time to exploit the current learning rate before
    shrinking it, preventing premature convergence.

    Returns
    -------
    list of tfk.callbacks instances
    """
    es = tfk.callbacks.EarlyStopping(
        monitor="val_mean_iou",
        mode="max",
        patience=ES_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )
    rlr = tfk.callbacks.ReduceLROnPlateau(
        monitor="val_mean_iou",
        mode="max",
        factor=LR_FACTOR,
        patience=LR_PATIENCE,
        min_delta=LR_MIN_DELTA,
        min_lr=LR_MIN,
        verbose=0,
    )
    return [es, rlr]
