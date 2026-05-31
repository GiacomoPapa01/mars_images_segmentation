# Martian Terrain Segmentation — U-Net + ASPP

**Pixel-level semantic segmentation of Mars surface imagery into 5 terrain classes.**  
Final result: **Mean IoU 78.03%** on the validation set (Background excluded).

*Developed as part of the Artificial Neural Networks and Deep Learning course, Politecnico di Milano.*  
*Original competition hosted on Kaggle.*

---

## Problem

Given grayscale Mars surface images (64×128 px) acquired by the NASA Curiosity rover, classify every pixel into one of 5 terrain categories:

| Label | Class | Description |
|-------|-------|-------------|
| 0 | Background | Sky, rover parts, image borders |
| 1 | Soil | Fine-grained regolith |
| 2 | Bedrock | Exposed rock substrate |
| 3 | Sand | Loose sediment deposits |
| 4 | Big Rock | Discrete boulders and large rocks |

Key challenges:
- **Extreme pixel-level class imbalance**: Background alone represents ~60% of all pixels; Big Rock < 1%.
- **Visual similarity**: Sand and Soil are often indistinguishable at the texture level.
- **Label noise**: the original dataset contained mislabelled Big Rock regions requiring manual correction.
- **Rare class detection**: a model that ignores Big Rock entirely would still achieve > 95% pixel accuracy.

---

## Project Structure

```
mars_segmentation/
│
├── train.py              # Main entry point — runs the full pipeline end-to-end
│
├── src/
│   ├── config.py         # All hyperparameters and paths in one place
│   ├── data_loader.py    # Load, clean, normalise, visualise
│   ├── augmentation.py   # Paired image+mask augmentation, tf.data pipelines
│   ├── model.py          # U-Net + ASPP architecture, compile, callbacks
│   └── evaluation.py     # Mean IoU, per-class IoU, prediction plots
│
├── data/                 # Raw .npz files (not included in the repo)
│   ├── mars_for_students.npz
│   ├── updated_dataset_orrible.npz
│   └── updated_dataset.npz
│
└── outputs/              # Saved model files
```

---

## Architecture

```
Input (64 × 128 × 1)
       │
       ▼
  Encoder Block 1  [Conv×2 → 32ch]  ──────────────────── skip ──┐
       │ MaxPool                                                   │
  Encoder Block 2  [Conv×2 → 64ch]  ────────────── skip ──┐      │
       │ MaxPool                                            │      │
  Encoder Block 3  [Conv×2 → 128ch] ────── skip ──┐        │      │
       │ MaxPool                                   │        │      │
       ▼                                           │        │      │
  ASPP Bottleneck (256ch)                          │        │      │
  · Conv 1×1   (rate  1)  ─┐                      │        │      │
  · Conv 3×3   (rate  6)   ├── concat → Conv 1×1  │        │      │
  · Conv 3×3   (rate 12)   │                       │        │      │
  · Conv 3×3   (rate 18)  ─┘                       │        │      │
  · GlobalAvgPool branch                           │        │      │
       │                                           │        │      │
  Decoder Block 1  [UpSample + Conv×2 → 128ch] ←──┘        │      │
  Decoder Block 2  [UpSample + Conv×2 →  64ch] ←───────────┘      │
  Decoder Block 3  [UpSample + Conv×2 →  32ch] ←────────────────── ┘
       │
  Conv 1×1 → 5 classes (softmax)
       │
  Output (64 × 128 × 5)
```

---

## Key Design Decisions

### U-Net Skip Connections
The encoder progressively reduces spatial resolution while increasing semantic depth. Without skip connections, the decoder would reconstruct spatial details from scratch — this leads to blurry boundaries. Skip connections feed high-resolution feature maps directly from the encoder into the decoder, preserving fine-grained edges and texture information.

### ASPP Bottleneck
After 3 MaxPool layers the feature map is 8×16 px. A standard 3×3 convolution at this scale sees a very limited context. ASPP applies multiple parallel dilated convolutions:

| Branch | Dilation | Effective receptive field |
|--------|----------|--------------------------|
| Conv 1×1 | 1 | 1×1 |
| Conv 3×3 | 6 | 13×13 |
| Conv 3×3 | 12 | 25×25 |
| Conv 3×3 | 18 | 37×37 |
| GlobalAvgPool | — | full image |

This allows the model to integrate both local texture (small rocks) and global scene context (image-wide terrain type) simultaneously.

### Focal Loss with Per-Class Alpha
Standard cross-entropy applied to imbalanced segmentation leads to the model ignoring rare classes. Focal Loss adds a modulating factor `(1−p)^γ` that down-weights easy pixels:

```
FL(p_t) = −α_t · (1 − p_t)^γ · log(p_t)
```

Manual alpha weights were tuned based on class frequency analysis:

| Class | Alpha | Rationale |
|-------|-------|-----------|
| Background | 0.0 | Ignored — trivially easy, would dominate gradients |
| Soil | 4.0 | Common but not trivial |
| Bedrock | 5.0 | Less frequent, harder boundaries |
| Sand | 5.5 | Visual overlap with Soil |
| Big Rock | 50.0 | Extremely rare, critical to detect |

### Label Refinement
The original dataset contained systematic mislabelling of Big Rock pixels (boundaries extended too far into Soil/Bedrock regions). Two hand-curated correction datasets were merged in, replacing the original incorrectly-labelled images. This prevented the model from learning contradictory annotations for the same image.

### Paired Augmentation
All spatial transforms (horizontal flip, vertical flip) are applied identically to both image and mask using a shared random seed. Applying a flip to the image but not the mask would create misaligned training pairs and degrade performance.

### Mean IoU as Metric (not Accuracy)
A model predicting "Background" for every pixel achieves ~80% pixel accuracy. Mean IoU evaluates each class independently and is robust to imbalance. Background is excluded from the mean to avoid masking poor performance on rare classes.

---

## Results

| Metric | Value |
|--------|-------|
| Mean IoU (excl. Background) | **78.03%** |
| Validation set size | 350 images |

Typical per-class IoU pattern:
- Soil and Bedrock: highest (most training data)
- Sand: moderate (gradual boundaries with Soil)
- Big Rock: lowest but significant (extreme rarity, high alpha compensates)

---

## How to Run

**1. Install dependencies**
```bash
pip install tensorflow scikit-learn matplotlib seaborn scipy numpy
```

**2. Set data paths** in `src/config.py`:
```python
# For Kaggle (default):
MAIN_NPZ = "/kaggle/input/martemarte/mars_for_students.npz"

# For Google Colab:
MAIN_NPZ = "/gdrive/My Drive/Challenge2_Mars/mars_for_students.npz"
```

**3. Train**
```bash
python train.py
```

---

## Notes on Reproducibility

All random operations use `SEED = 42` set across:
- Python `random`
- NumPy
- TensorFlow / Keras
- `sklearn.utils.shuffle`

Results may vary slightly across different GPU hardware due to non-deterministic CUDA operations in TensorFlow's conv kernels.
