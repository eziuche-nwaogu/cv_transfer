# Automated Quality Control with Transfer Learning
### Manufacturing Defect Detection using ResNet-50 (Discovery-to-Action Framework)

## Project Overview

This project adapts a pre-trained ResNet-50 convolutional neural network, via transfer learning,
into a binary quality-control classifier for a manufacturing client. The model looks at an image
of a metal casting and predicts whether it is **defective** or **ok**, then that probability is
translated into an automated robotic-arm decision (reject / hold for human review / pass).

The work is organized using the **Discovery-to-Action (DTA)** framework:

1. **Discovery Phase** — understand and prepare the image data
2. **Technical Phase ("Brain Swap")** — replace the classification head of a frozen pre-trained
   CNN with a new binary head
3. **Action Phase** — turn model output into real factory automation logic

## Dataset

**Casting Product Image Data for Quality Inspection** (Kaggle, by Ravirajsinh Rathod)
🔗 https://www.kaggle.com/datasets/ravirajsinh45/casting-product-image-data-for-quality-inspection

Top-view images of a submersible pump impeller casting, pre-split into `train/` and `test/`
folders, each containing:
- `def_front/` — defective castings
- `ok_front/` — non-defective (ok) castings

### How to get it

**Option A — Kaggle CLI**
```bash
pip install kaggle
# place your API token at ~/.kaggle/kaggle.json (from kaggle.com/settings)
kaggle datasets download -d ravirajsinh45/casting-product-image-data-for-quality-inspection
unzip casting-product-image-data-for-quality-inspection.zip -d data
```

**Option B — Manual download**
1. Open the Kaggle dataset link above.
2. Click **Download**.
3. Unzip the archive into a `data/` folder at the project root.

**Option C — `kagglehub`**
```python
import kagglehub
path = kagglehub.dataset_download("ravirajsinh45/casting-product-image-data-for-quality-inspection")
```

Expected folder layout after extraction:
```
data/
  casting_data/
    train/
      def_front/
      ok_front/
    test/
      def_front/
      ok_front/
```
> Kaggle's zip sometimes adds an extra nested `casting_data/casting_data/` level — the notebook
> checks for both layouts automatically, but confirm the path if `flow_from_directory` reports 0
> images found.

## Transfer Learning Workflow

**1. Preprocessing**
- Images resized to **224×224** (ResNet-50's native input size)
- Normalized with `tensorflow.keras.applications.resnet50.preprocess_input`, matching the exact
  normalization ResNet-50 was originally trained with

**2. Data augmentation** (training set only, via `ImageDataGenerator`)
- Horizontal + vertical flips (camera has no fixed "up" orientation)
- Small rotations (±15°) and zoom (±15%) to simulate rig misalignment/focus variance
- Test set is left un-augmented so evaluation reflects real inspection conditions

**3. Train/test organization**
- Uses the dataset's existing `train/` / `test/` split
- A 15% validation split is carved out of `train/` for monitoring during training

**4. Base model ("Brain Swap")**
- `ResNet50(weights="imagenet", include_top=False, input_shape=(224,224,3))`
- `base_model.trainable = False` — the pre-trained convolutional weights are frozen so the small
  casting dataset only trains a new lightweight head, avoiding catastrophic overfitting

**5. Custom classification head**
```
GlobalAveragePooling2D → Dense(128, ReLU) → Dropout(0.3) → Dense(1, Sigmoid)
```
Output is a single probability = **P(defective)**.

**6. Training**
- Loss: `binary_crossentropy`; Optimizer: `Adam(lr=1e-4)`
- Metrics: accuracy, precision, recall
- 12 epochs with `EarlyStopping` and `ReduceLROnPlateau` as safety nets
- Training/validation loss and accuracy curves are plotted

## Performance Metrics

The notebook produces, on the held-out `test/` set:
- A full `sklearn.metrics.classification_report` (precision, recall, F1 per class)
- A confusion matrix

> Exact numbers depend on the run (seeded, but hardware/TF-version float behavior can vary
> slightly). In quality control, **recall on the defective class** is the metric to watch most
> closely — a missed defect (false negative) is typically far costlier than a false alarm.

## Factory Decision Logic

Model output (`P(defect)`) is mapped to a three-tier robotic-arm action:

| P(defect) | Action |
|---|---|
| **≥ 0.85** | **REJECT** — robotic arm automatically diverts the part to scrap/rework |
| **0.50 – 0.85** | **HOLD FOR HUMAN REVIEW** — routed to a manual inspection station |
| **< 0.50** | **PASS** — part continues down the line |

The conservative 0.85 auto-reject threshold trades a small amount of recall for far fewer good
parts being scrapped by mistake — usually the more expensive error on a live production line.

## Architectural Rationale: GlobalAveragePooling2D vs. Flatten

`GlobalAveragePooling2D` was chosen over `Flatten` for three reasons:

1. **Parameter reduction** — Flatten on ResNet-50's `7×7×2048` output produces a ~100k-length
   vector, ballooning the first Dense layer's parameter count; GAP compresses this to 2048 values,
   roughly 50× fewer parameters into the head — critical for a small dataset.
2. **Spatial awareness / invariance** — defects can appear anywhere on the casting surface; GAP
   avoids overfitting to *where* a feature activated, unlike Flatten which preserves positional
   structure.
3. **Overfitting mitigation** — fewer head parameters plus reduced positional memorization both
   improve generalization to new, unseen casting images.

## Limitations & Next Steps

**Limitations**
- Trained on a single part geometry (impeller castings); generalization to other parts/lighting
  is not guaranteed without re-validation.
- 224×224 downsampling may lose very fine defects (hairline cracks, tiny pinholes).
- Labels reflect a single annotation pass — no inter-rater agreement data available.
- Backbone stays frozen in this version; no fine-tuning of ResNet-50's top blocks yet.

**Threshold tuning**
- The 0.85 / 0.50 thresholds are starting points, not constants — tune them against the client's
  actual cost ratio of missed defects vs. false rejects, ideally via a precision-recall/cost-curve
  analysis on more data.
- Re-validate thresholds whenever camera, lighting, or part design changes.

**Next steps for real-world deployment**
1. Fine-tune the top ResNet-50 blocks on a larger, plant-specific dataset.
2. Add production monitoring for input-distribution/confidence drift.
3. Build a human-in-the-loop pipeline: feed `HOLD_FOR_REVIEW` verdicts back into retraining data.
4. Add defect localization (Grad-CAM, detection/segmentation) so operators can see *where* a
   defect is predicted.
5. Latency/throughput testing before wiring model output into the actual robotic-arm PLC.

## Repository Contents

```
.
├── transfer_learning_quality_control.ipynb   # Full notebook: preprocessing → training → evaluation → action logic
├── README.md                                 # This file
└── data/                                      # (not committed) — download per instructions above
```

## How to Run

```bash
pip install tensorflow scikit-learn matplotlib kaggle
# download the dataset (see "How to get it" above)
jupyter notebook transfer_learning_quality_control.ipynb
```
