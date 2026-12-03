# MSc Project: Prompt-Guided Pelvic Organ Segmentation

## Overview

This repository contains the source code and execution scripts developed for an MSc project on three-dimensional male pelvic organ segmentation using T2-weighted magnetic resonance imaging.

The project contains two main segmentation workflows:

1. **Baseline multi-organ segmentation**  
   A 3D U-Net receives a pelvic MRI volume and predicts a nine-class segmentation consisting of the background and eight foreground anatomical structures.

2. **Prompt-guided organ segmentation**  
   A prompt-conditioned model receives an MRI volume and an organ identifier, and returns a binary mask for the requested organ only. A lightweight rule-based text interface maps simple natural-language commands to the corresponding organ identifier.

The prompt-guided model combines a pretrained 3D U-Net backbone, a learnable organ-token encoder, feature-wise linear modulation (FiLM), and a binary segmentation head.

---

## Target Classes

The label indices used throughout the project are:

| ID | Class |
|---:|---|
| 0 | Background |
| 1 | Bladder |
| 2 | Bone |
| 3 | Obturator Internus |
| 4 | Peripheral Zone |
| 5 | Transition Zone |
| 6 | Rectum |
| 7 | Seminal Vesicle |
| 8 | Neurovascular Bundle |

---

## Repository Structure

```text
.
├── src/                     # Reusable datasets, models, and utility modules
├── scripts/                 # Executable training, inference, and evaluation scripts
├── data_interpolated/       # Local preprocessed MRI data; excluded from Git
├── checkpoint/              # Local checkpoints and experiment outputs; excluded from Git
├── .gitignore
└── README.md
```

Only the source code and scripts are included in the public repository. Medical imaging data, trained model checkpoints, and generated experimental outputs are excluded.

---

## Core Modules

### `src/custom_dataloaders.py`

Data-loading and prompt-target construction utilities.

Main functions:

- Loads paired NIfTI MRI volumes and segmentation masks.
- Creates deterministic training, validation, and test splits.
- Defines the base `mydataloader` dataset.
- Defines `PromptDatasetWrapper`.
- Dynamically converts a multiclass label volume into an organ-specific binary target.
- Returns the MRI volume, binary target, organ prompt ID, and original multiclass label.

### `src/model_prompt.py`

Prompt-guided segmentation model definitions.

Main components:

- `SimpleTextEncoder`: maps an organ identifier to a learnable prompt representation.
- `FiLMLayer`: generates channel-wise scaling and shifting parameters from the prompt representation.
- `PromptGuidedUNet`: combines the 3D U-Net backbone, prompt encoder, FiLM conditioning, and binary segmentation head.
- Supports either freezing or fine-tuning the U-Net backbone.

### `src/text_prompt_utils.py`

Rule-based natural-language prompt parsing.

Main functions:

- Defines the supported organ identifiers and names.
- Defines English and Chinese organ synonyms.
- Normalises user-entered text.
- Maps commands such as `"please segment the bladder"` to the corresponding organ identifier.
- Detects unsupported or ambiguous prompts.

### `src/utils.py`

Utilities used by the baseline segmentation model.

Main functions:

- Dice-loss calculation.
- Combined Dice and cross-entropy segmentation loss.
- Multiclass Dice evaluation.
- Tensor-conversion and training utilities.

---

## Executable Scripts

### `scripts/data_interpolate.py`

Preprocesses the MRI volumes and masks.

- Resizes each volume to `192 × 192 × 48`.
- Uses linear interpolation for MRI volumes.
- Uses nearest-neighbour interpolation for segmentation labels.
- Applies centre cropping or padding to obtain the exact target shape.

### `scripts/main.py`

Trains the baseline nine-class 3D U-Net.

- Builds the MONAI 3D U-Net.
- Loads the training and validation datasets.
- Supports training-time augmentation.
- Uses a combined Dice and cross-entropy loss.
- Evaluates class-wise validation Dice.
- Saves the best baseline checkpoint.

### `scripts/inference.py`

Runs inference using the trained baseline model.

- Loads the nine-class baseline checkpoint.
- Performs validation- or test-set inference.
- Converts multiclass logits to hard labels using `argmax`.
- Saves multiclass NIfTI predictions.

### `scripts/evaluate_baseline.py`

Evaluates the baseline model on the validation or test set.

- Computes hard per-organ Dice scores.
- Reports per-organ mean and standard deviation.
- Reports the macro foreground Dice.
- Saves per-case and summary CSV files.

### `scripts/train_prompt.py`

Trains the prompt-guided segmentation model.

- Loads compatible weights from the trained baseline U-Net.
- Uses `PromptDatasetWrapper` to generate organ-specific binary targets.
- Fine-tunes the U-Net backbone using a lower learning rate.
- Trains the prompt encoder, FiLM layer, and binary head using a higher learning rate.
- Evaluates all eight organ prompts after every epoch.
- Saves the checkpoint with the highest mean validation Dice.

### `scripts/evaluate_prompt.py`

Evaluates prompt-guided segmentation.

- Applies all eight organ prompts to each MRI volume.
- Computes target Dice.
- Computes off-target Dice.
- Generates the prompt confusion matrix.
- Saves per-case metrics and summary CSV files.
- Optionally saves multi-prompt qualitative visualisations and NIfTI predictions.

### `scripts/threshold_sensitivity.py`

Performs validation-set threshold analysis.

- Evaluates multiple binary decision thresholds.
- Computes target Dice and off-target Dice.
- Computes the target-to-off-target control gap.
- Computes the predicted-to-ground-truth volume ratio.
- Supports selection of the final threshold using validation data only.

### `scripts/interactive_text_prompt.py`

Demonstrates the lightweight natural-language interface.

- Accepts a simple text command.
- Maps the command to an organ identifier using `text_prompt_utils.py`.
- Applies the corresponding prompt to the trained model.
- Generates a binary organ mask.
- Saves a qualitative visualisation and optionally a NIfTI prediction.

### `scripts/visualize.py`

Generates visual outputs for analysis and reporting.

- Visualises MRI volumes, ground-truth masks, and model predictions.
- Produces qualitative segmentation figures.
- Produces training-loss and validation-Dice plots.

---

## Main Dependencies

The implementation uses the following main Python packages:

- PyTorch
- MONAI
- NiBabel
- NumPy
- SciPy
- Matplotlib

A CUDA-enabled GPU is recommended for training the full 3D models.

---

## Expected Data Organisation

The local preprocessed data directory is expected to contain paired image and mask files:

```text
data_interpolated/
├── patient_001_img.nii
├── patient_001_mask.nii
├── patient_002_img.nii
├── patient_002_mask.nii
└── ...
```

Image files must contain `img.nii` in their names, and the corresponding labels must use the matching `mask.nii` name.

---

## Typical Workflow

### 1. Preprocess the data

```bash
python -m scripts.data_interpolate
```

### 2. Train the baseline 3D U-Net

```bash
python -m scripts.main --augmentation
```

### 3. Evaluate the baseline model

```bash
python -m scripts.evaluate_baseline \
    --phase test \
    --output_dir checkpoint/baseline_eval_test
```

### 4. Train the prompt-guided model

```bash
python -m scripts.train_prompt
```

### 5. Select the binary threshold using the validation set

```bash
python -m scripts.threshold_sensitivity \
    --phase valid \
    --thresholds 0.5 0.4 0.3 0.2 0.1 \
    --output_dir checkpoint/threshold_sensitivity_valid
```

### 6. Evaluate the prompt-guided model on the test set

```bash
python -m scripts.evaluate_prompt \
    --phase test \
    --threshold 0.4 \
    --output_dir checkpoint/prompt_eval_test_t04
```

To save qualitative multi-prompt figures:

```bash
python -m scripts.evaluate_prompt \
    --phase test \
    --threshold 0.4 \
    --output_dir checkpoint/prompt_eval_test_t04 \
    --save_png \
    --num_vis_cases 60
```

### 7. Run the text-prompt demonstration

```bash
python -m scripts.interactive_text_prompt \
    --phase test \
    --case_index 0 \
    --prompt_text "please segment the bladder" \
    --threshold 0.4 \
    --output_dir checkpoint/text_prompt_demo
```

---

## Data, Checkpoints, and Outputs

The following items are intentionally not included in this repository:

- Original or preprocessed medical imaging data.
- NIfTI image and mask files.
- Trained model checkpoints.
- Validation and test prediction files.
- Generated CSV metrics and qualitative figures.
- Other experiment outputs.

These files are excluded through `.gitignore` because they are large and may contain restricted medical imaging data.

The repository contains only the source code and scripts required to reproduce the project workflow when the appropriate data are available.

---

## Code Availability

This repository accompanies the MSc project report on prompt-guided pelvic organ segmentation. The source code is provided for academic review and reproducibility of the implemented workflow.