# Real-Time Ultrasound Segmentation + Quality Feedback Demo

![Synthetic CAMUS-style segmentation panel](assets/example_panel.png)

**Real-Time Ultrasound Segmentation + Quality Feedback Demo** is a PyTorch + Streamlit project that segments cardiac structures in 2D echocardiography images and provides real-time feedback on prediction confidence, image contrast, boundary uncertainty, and segmentation-area plausibility.

The project is designed as a reproducible research-oriented demonstration for CAMUS-style ultrasound segmentation workflows. It includes data discovery for CAMUS-like NIfTI and MHD layouts, patient-level train/validation splitting, a lightweight multi-class U-Net, evaluation metrics, inference visualizations, a Streamlit interface, and a synthetic CAMUS-like data generator so the full pipeline can be tested without downloading clinical data.

**Clinical/research disclaimer:** This project is for educational and research demonstration only. It is not a medical device and is not validated for diagnosis, treatment, clinical decision-making, or real-time clinical use.

## Why This Project Matters

Echocardiography segmentation is useful for extracting cardiac structures such as the left ventricular cavity, left ventricular myocardium, and left atrium from ultrasound images. In practical ultrasound ML research, segmentation quality is not only about final Dice or IoU values. A useful system should also communicate when predictions are uncertain, when the image has low contrast, when boundaries are ambiguous, or when the predicted anatomy is implausibly small or large.

This repository demonstrates a compact end-to-end pipeline that connects segmentation, uncertainty-aware feedback, reproducible synthetic testing, and an interactive UI. It is intentionally lightweight enough to run on CPU for smoke tests while preserving a modular structure suitable for extension.

## Features

- CAMUS-style data discovery for `.nii.gz`, `.nii`, `.mhd`, PNG, JPG, and JPEG files.
- Patient-level train/validation split to avoid patient leakage.
- Preprocessing with grayscale loading, singleton-dimension squeeze, robust intensity normalization, bilinear image resizing, and nearest-neighbor mask resizing.
- Lightweight 4-class U-Net for:
  - `0` background
  - `1` LV cavity
  - `2` LV myocardium
  - `3` left atrium
- Combined CrossEntropy + multiclass Dice training loss.
- Evaluation with per-class Dice, per-class IoU, mean foreground Dice, and mean foreground IoU.
- Inference outputs for original image, predicted mask, color overlay, entropy heatmap, side-by-side panel, and JSON feedback report.
- Quality feedback using confidence, image contrast, boundary entropy, and area plausibility.
- Streamlit app for selecting synthetic/CAMUS examples or uploading an image.
- Synthetic CAMUS-like data generator for tests, demos, and CI-friendly smoke runs.

## Project Structure

```text
app/                    Streamlit app
assets/                 Synthetic-only public demo images
configs/                Default, smoke-test, and Streamlit configs
data/                   Local data location, with committed README/.gitkeep only
docs/                   Project summaries and application-facing notes
outputs/                Ignored local outputs, checkpoints, reports, and examples
scripts/                Data generation, smoke test, export, and reporting helpers
src/us_quality/         Installable Python package
tests/                  Unit tests and end-to-end smoke test
```

## Installation

Use Python 3.10 or newer.

```bash
pip install -e ".[dev]"
```

Main dependencies include PyTorch, torchvision, NumPy, pandas, SciPy, scikit-image, Pillow, matplotlib, PyYAML, SimpleITK, nibabel, Streamlit, tqdm, pytest, and ruff.

## Synthetic Quickstart

The repository can be run without real CAMUS data by generating synthetic CAMUS-like NIfTI files.

```bash
python scripts/create_synthetic_camus.py --out data/synthetic_camus --patients 12
```

Train a CPU-friendly smoke model:

```bash
python -m us_quality.training.train \
  --data-root data/synthetic_camus \
  --out-dir outputs/smoke \
  --epochs 1 \
  --batch-size 2 \
  --image-size 128 \
  --max-patients 12
```

Evaluate the checkpoint:

```bash
python -m us_quality.training.evaluate \
  --checkpoint outputs/smoke/best_model.pt \
  --data-root data/synthetic_camus \
  --image-size 128
```

Run single-image inference:

```bash
python -m us_quality.inference.predict \
  --checkpoint outputs/smoke/best_model.pt \
  --image data/synthetic_camus/database_nifti/patient0001/patient0001_2CH_ED.nii.gz \
  --mask data/synthetic_camus/database_nifti/patient0001/patient0001_2CH_ED_gt.nii.gz \
  --out-dir outputs/predict_smoke
```

Launch the Streamlit app:

```bash
streamlit run app/streamlit_app.py
```

Run the full smoke script:

```bash
bash scripts/run_smoke_test.sh
```

## CAMUS Dataset Instructions

CAMUS is an open large-scale 2D echocardiography dataset with annotated cardiac structures. This project supports 2CH and 4CH images at ED and ES phases with paired ground-truth masks.

Do not commit CAMUS data, patient data, downloaded archives, or converted medical image files. Download CAMUS from the official Human Heart Project/CAMUS page, follow the dataset terms of use, and place the extracted data under `data/camus`.

Expected NIfTI layout:

```text
data/camus/database_nifti/patient0001/patient0001_2CH_ED.nii.gz
data/camus/database_nifti/patient0001/patient0001_2CH_ED_gt.nii.gz
```

Expected MHD layout:

```text
data/camus/training/patient0001/patient0001_2CH_ED.mhd
data/camus/training/patient0001/patient0001_2CH_ED_gt.mhd
```

Validate local data discovery:

```bash
python scripts/download_camus.py --out data/camus --validate-only
```

Train on a small real-data subset:

```bash
python -m us_quality.training.train \
  --data-root data/camus \
  --out-dir outputs/camus_small \
  --epochs 20 \
  --batch-size 4 \
  --image-size 256 \
  --max-patients 40 \
  --augment
```

## Training

Training is implemented in `src/us_quality/training/train.py` and can be run as a module:

```bash
python -m us_quality.training.train --help
```

The training script discovers paired images and masks, creates a patient-level split, trains `SmallUNet`, evaluates the validation split each epoch, saves metrics, writes calibration statistics, and stores example validation panels.

Typical outputs under `outputs/smoke/` or another experiment directory:

- `best_model.pt`
- `last_model.pt`
- `metrics.csv`
- `index.csv`
- `config.yaml`
- `calibration.json`
- `training_curves.png`
- `examples/`

Checkpoints and outputs are intentionally ignored by Git.

## Evaluation

```bash
python -m us_quality.training.evaluate \
  --checkpoint outputs/smoke/best_model.pt \
  --data-root data/synthetic_camus \
  --image-size 128
```

Evaluation writes:

- `evaluation_metrics.json`
- `evaluation_metrics.csv`
- `class_summary.csv`
- example overlays under `evaluation/examples/`

## Inference

```bash
python -m us_quality.inference.predict \
  --checkpoint outputs/smoke/best_model.pt \
  --image data/synthetic_camus/database_nifti/patient0001/patient0001_2CH_ED.nii.gz \
  --mask data/synthetic_camus/database_nifti/patient0001/patient0001_2CH_ED_gt.nii.gz \
  --out-dir outputs/predict_smoke
```

Inference saves:

- `original.png`
- `predicted_mask.png`
- `overlay.png`
- `entropy_heatmap.png`
- `panel.png`
- `report.json`

## Streamlit Demo

```bash
streamlit run app/streamlit_app.py
```

The app lets a user load a checkpoint, select an example from a discovered dataset, upload an image, run segmentation, view segmentation outputs, inspect quality feedback cards, see Dice/IoU metrics when a ground-truth mask is available, and export the current report.

The app clearly states that this is an educational/research demo and not a clinical tool.

## Quality Feedback Logic

The feedback module receives a normalized grayscale image, softmax probabilities, a predicted mask, optional inference time, and optional calibration statistics.

It computes:

- **Mean foreground confidence:** mean max softmax probability over predicted foreground pixels.
- **Contrast score:** `percentile_95(image) - percentile_5(image)`.
- **Boundary entropy:** normalized entropy averaged over a dilation/erosion boundary band.
- **Foreground area ratio:** fraction of pixels predicted as foreground.
- **Class area ratios:** per-class area fractions for LV cavity, LV myocardium, and left atrium.

Default rules:

- Confidence `>= 0.75`: high confidence.
- Confidence from `0.50` to `< 0.75`: moderate confidence, review recommended.
- Confidence `< 0.50`: low confidence.
- Contrast below `0.20`: low contrast warning, unless calibrated threshold is available.
- Boundary entropy above `0.55`: uncertain boundary warning.
- Foreground area below `0.005` or above `0.45`: implausible area warning or critical item.

Calibration can be fitted from training images and masks. These thresholds are distributional heuristics, not clinically validated criteria.

## Results Table

The table below is from a local synthetic smoke run using `bash scripts/run_smoke_test.sh` with 8 synthetic patients, 128x128 images, and 1 training epoch. It is included only as a reproducibility check, not as a model-performance claim.

| Metric | Value |
|---|---:|
| Dice LV cavity | 0.000 |
| Dice LV myocardium | 0.000 |
| Dice left atrium | 0.000 |
| Mean foreground Dice | 0.000 |
| Mean foreground IoU | 0.000 |
| Validation samples | 8 |
| Validation loss | 1.985 |

To generate a README-ready table from your own run:

```bash
python scripts/make_results_table.py \
  --metrics-json outputs/smoke/evaluation/evaluation_metrics.json \
  --out outputs/smoke/README_results.md
```

## Example Screenshots

All public images in `assets/` were generated from synthetic data only.

![Synthetic prediction overlay](assets/prediction_overlay.png)

![Synthetic entropy feedback heatmap](assets/entropy_feedback.png)

Export additional synthetic or local examples:

```bash
python scripts/export_examples.py \
  --checkpoint outputs/smoke/best_model.pt \
  --data-root data/synthetic_camus \
  --out-dir outputs/examples \
  --num-examples 5 \
  --image-size 128
```

## Limitations

- Quality feedback is heuristic.
- Thresholds are calibrated from training/validation distributions and are not clinically validated.
- The default smoke model is trained on a tiny synthetic dataset for one epoch.
- Real CAMUS performance requires a carefully designed training protocol, adequate training time, and rigorous validation.
- The demo is 2D frame-based and does not model full ultrasound video dynamics.
- The Streamlit app is a research interface, not clinical software.

## Troubleshooting

- `Could not find paired CAMUS image/mask files`: check the dataset layout or run `python scripts/create_synthetic_camus.py --out data/synthetic_camus --patients 12`.
- `ModuleNotFoundError: us_quality`: run `pip install -e ".[dev]"` from the repository root.
- `python` command not found: activate your virtual environment or use the full Python executable path.
- Streamlit cannot find a checkpoint: run the smoke training command or update the checkpoint path in the sidebar.
- Low Dice after a smoke run is expected when training for one epoch; the smoke run verifies that the pipeline executes end to end.

## Future Work

- Train and report carefully validated CAMUS baselines with cross-validation.
- Add richer ultrasound-specific augmentations.
- Improve calibration using held-out validation data and reliability analysis.
- Add temporal/video-aware quality feedback.
- Explore lightweight deployment formats such as TorchScript or ONNX.
- Add UI controls for threshold tuning, class-level inspection, and uncertainty overlays.

## CV Summary

Built a reproducible PyTorch and Streamlit research demo for CAMUS-style echocardiography segmentation with a lightweight U-Net, patient-level splitting, synthetic data generation, end-to-end tests, inference visualization, and real-time heuristic quality feedback based on confidence, contrast, boundary entropy, and segmentation-area plausibility.

## Citation

If you use CAMUS, cite the original dataset paper:

S. Leclerc, E. Smistad, J. Pedrosa, A. Ostvik, et al., "Deep Learning for Segmentation using an Open Large-Scale Dataset in 2D Echocardiography," IEEE Transactions on Medical Imaging, vol. 38, no. 9, pp. 2198-2210, Sept. 2019. doi: 10.1109/TMI.2019.2900516
