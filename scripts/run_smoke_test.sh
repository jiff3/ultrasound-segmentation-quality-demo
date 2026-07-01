#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python}"
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"

"${PYTHON_BIN}" scripts/create_synthetic_camus.py \
  --out data/synthetic_camus \
  --patients 8 \
  --height 128 \
  --width 128
echo "Synthetic data created"

"${PYTHON_BIN}" -m us_quality.training.train \
  --data-root data/synthetic_camus \
  --out-dir outputs/smoke \
  --epochs 1 \
  --batch-size 2 \
  --image-size 128 \
  --max-patients 8
echo "Training completed"

"${PYTHON_BIN}" -m us_quality.training.evaluate \
  --checkpoint outputs/smoke/best_model.pt \
  --data-root data/synthetic_camus \
  --image-size 128
echo "Evaluation completed"

"${PYTHON_BIN}" -m us_quality.inference.predict \
  --checkpoint outputs/smoke/best_model.pt \
  --image data/synthetic_camus/database_nifti/patient0001/patient0001_2CH_ED.nii.gz \
  --mask data/synthetic_camus/database_nifti/patient0001/patient0001_2CH_ED_gt.nii.gz \
  --out-dir outputs/predict_smoke
echo "Prediction completed"

"${PYTHON_BIN}" -m pytest
echo "All tests passed"
