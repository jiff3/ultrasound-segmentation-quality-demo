# Data Directory

Do not commit real CAMUS data, patient data, downloaded archives, generated checkpoints, or other large artifacts. The repository is configured so local data stays out of version control.

## Real CAMUS Data

Download CAMUS from the official Human Heart Project/CAMUS page and follow the provider's access process and terms of use. This project does not include credentials and does not redistribute the dataset.

Place the extracted dataset under:

```text
data/camus/
```

Supported paired layouts include:

```text
data/camus/database_nifti/patient0001/patient0001_2CH_ED.nii.gz
data/camus/database_nifti/patient0001/patient0001_2CH_ED_gt.nii.gz
```

and MHD-style equivalents such as:

```text
data/camus/training/patient0001/patient0001_2CH_ED.mhd
data/camus/training/patient0001/patient0001_2CH_ED_gt.mhd
```

Validate local data with:

```bash
python scripts/download_camus.py --out data/camus --validate-only
```

## Synthetic Data

Use synthetic CAMUS-like data for tests and smoke runs without downloading CAMUS:

```bash
python scripts/create_synthetic_camus.py --out data/synthetic_camus --patients 12
```

## Small Real-Data Training Run

After placing CAMUS under `data/camus`, train on a small patient subset with:

```bash
python -m us_quality.training.train --data-root data/camus --out-dir outputs/camus_small --epochs 20 --batch-size 4 --image-size 256 --max-patients 40 --augment
```

This project is an educational/research demo and is not a clinical device.
