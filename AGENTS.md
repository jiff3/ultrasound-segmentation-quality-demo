# Agent Notes

This repository is an educational/research demo for CAMUS-style ultrasound segmentation and quality feedback.

## Install

Use Python 3.10 or newer.

```bash
pip install -e ".[dev]"
```

## Tests

Run the unit and smoke tests before committing changes:

```bash
pytest
```

For a full reproducibility check, run:

```bash
bash scripts/run_smoke_test.sh
```

The smoke test generates synthetic data, trains for one epoch, evaluates, runs inference, and then runs `pytest`.

## Code Style

- Use the `src/` installable package layout.
- Prefer clear, modular Python with practical type hints.
- Keep CPU execution possible for tests and smoke runs.
- Keep CLI errors explicit and helpful when data or checkpoints are missing.
- Keep Streamlit copy explicit that the project is not a clinical tool.

## Repository Hygiene

- Do not commit real CAMUS data or other patient data.
- Do not commit large checkpoints or generated outputs.
- Do not commit raw medical image files such as `.nii`, `.nii.gz`, `.mhd`, or `.raw`.
- Do not commit secrets, tokens, `.env` files, `.streamlit/secrets.toml`, caches, or virtual environments.
- Use only synthetic-data screenshots/assets for public GitHub files.
- Do not invent metrics. Only report values actually produced by running the code, and label smoke-test numbers as smoke-test numbers.
