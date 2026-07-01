"""Download or validate a user-provided CAMUS dataset.

This helper does not include credentials, bypass access controls, or redistribute
CAMUS. Users must obtain the dataset from the official provider and comply with
its terms of use.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

from us_quality.data.discover import discover_camus_samples


def _display_path(path: Path) -> str:
    return path.as_posix()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download or validate CAMUS data.")
    parser.add_argument("--out", default="data/camus", help="Output CAMUS data directory.")
    parser.add_argument("--url", default=None, help="Optional URL to a CAMUS zip archive.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing CAMUS.zip.")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate an existing CAMUS directory.",
    )
    return parser


def _print_manual_instructions(out_dir: Path) -> None:
    root = _display_path(out_dir)
    print("No URL provided.")
    print("Please download CAMUS from the official CAMUS/Human Heart Project page.")
    print(f"Place the extracted dataset under {root}.")
    print("Expected paired files:")
    print(f"  {root}/database_nifti/patient0001/patient0001_2CH_ED.nii.gz")
    print(f"  {root}/database_nifti/patient0001/patient0001_2CH_ED_gt.nii.gz")
    print("or MHD equivalents.")
    print("Other common layouts are also supported, for example:")
    print(f"  {root}/training/patient0001/patient0001_2CH_ED.mhd")
    print(f"  {root}/training/patient0001/patient0001_2CH_ED_gt.mhd")
    print("After placing data, run:")
    print(f"  python scripts/download_camus.py --out {root} --validate-only")


def _download_zip(url: str, zip_path: Path, force: bool) -> None:
    if zip_path.exists() and not force:
        print(f"Archive already exists: {zip_path}")
        print("Use --force to download it again.")
        return
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading CAMUS archive to {zip_path}")
    urlretrieve(url, zip_path)


def _extract_zip(zip_path: Path, out_dir: Path) -> None:
    if not zip_path.exists():
        raise FileNotFoundError(f"Archive was not found: {zip_path}")
    print(f"Extracting {zip_path} to {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(str(zip_path), str(out_dir), "zip")


def _validate_camus(out_dir: Path) -> int:
    try:
        samples = discover_camus_samples(out_dir)
    except (FileNotFoundError, NotADirectoryError) as exc:
        print(str(exc))
        return 1

    if samples.empty:
        root = _display_path(out_dir)
        print(f"No paired CAMUS image/mask samples were found under {root}.")
        print("Expected paired files:")
        print(f"  {root}/database_nifti/patient0001/patient0001_2CH_ED.nii.gz")
        print(f"  {root}/database_nifti/patient0001/patient0001_2CH_ED_gt.nii.gz")
        print("or MHD equivalents.")
        return 1

    patient_count = samples["patient_id"].nunique()
    print(f"Found {len(samples)} paired image/mask samples from {patient_count} patients")
    return 0


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    out_dir = Path(args.out)

    if args.validate_only:
        raise SystemExit(_validate_camus(out_dir))

    if not args.url:
        _print_manual_instructions(out_dir)
        return

    zip_path = out_dir / "CAMUS.zip"
    try:
        _download_zip(args.url, zip_path, force=args.force)
        if not zipfile.is_zipfile(zip_path):
            raise ValueError(f"Downloaded file is not a valid zip archive: {zip_path}")
        _extract_zip(zip_path, out_dir)
    except Exception as exc:
        print(f"Failed to download or extract CAMUS archive: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    raise SystemExit(_validate_camus(out_dir))


if __name__ == "__main__":
    main()
