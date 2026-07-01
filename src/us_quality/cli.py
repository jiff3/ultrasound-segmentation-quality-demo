"""Command-line entry point for the ultrasound quality demo."""

from __future__ import annotations

import argparse

from us_quality import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser."""
    parser = argparse.ArgumentParser(
        prog="us-quality",
        description="Utilities for the ultrasound segmentation quality demo.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main() -> None:
    """Run the top-level CLI."""
    parser = build_parser()
    parser.parse_args()


if __name__ == "__main__":
    main()
