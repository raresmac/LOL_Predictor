"""CLI entry point for building versioned datasets from the Leaguepedia Cargo API."""

import sys

from lol_predictor.cli import build_dataset_main

if __name__ == "__main__":
    raise SystemExit(build_dataset_main(sys.argv[1:]))
