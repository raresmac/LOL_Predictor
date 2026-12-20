"""CLI entry point for training and benchmarking League of Legends match outcome predictors."""

import sys

from lol_predictor.cli import train_main

if __name__ == "__main__":
    raise SystemExit(train_main(sys.argv[1:]))
