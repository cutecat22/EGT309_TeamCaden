"""Command-line entry point.  Examples (run from anywhere):

    python src/main.py                                   # everything in config.yaml
    python src/main.py --no-tuning                       # quick run with fixed settings
    python src/main.py --models random_forest --feature-sets C_with_status_and_life
    python src/main.py --config src/config.yaml
"""
import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml

from pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Machine maintenance prediction pipeline")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "src" / "config.yaml"),
                        help="path to the YAML settings file")
    parser.add_argument("--models", nargs="+", help="only run these models (default: all enabled in the config)")
    parser.add_argument("--feature-sets", nargs="+", help="only run these feature sets (default: run_feature_sets in the config)")
    parser.add_argument("--no-tuning", action="store_true", help="skip hyperparameter search (much faster)")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    args = parse_args()
    with open(args.config) as handle:
        config = yaml.safe_load(handle)

    pipeline = Pipeline(config, PROJECT_ROOT, models=args.models,
                        feature_sets=args.feature_sets, tune=not args.no_tuning)
    table = pipeline.run()
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\nModel comparison (test set):\n", table.to_string(index=False))


if __name__ == "__main__":
    main()
