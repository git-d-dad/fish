"""Command-line parameter counting for configured model variants."""
from __future__ import annotations

import argparse
import json

from .parameters import parameter_statistics

def main() -> None:
    from ..experiments import get_experiments
    from ..models import build_model_from_config

    parser = argparse.ArgumentParser(description="Count GLI-RGFNet registered model parameters.")
    parser.add_argument("--variants", default="M8", help="M/A identifier, comma-separated identifiers, or all")
    parser.add_argument("--feature-dim", type=int, default=256)
    parser.add_argument("--classes", type=int, default=3)
    args = parser.parse_args()
    config = {"num_classes": args.classes, "model": {"feature_dim": args.feature_dim}}
    results = {}
    for experiment in get_experiments(args.variants):
        model = build_model_from_config(config, experiment)
        results[experiment["experiment_id"]] = parameter_statistics(model)
        del model
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
