import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.overall_benchmark import _plot_all_model_roc, _read_roc_artifact
from core.task_interfaces import CLASSIFICATION_MODELS
from core.workflow_tasks import _classification_model_keys


def parse_arguments():
    parser = argparse.ArgumentParser(description="Plot verified ROC evidence for selected models.")
    parser.add_argument("-m", "--models", nargs="+", choices=CLASSIFICATION_MODELS, required=True)
    parser.add_argument("-p", "--prefix", required=True, help="Output prefix including its directory.")
    return parser.parse_args()


def plot_roc(model_abbrs, file_prefix):
    curves = []
    models = list(dict.fromkeys(model_abbrs))
    for model, key in zip(models, _classification_model_keys(models)):
        path = Path(f"{file_prefix}_{key}_roc_data.npy")
        if path.is_file():
            curves.extend(_read_roc_artifact(path, model, legacy=True, verify_binding=True))
    if curves:
        _plot_all_model_roc(curves, "ROC Curves for Selected Models", f"{file_prefix}_overall_roc_curves.png")


if __name__ == "__main__":
    args = parse_arguments()
    plot_roc(args.models, args.prefix)
