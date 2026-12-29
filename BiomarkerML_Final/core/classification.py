from __future__ import annotations

try:
    from .task_interfaces import CLASSIFICATION_MODELS
    from .runtime_warnings import run_with_runtime_output_filter
    from .workflow_tasks import common_parser, run_classification
except ImportError:
    from task_interfaces import CLASSIFICATION_MODELS
    from runtime_warnings import run_with_runtime_output_filter
    from workflow_tasks import common_parser, run_classification


def main() -> None:
    run_with_runtime_output_filter(_main)


def _main() -> None:
    parser = common_parser("Run BiomarkerML classification task.", input_help="Original tabular CSV with the exact --label column.")
    parser.add_argument("--label", default="Label", help="Exact target column; default: Label.")
    parser.add_argument("--models", nargs="*", default=None, help="Exact case-insensitive model names: " + ", ".join(CLASSIFICATION_MODELS))
    run_classification(parser.parse_args())


if __name__ == "__main__":
    main()
