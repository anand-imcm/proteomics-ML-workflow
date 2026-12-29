from __future__ import annotations

try:
    from .task_interfaces import REGRESSION_MODELS
    from .workflow_tasks import common_parser, run_regression_shap
except ImportError:
    from task_interfaces import REGRESSION_MODELS
    from workflow_tasks import common_parser, run_regression_shap


def main() -> None:
    parser = common_parser("Run BiomarkerML regression SHAP task.", input_help="Localized fitted-model artifact directory; also supply --prefix and --models.")
    parser.add_argument("--models", nargs="*", default=None, help="Exact case-insensitive model names: " + ", ".join(REGRESSION_MODELS))
    parser.add_argument("--num_features", type=int, default=20)
    parser.add_argument("--species", type=int, default=9606)
    parser.add_argument("--offline", action="store_true")
    run_regression_shap(parser.parse_args())


if __name__ == "__main__":
    main()
