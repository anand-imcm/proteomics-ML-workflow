from __future__ import annotations

try:
    from .workflow_tasks import common_parser, run_ppi
except ImportError:
    from workflow_tasks import common_parser, run_ppi


def main() -> None:
    parser = common_parser("Run BiomarkerML PPI task.", input_help="Canonical recommended-biomarker CSV or directory containing it.")
    parser.add_argument("--protein_expression", default=None, help="Required original measured protein-expression CSV; never a selected-feature matrix.")
    parser.add_argument("--species", type=int, default=9606)
    parser.add_argument("--label", default="Label", help="Exact original expression target column.")
    parser.add_argument("--identifiers", nargs="*", default=["SampleID"])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--top_n", type=int, default=100)
    parser.add_argument("--score_threshold", type=int, default=400, help="STRING request prefilter for expansion; combined_score_threshold is the final edge threshold.")
    parser.add_argument("--combined_score_threshold", type=int, default=800, help="Final STRING confidence threshold for both networks.")
    parser.add_argument("--expanded_limit", type=int, default=5, help="Legacy compatibility option; direct-only expansion has no count cap.")
    parser.add_argument("--correlation_method", default="spearman", choices=["spearman", "pearson", "kendall"], help="PPI candidate screening only; independent coexpression remains Spearman.")
    parser.add_argument("--correlation_threshold", type=float, default=0.8)
    run_ppi(parser.parse_args())


if __name__ == "__main__":
    main()
