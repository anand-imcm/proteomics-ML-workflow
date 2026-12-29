from __future__ import annotations

try:
    from .workflow_tasks import common_parser, run_pdf_report
except ImportError:
    from workflow_tasks import common_parser, run_pdf_report


def main() -> None:
    parser = common_parser("Build BiomarkerML PDF report.", input_help="Localized completed-run directory; copied into this task's output before reporting.")
    parser.add_argument("--offline", action="store_true", help="Reuse local annotation without external requests.")
    parser.add_argument("--refresh-ppi-layout", action="store_true",
                        help="Regenerate verified network graphics from localized scientific evidence; no retrieval or fitting.")
    run_pdf_report(parser.parse_args())


if __name__ == "__main__":
    main()
