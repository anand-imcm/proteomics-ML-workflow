"""Independent selected-protein coexpression task entrypoint."""

from __future__ import annotations

import argparse

from engines.coexpression import DISPLAY_EXTERNAL_LIMIT, MEASURED_ALL_VS_ALL_LIMIT, RECOMMENDATION_SEED_LIMIT, run_coexpression


def main() -> None:
    parser = argparse.ArgumentParser(description=(
        f"Spearman coexpression: up to {MEASURED_ALL_VS_ALL_LIMIT} measured proteins use all-versus-all. "
        f"Larger inputs use up to {RECOMMENDATION_SEED_LIMIT} eligible seeds and display up to "
        f"{DISPLAY_EXTERNAL_LIMIT} external proteins. Scientific CSV outputs remain complete."
    ))
    parser.add_argument("--input", required=True, help="Original expression CSV, including the target column.")
    parser.add_argument("--recommended", default=None, help=f"Canonical recommendation CSV; required above {MEASURED_ALL_VS_ALL_LIMIT} measured proteins.")
    parser.add_argument("--label", required=True, help="Exact target column name.")
    parser.add_argument("--prefix", required=True, help="Current-run artifact prefix.")
    parser.add_argument("--outdir", required=True, help="Task-local output directory.")
    parser.add_argument("--covariates", nargs="*", default=[], help="Declared covariate columns to exclude.")
    parser.add_argument("--categorical-covariates", nargs="*", default=[], help="Declared categorical covariates to exclude.")
    parser.add_argument("--identifiers", nargs="*", default=["SampleID"], help="Identifier columns to exclude (default: SampleID).")
    parser.add_argument("--correlation-threshold", type=float, default=0.8, help="Strict absolute Spearman correlation threshold (default: 0.8).")
    args = parser.parse_args()
    run_coexpression(
        args.input, args.recommended, label=args.label, prefix=args.prefix, outdir=args.outdir,
        covariates=tuple(args.covariates), categorical_covariates=tuple(args.categorical_covariates),
        identifiers=tuple(args.identifiers), threshold=args.correlation_threshold,
    )


if __name__ == "__main__":
    main()
