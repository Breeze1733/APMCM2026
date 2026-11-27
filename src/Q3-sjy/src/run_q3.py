"""Q3 target preparation, fold features, prefix replay and outer LOHO evaluation."""

import argparse
from importlib.metadata import version
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter


def input_step(step):
    report = dict(snapshot="8c826cd", python=platform.python_version(), imports={}, files=[], heats=[],
                  clock="Q0 segment-local grid_seconds (reconstructed receipt time)",
                  cum_o2_source="raw workbook via Q1 data_io.load_heat",
                  primary_truth_source="raw workbook gas at matched observed sequence")
    results = Path(__file__).resolve().parents[1] / "results"
    results.mkdir(parents=True, exist_ok=True)
    try:
        import q3_data

        q3_data.check_files(report)
        modules = q3_data.frozen_modules(report)
        heats = q3_data.load_heats(modules["data_io"], report)
        report["versions"] = {p: version(p) for p in ("numpy", "pandas", "scipy", "numba", "scikit-learn")}
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        path = results / "q3_input_check.json"
        payload = json.dumps(report, indent=2, ensure_ascii=False)
        # In a team export this audit also supplies the reference hashes for a retry.
        if report.get("status") == "passed" or not path.exists() or (results.parent / "checksums/inputs.sha256").exists():
            temporary = path.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(payload + "\n", encoding="utf-8")
            temporary.replace(path)
        print(json.dumps(report, indent=2, ensure_ascii=True), flush=True)

    if step == "targets":
        coverage = q3_data.write_targets(heats, modules)
        print(coverage.loc[coverage.role == "test"].to_string(index=False))
        print(f"{len(coverage)} fold/heat pairs passed the gas-masking and exclusion checks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", required=True,
                        choices=["check", "targets", "features", "models", "prefix-check", "final",
                                 "plots", "evaluate", "explore"])
    parser.add_argument("--folds", help="Features only. Comma-separated outer test heats (default: all ten).")
    parser.add_argument("--workers", type=int, help="Features or final fit. Concurrent frame workers (default: 20).")
    args = parser.parse_args()
    if args.step not in ("features", "final") and (args.folds is not None or args.workers is not None):
        parser.error("--folds and --workers apply only to --step features")
    workers = 20 if args.workers is None else args.workers
    if not 1 <= workers <= 61:
        parser.error("--workers must be between 1 and 61 for Windows ProcessPoolExecutor")
    try:
        folds = list(range(1, 11)) if args.folds is None else [int(s) for s in args.folds.split(",")]
    except ValueError:
        parser.error("--folds expects comma-separated integers, e.g. 1,2,3")
    if len(set(folds)) != len(folds) or any(f not in range(1, 11) for f in folds):
        parser.error("--folds expects distinct heat numbers in 1..10")

    sys.dont_write_bytecode = True
    os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parents[1] / "scratch/cache/matplotlib")
    started = perf_counter()
    if args.step in ("check", "targets"):
        input_step(args.step)
    elif args.step == "plots":
        from plot_q3 import run_plots
        run_plots()
    elif args.step == "evaluate":
        from q3_evaluate import run_evaluation
        run_evaluation()
    else:
        # Set before importing numerical libraries, including in subsequently spawned workers.
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = "1"
        os.environ["NUMBA_CACHE_DIR"] = str(Path(__file__).resolve().parents[1] / "scratch/cache/numba")
        if args.step == "models":
            from q3_models import run_models
            run_models()
        elif args.step == "explore":
            from q3_explore import run_explore
            run_explore()
        elif args.step == "final":
            from q3_models import fit_final_model
            fit_final_model(workers)
        else:
            from q3_data import frozen_modules, load_heats
            from q3_features import prefix_check, run_features
            modules = frozen_modules({"imports": {}})
            if args.step == "prefix-check":
                prefix_check(modules, load_heats(modules["data_io"], {"heats": []}))
            else:
                run_features(folds, workers, modules)
    print(f"{args.step} completed in {perf_counter() - started:.3f} s.")


if __name__ == "__main__":
    main()
