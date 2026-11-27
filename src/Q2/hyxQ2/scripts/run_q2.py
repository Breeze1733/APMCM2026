"""Run the fused half-second Q2 reconstruction, mechanism, open-bound delay and Q3 handoff pipeline."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_TICKS = ROOT / "src/Q0/hyxQ0/results/q0_half_second_row_mapping.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ticks", type=Path, default=None,
        help="CSV of half-second ticks for complete segments (defaults to Q0 calibrated mapping unless --nominal is set)",
    )
    parser.add_argument(
        "--nominal", action="store_true",
        help="run on uncalibrated nominal 0.5 s row order instead of Q0 calibrated ticks",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="optional custom output directory (defaults to src/Q2/hyxQ2/results/ and src/Q2/hyxQ2/figures/)",
    )
    args = parser.parse_args()

    mapping = None if args.nominal else (args.ticks if args.ticks is not None else DEFAULT_TICKS)
    from pipeline_q2 import run
    run(mapping, args.output)


if __name__ == "__main__":
    main()
