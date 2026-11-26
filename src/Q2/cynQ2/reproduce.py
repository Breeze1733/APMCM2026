"""Recompute the ten-heat Q2 analysis or rebuild the self-contained technical report."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPORT = "第二问建模报告"
MANUSCRIPT = "第二问技术报告.md"


def run(*args):
    subprocess.run(list(map(str, args)), check=True, cwd=ROOT)


def script(name, *args):
    run(sys.executable, ROOT / "scripts" / name, *args)


def build_report():
    run("pandoc", "--from=markdown+raw_tex", "--to=latex", "--top-level-division=section",
        "--template=report_template.tex", MANUSCRIPT, "-o", REPORT + ".tex")
    run("latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error",
        "-jobname=q2", "-outdir=build", REPORT + ".tex")
    shutil.copy2(ROOT / "build/q2.pdf", ROOT / (REPORT + ".pdf"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-raw", action="store_true", help="Reuse results/signals/raw.csv after extraction")
    parser.add_argument("--data", type=Path, help="B problem Data folder containing the corrected first heat and attachments 2 to 10")
    parser.add_argument("--report-only", action="store_true", help="Rebuild report from the supplied final figures")
    parser.add_argument("--with-report", action="store_true", help="Rebuild report after all checks")
    args = parser.parse_args()
    if args.report_only:
        build_report()
        return
    signal_args = ["--from-raw"] if args.from_raw else []
    if args.data:
        signal_args.extend(["--data", args.data.resolve()])
    script("signals.py", *signal_args)
    script("meter_probe.py")
    script("oxygen_repair_test.py")
    script("oxygen_repair_test.py", "--independent")
    script("relations.py")
    script("lag_probe.py")
    script("lag.py")
    script("lag_profile.py")
    script("optical_check.py")
    script("optical_flow.py")
    script("verify.py")
    script("meter_figure.py")
    script("plot_signals.py")
    script("lag_plot.py")
    reviews = ROOT / "参考复核"
    run(sys.executable, reviews / "window_lag_check.py")
    run(sys.executable, reviews / "onset_hinge.py")
    for name in ("window_fit.py", "validation_fixed_curves.py", "direction_control.py", "shared_delay.py", "window_plot.py"):
        run(sys.executable, reviews / "综合方案" / name)
    if args.with_report:
        build_report()


if __name__ == "__main__":
    main()
