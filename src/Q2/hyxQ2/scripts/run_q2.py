"""Regenerate and verify all Stage C2 results and 300-DPI figures."""
from time import perf_counter
import sys
sys.dont_write_bytecode = True


def main():
    start = perf_counter()
    from PIL import Image

    from plotting_q2 import FIGURES, FIGURE_NAMES, render_figures
    from validate_q2 import RESULTS, TABLE_NAMES, run_validation

    run = run_validation()
    tick = perf_counter()
    render_figures(run)
    for name in TABLE_NAMES:
        path = RESULTS / name
        if path.stat().st_size == 0:
            raise ValueError(f"Empty result: {path}")
    for name in FIGURE_NAMES:
        path = FIGURES / name
        with Image.open(path) as png:
            dpi = png.info.get("dpi", ())
            if png.format != "PNG" or len(dpi) != 2 or any(abs(value - 300) > .01 for value in dpi):
                raise ValueError(f"Invalid PNG format or DPI: {path}")
            png.verify()
    print(f"Q2: rendered and verified {len(FIGURE_NAMES)} 300-DPI PNGs in {perf_counter() - tick:.2f} s", flush=True)
    print(f"Q2: complete in {perf_counter() - start:.2f} s | 10 heats | 12 segments | "
          f"{len(TABLE_NAMES)} result files | {len(FIGURE_NAMES)} figures", flush=True)


if __name__ == "__main__":
    main()
