"""Compare continuous extensions on previously unused 25-frame windows centered at 30% and 65%.

Common observed input nodes are thinned by two per selected axis. Raw untruncated
withheld readings supply reference values. No full-grid preprocessing is shared with the
estimators. Sequential PCHIP always interpolates wavelength first and time second.
"""
import csv
from time import perf_counter

import numpy as np
from scipy.interpolate import PchipInterpolator, make_interp_spline

from reconstruct import ROOT


def extension(t, w, train_rows, train_cols, raw, method):
    fitted = raw[np.ix_(train_rows, train_cols)]
    for grid, measured, axis in ((w, train_cols, 1), (t, train_rows, 0)):
        if len(measured) == len(grid):
            continue
        if method == "pchip":
            model = PchipInterpolator(grid[measured], fitted, axis=axis, extrapolate=False)
        else:
            model = make_interp_spline(grid[measured], fitted, axis=axis, k=1)
        fitted = model(grid)
    return fitted


def bracket(grid, kept):
    indices = np.arange(len(grid))
    low = np.maximum(0, np.searchsorted(kept, indices, side="right") - 1)
    high = np.minimum(len(kept) - 1, np.searchsorted(kept, indices, side="left"))
    return kept[low], kept[high]


def evaluate(t, w, raw):
    rt, cw = np.arange(len(t)), np.arange(len(w))
    eligible = np.isfinite(raw) & (raw >= 0) & (raw < 65535)
    output = []
    for scenario, rows, cols in (("wavelength", rt, cw[::2]), ("time", rt[::2], cw),
                                 ("two_axes", rt[::2], cw[::2])):
        r0, r1 = bracket(t, rows)
        c0, c1 = bracket(w, cols)
        corners = [raw[np.ix_(r, c)] for r in (r0, r1) for c in (c0, c1)]
        lo = np.min(corners, axis=0).astype(np.float64)
        hi = np.max(corners, axis=0).astype(np.float64)
        withheld = np.ones(raw.shape, dtype=bool)
        withheld[np.ix_(rows, cols)] = False
        subsets = [(scenario, withheld)]
        if scenario == "two_axes":
            subsets.append(("two_axes_midcells", (rt[:, None] % 2 == 1) & (cw[None, :] % 2 == 1)))
        for method in ("bilinear", "pchip"):
            # Median of repeated single-window fit+evaluation. Excludes file I/O and metric construction.
            runtimes = []
            for _ in range(5):
                start = perf_counter()
                pred = extension(t, w, rows, cols, raw, method)
                runtimes.append(perf_counter() - start)
            for name, withheld_mask in subsets:
                test = eligible & withheld_mask
                err = pred[test] - raw[test]
                outside = (pred[test] < lo[test] - 1e-7) | (pred[test] > hi[test] + 1e-7)
                output.append(dict(case=name, method=method, scored=int(test.sum()),
                                   withheld=int(withheld_mask.sum()), sae=float(np.sum(np.abs(err))),
                                   sse=float(np.dot(err, err)), outside=int(outside.sum()),
                                   seconds=float(np.median(runtimes))))
    return output


def aggregate(group):
    n = sum(x["scored"] for x in group)
    return dict(scored=n, withheld=sum(x["withheld"] for x in group),
                mae=sum(x["sae"] for x in group)/n, rmse=(sum(x["sse"] for x in group)/n)**.5,
                outside=sum(x["outside"] for x in group),
                seconds=sum(x["seconds"] for x in group))


def main():
    observations = []
    for heat in range(1, 11):
        with np.load(ROOT / "data" / f"heat{heat:02d}.npz") as data:
            full, w, raw = (data[key] for key in ("t", "wavelength", "intensity"))
        for frac in (0.30, 0.65):
            center = round((len(full) - 1) * frac)
            sl = slice(center - 12, center + 13)
            observations.extend(dict(heat=heat, **result) for result in evaluate(full[sl], w, raw[sl]))
    table = []
    for case in ("wavelength", "time", "two_axes", "two_axes_midcells"):
        rows = [x for x in observations if x["case"] == case]
        per_heat = []
        for heat in range(1, 11):
            pair = [dict(heat=heat, case=case, method=method,
                         **aggregate([x for x in rows if x["heat"] == heat and x["method"] == method]))
                    for method in ("bilinear", "pchip")]
            per_heat.extend(pair)
            table.extend(pair)
        for method in ("bilinear", "pchip"):
            pooled = dict(heat="ALL", case=case, method=method,
                          **aggregate([x for x in rows if x["method"] == method]))
            for metric in ("mae", "rmse"):
                by_method = {m:[r[metric] for r in per_heat if r["method"] == m] for m in ("bilinear", "pchip")}
                other = "bilinear" if method == "pchip" else "pchip"
                pooled[f"heats_win_{metric}"] = int(np.sum(np.array(by_method[method]) < by_method[other]))
            table.append(pooled)
            print(pooled)
    with (ROOT / "results/interpolant_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["heat", "case", "method", "scored", "withheld", "mae", "rmse", "outside", "seconds",
                  "heats_win_mae", "heats_win_rmse"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
