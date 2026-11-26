"""Run the frozen, paired 12-scenario experiment. Each worker owns one heat."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import csv
from itertools import product
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
DETAIL = HERE.parent / "scratch" / "对比结果" / "注入分片"
SHAPES = {"单点": (1, 1), "连续两帧": (2, 1), "块": (3, 11)}
SCENARIOS = list(product(SHAPES, (.15, .50), (1, -1)))
METHODS = ("本组", "CYN", "HYX")
REPS = range(26042601, 26042604)


def valid_rect(mask, height, width):
    """Upper-left-indexed all-true windows; integer summed-area table."""
    sums = np.pad((~mask).astype(np.int32), ((1, 0), (1, 0)))
    sums.cumsum(axis=0, out=sums)
    sums.cumsum(axis=1, out=sums)
    return (sums[height:, width:] - sums[:-height, width:]
            - sums[height:, :-width] + sums[:-height, :-width]) == 0


def make_pool(h, x, seq, shape):
    nr, nc = SHAPES[shape]
    u = np.isfinite(x) & (x < 65535)
    eligible = valid_rect(u & (np.rint(.5*x) >= 1) & (np.rint(1.5*x) <= 65534), nr, nc)
    eligible[1:-1, 1:-1] &= valid_rect(u, nr+2, nc+2)
    eligible[:, :5] = eligible[:, -5:] = False
    breaks = [0, len(x)]
    if h in (5, 7):
        breaks.insert(1, np.searchsorted(seq, {5:753, 7:1436}[h]))
    for start, end in zip(breaks, breaks[1:]):
        eligible[max(0, start-nr+1):start+3] = False
        eligible[max(start, end-nr-2):end] = False
    pools = []
    for rows in np.array_split(np.arange(len(x)), 3):
        end = rows[-1]-nr+2
        r, c = np.nonzero(eligible[rows[0]:end])
        pools.append(((r+rows[0])*x.shape[1]+c).astype(np.int32))
    return pools


def draw(pools, h, scenario, repeat, width):
    nr, nc = SHAPES[SCENARIOS[scenario-1][0]]
    used = []
    for period, pool in enumerate(pools, 1):
        rng = np.random.Generator(np.random.PCG64([repeat, h, scenario, period]))
        count = 0
        for index in rng.permutation(pool):
            r, c = divmod(int(index), width)
            if any(abs(r-i) < nr+6 and abs(c-j) < nc+10 for i, j in used):
                continue
            used.append((r, c))
            count += 1
            if count == 10:
                break
        if count != 10:
            raise ValueError((h, scenario, repeat, period, count))
    starts = np.array(used)
    rows = starts[:, 0, None, None] + np.arange(nr)[None, :, None]
    cols = starts[:, 1, None, None] + np.arange(nc)[None, None, :]
    return starts, rows, cols


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def run(h):
    from model_adapters import load_heat, fit
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    x, seq, wave = load_heat(h)
    x = np.asarray(x, dtype=np.float64)
    u = np.isfinite(x) & (x < 65535)
    cache = HERE.parent / "scratch" / "对比结果" / f"附件{h:02d}_原谱拟合.npz"
    if cache.exists():
        with np.load(cache) as f:
            assert np.array_equal(x, f["X"]) and np.array_equal(seq, f["seq"]) and np.array_equal(wave, f["wave"])
            base = {m: (f[k], f[k+"_mask"].astype(bool)) for m, k in zip(METHODS, ("ours", "cyn", "hyx"))}
    else:
        base = {m:fit(h, x, seq, wave, m) for m in METHODS}
    for shape in SHAPES:
        pools = make_pool(h, x, seq, shape)
        nr, nc = SHAPES[shape]
        for scenario, (kind, amp, sign) in enumerate(SCENARIOS, 1):
            if shape != kind:
                continue
            for rep in REPS:
                prefix = DETAIL / f"h{h:02d}_s{scenario:02d}_r{rep}"
                casefile = prefix.with_suffix(".csv")
                if casefile.exists():
                    continue
                starts, ri, ci = draw(pools, h, scenario, rep, x.shape[1])
                z = x.copy()
                z[ri, ci] = np.rint((1+sign*amp)*x[ri, ci])
                assert ((z[ri,ci] >= 1) & (z[ri,ci] <= 65534)).all()
                keep = u.copy()
                keep[ri,ci] = False
                assert u.sum() - keep.sum() == 30*nr*nc
                key = dict(heat=h, scenario=scenario, shape=shape, amplitude=amp, sign=sign, repeat=rep)
                totals, events, curves = [], [], []
                for m in ("B0",) + METHODS:
                    failure = ""
                    if m == "B0":
                        y = z
                        tp, d, t, prop = 0, 0, 30*nr*nc, 0.
                    else:
                        y0, m0 = base[m]
                        t = int((~m0[ri,ci]).sum())
                        try:
                            y, mask = fit(h, z, seq, wave, m)
                        except ValueError as exc:
                            if m != "HYX" or "Negative nodal wavelength control" not in str(exc):
                                raise
                            failure = str(exc)
                            y = None
                            tp = d = prop = np.nan
                        if not failure:
                            if not np.isfinite(y[u]).all():
                                raise ValueError(f"Nonfinite predictions: {key} {m}")
                            new = mask & ~m0 & u
                            tp = int(new[ri, ci].sum())
                            d = int(new.sum())
                            prop = np.mean(np.abs(y-y0), where=keep)
                    loss = (np.full(30,np.nan) if failure else
                            np.abs(y[ri,ci]-x[ri,ci]).mean(axis=(1,2)))
                    totals.append(dict(**key, method=m, mae=loss.mean(), propagation=prop,
                                       tp=tp, new=d, targets=t, u_minus_a=keep.sum(),failure=failure))
                    for idx, ((r, c), val) in enumerate(zip(starts, loss)):
                        events.append(dict(**key, method=m, period=idx//10+1, event=idx+1,
                                           row0=r, col0=c, seq_start=seq[r], nm_start=wave[c],
                                           rows=nr, cols=nc, event_mae=val))
                    if h==1 and rep==REPS.start and scenario in (1,9):
                        r, c = starts[0]
                        row = r+nr//2
                        for j in range(max(0, c-18), min(len(wave), c+nc+18)):
                            curves.append(dict(**key, method=m, seq=seq[row], nm=wave[j],
                                               injected=int(c<=j<c+nc), raw=x[row,j], disturbed=z[row,j], output=y[row,j]))
                    del y
                save_rows(prefix.with_suffix(".events.csv"), events)
                if curves:
                    save_rows(prefix.with_suffix(".curves.csv"), curves)
                save_rows(casefile, totals)
            print(f"heat {h} scenario {scenario} complete", flush=True)


if __name__ == "__main__":
    for heat in map(int, sys.argv[1:] or range(1,11)):
        run(heat)
