"""Fit and select the oxygen ridge regressions on CUDA using the frozen CPU training rows."""
import json
from pathlib import Path
import time

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
WORK = PROJECT / "scratch/stage2_cuda"
ALPHAS = (.5, 2., 10., 50., 200.)
IDS = tuple(range(1, 11))


def fit_grid(x, y, weights):
    w = weights / weights.sum()
    center_x, center_y = w @ x, w @ y
    scale = torch.sqrt(w @ (x - center_x).square()).clamp(min=1e-7)
    z = (x - center_x) / scale
    weighted = z.T * weights
    gram = weighted @ z
    penalty = x.new_tensor(ALPHAS)[:, None, None] * torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    coef = torch.linalg.solve(gram + penalty, (weighted @ (y - center_y)).expand(len(ALPHAS), -1, -1))
    coef = coef / scale[:, None]
    return coef, center_y - center_x @ coef


def timed_fit(x, y, w, device):
    tensors = [torch.as_tensor(a, device=device, dtype=torch.float64) for a in (x, y, w)]
    for _ in range(2):
        fit_grid(*tensors)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(10):
        coef, offset = fit_grid(*tensors)
        result = tensors[0] @ coef + offset[:, None, :]
    if device == "cuda":
        torch.cuda.synchronize()
    return result.cpu().numpy(), 1000 * (time.perf_counter() - start) / 10


def small_check():
    with np.load(WORK / "ridge_input_01.npz") as sample:
        x = np.vstack([sample[f"x_{h:02}"][sample[f"rows_{h:02}"][:40]] for h in (2, 3, 4)])
        y = np.vstack([sample[f"y_{h:02}"][sample[f"rows_{h:02}"][:40]] for h in (2, 3, 4)])
    a, cpu_ms = timed_fit(x, y, np.ones(len(x)), "cpu")
    b, gpu_ms = timed_fit(x, y, np.ones(len(x)), "cuda")
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)
    return dict(rows=len(x), cpu_ms=cpu_ms, cuda_ms=gpu_ms,
                maximum_absolute_difference=float(abs(a-b).max()))


def fit_fold(outer):
    ids = tuple(i for i in IDS if i != outer)
    with np.load(WORK / f"ridge_input_{outer:02}.npz") as saved:
        x, y, rows, valid = ({i: torch.as_tensor(saved[f"{name}_{i:02}"], device="cuda") for i in IDS}
                             for name in ("x", "y", "rows", "valid"))
        # fit_grid uses the same equal-heat row weights and intercept as the archived ridge().
        fitted = {}
        def grid(train):
            if train not in fitted:
                xx = torch.cat([x[i][rows[i]] for i in train])
                yy = torch.cat([y[i][rows[i]] for i in train])
                w = torch.cat([xx.new_full((len(rows[i]),), len(xx) / len(train) / len(rows[i]))
                               for i in train])
                fitted[train] = fit_grid(xx, yy, w)
            return fitted[train]

        soft, report = {}, {}
        for test in IDS:
            train = tuple(i for i in ids if i != test)
            scores = []
            for v in train:
                inner = tuple(i for i in train if i != v)
                coef, offset = grid(inner)
                pred = (x[v][valid[v]] @ coef + offset[:, None, :]).clamp(min=0.)
                scores.append((pred - y[v][valid[v]]).square().mean(dim=1).sqrt())
            best = torch.stack(scores).mean(dim=0).argmin(dim=0)
            coef, offset = grid(train)
            all_preds = (x[test] @ coef + offset[:, None, :]).clamp(min=0.)
            result = torch.stack([all_preds[best[g], :, g] for g in range(2)], dim=1).cpu().numpy()
            key = f"{test:02}"
            alpha = np.asarray(ALPHAS)[best.cpu().numpy()]
            np.testing.assert_array_equal(alpha, saved["alpha_" + key])
            diff = abs(result - saved["cpu_soft_" + key])
            np.testing.assert_allclose(result, saved["cpu_soft_" + key], rtol=0, atol=1e-8)
            soft["soft_" + key] = result
            report[key] = dict(alpha=alpha.tolist(), max_abs=float(diff.max()), rows=len(result))
    np.savez_compressed(WORK / f"o2_fold_{outer:02}.npz", **soft)
    return report


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the registered GPU run")
    torch.set_num_threads(1)
    sample = small_check()
    start = time.perf_counter()
    folds = {str(h): fit_fold(h) for h in IDS}
    torch.cuda.synchronize()
    out = PROJECT / "results/stage2/cuda"
    out.mkdir(parents=True, exist_ok=True)
    report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  dtype="float64", sample=sample, run_seconds=time.perf_counter()-start, folds=folds)
    (out / "ridge_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"CUDA ridge: 10 outer fits, 90 inner holdouts, {report['run_seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
