"""Shortlist probe on three preselected, mutually separated windows of attachment 1."""
from datetime import datetime, timezone
import json
from time import perf_counter

import numpy as np
from scipy.ndimage import median_filter

from reconstruct import ROOT, detect, evaluate_surface, repair


def main():
    with np.load(ROOT / "data/heat01.npz") as d:
        ts, w, full = [d[k] for k in ("t", "wavelength", "intensity")]
    rng = np.random.default_rng(29173)
    stats = []
    for frac in [0.1, 0.4, 0.9]:
        center = round((len(ts) - 1) * frac)
        t = ts[center - 20:center + 21]
        x = full[center - 20:center + 21].copy()
        # Each time/channel stratum participates. Avoid the permanently repeated initial channels.
        ri = rng.integers(3, len(t) - 3, size=200)
        cj = rng.integers(5, len(w) - 5, size=200)
        injected = np.zeros(x.shape, bool)
        injected[ri, cj] = True
        r, c = np.nonzero(injected)
        polluted = x.copy()
        # Positive pulses avoid truncation at the zero boundary; independent checks use signed amplitudes.
        polluted[r, c] += 1500 + 0.5 * x[r, c]
        independent_mask = np.zeros(x.shape, bool)
        independent_mask[rng.integers(3, len(t) - 3, 1000), rng.integers(5, len(w) - 5, 1000)] = True
        local = x - median_filter(x, size=(1, 5), mode="nearest")
        persistent = np.zeros(x.shape, bool)
        # Reference proxy: strong positive spectral contrast on three successive frames at a fixed wavelength.
        cutoff = np.quantile(local, .99)
        persistent[1:-1] = (local[1:-1] > cutoff) & (local[:-2] > cutoff) & (local[2:] > cutoff)
        for baseline in [True, False]:
            start = perf_counter()
            native = detect(x, baseline=baseline) != 0
            detected = detect(polluted, baseline=baseline) != 0
            clean = repair(t, w, x, independent_mask, baseline=baseline)
            error = clean[independent_mask] - x[independent_mask]
            fitted = repair(t, w, x, native, baseline=baseline)
            # Mid-cell continuous interpolation must stay in its four corner bounds.
            corners = np.stack([fitted[r, c], fitted[r + 1, c], fitted[r, c + 1], fitted[r + 1, c + 1]])
            query = evaluate_surface(t, w, fitted, .5 * (t[r] + t[r + 1]), .5 * (w[c] + w[c + 1]))
            metrics = dict(mode="baseline" if baseline else "main", rows_inclusive=[center-20,center+20],
                           nodes=x.size, injected=int(injected.sum()), found=int(detected[injected].sum()),
                           clean_changes=int(native.sum()), proxy_points=int(persistent.sum()),
                           proxy_changes=int(native[persistent].sum()), hidden=int(independent_mask.sum()),
                           mae=float(abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                           different_output_values=int(len(np.unique(fitted))),
                           violates_bounds=int(((query < corners.min(axis=0)) | (query > corners.max(axis=0))).sum()),
                           runtime_s=round(perf_counter() - start, 4))
            metrics["threshold_perturbation"] = {str(k): int((detect(x, k, baseline=baseline) != 0).sum())
                                                for k in [5, 7]}
            stats.append(metrics)
    result = dict(schema_version=1, question_id="Q1", input="data/heat01.npz",
                  generated_at=datetime.now(timezone.utc).isoformat(), seed=29173, metrics=stats)
    path = ROOT / "methods/Q1/probes/risk_probe_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
