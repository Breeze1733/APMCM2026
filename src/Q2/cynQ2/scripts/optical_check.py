"""Independent check of apparent alignment using Q1 visible brightness. AI-assisted, 2026-11-26.

Without --refresh, the included compact proxy is sufficient to reproduce the check.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "optical"
LAGS = np.arange(-60, 61)
DT = 0.5


def refresh_proxy():
    blocks, manifest = [], []
    for a in range(1, 11):
        path = ROOT.parents[1] / "Q1" / "cynQ1" / "data" / f"surface{a:02}.npz"
        with np.load(path) as record:
            wl = record["wavelength"]
            times = record["t"]
            band = (wl >= 400) & (wl <= 800)
            light = np.median(record["intensity"][:, band], axis=1)
            blocks.append(pd.DataFrame({"attachment": a, "t": times, "visible_median": light}))
            manifest.append({"attachment": a, "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "channels": int(band.sum())})
    pd.concat(blocks, ignore_index=True).to_csv(OUT / "brightness.csv", index=False)
    pd.DataFrame(manifest).to_csv(OUT / "source.csv", index=False)


def correlate(series, proxy):
    joined = series.merge(proxy, on=["attachment", "t"], validate="one_to_one")
    if len(joined) != len(series):
        raise ValueError("Incomplete spectral coverage on the nominal Q2 time grid")
    profiles = []
    for a, g in joined.groupby("attachment"):
        # Only the observed principal segment enters; Q1 and Q2 have common sequence indices.
        if a in (5, 7):
            g = g.iloc[:{5: 752, 7: 1435}[a]]
        visible = np.log1p(g.visible_median.to_numpy())
        fields = {"CO2": g.co2.to_numpy(), "CO": g.co.to_numpy(), "sum": (g.co2 + g.co).to_numpy()}
        # Identical indices for every candidate lag and both preprocessing choices.
        # Leave 60 s for lag, plus 60 s for slow filtering at both boundaries.
        anchor = np.arange(int(120 / DT), len(g) - int(120 / DT))
        for name, field in fields.items():
            for scale in (0, 15):
                x = gaussian_filter1d(visible, 2 / DT)
                y = gaussian_filter1d(field, 2 / DT)
                if scale:
                    x -= gaussian_filter1d(visible, scale / DT)
                    y -= gaussian_filter1d(field, scale / DT)
                for lag in LAGS:
                    r = np.corrcoef(x[anchor], y[anchor + int(lag / DT)])[0, 1]
                    profiles.append((a, name, scale, int(lag), r, len(anchor)))
    return pd.DataFrame(profiles, columns=["attachment", "target", "slow_sigma_s", "lag_s", "r", "pairs"])


def summarize(data):
    out = []
    for (a, name, scale), g in data.groupby(["attachment", "target", "slow_sigma_s"]):
        best = g.loc[g.r.idxmax()]
        out.append((a, name, scale, int(best.lag_s), best.r, g.loc[g.lag_s == 0, "r"].item()))
    detail = pd.DataFrame(out, columns=["attachment", "target", "slow_sigma_s", "peak_lag_s", "peak_r", "r_at_zero"])
    detail.to_csv(OUT / "per_heat.csv", index=False)
    # Use each other heat once and skip heat 5 in the nine-heat sensitivity result.
    folds = []
    for mode in ("all10", "exclude5"):
        d = data if mode == "all10" else data[data.attachment != 5]
        for (name, scale), group in d.groupby(["target", "slow_sigma_s"]):
            pivot = group.pivot(index="attachment", columns="lag_s", values="r")
            for a in pivot.index:
                training = pivot.drop(index=a).median()
                best = int(training.idxmax())
                folds.append((mode, a, name, scale, best, pivot.at[a, best], pivot.at[a, 0]))
    pd.DataFrame(folds, columns=["heats", "holdout", "target", "slow_sigma_s", "train_lag_s", "r_holdout", "r_at_zero"]).to_csv(OUT / "holdout.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.refresh or not (OUT / "brightness.csv").exists():
        refresh_proxy()
    signals = ROOT / "results" / "signals" / "series.csv"
    if signals.exists():
        profile = correlate(pd.read_csv(signals), pd.read_csv(OUT / "brightness.csv"))
        profile.to_csv(OUT / "profiles.csv", index=False, float_format="%.8g")
        summarize(profile)
