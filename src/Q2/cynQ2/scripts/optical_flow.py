"""Exploratory intra-blow check using the Q1 visible median as a proxy of reaction time.

q is evaluated on the source clock. Only the training heats select the lag and the
flow fraction. Gas at the target clock provides an offline alignment score.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/optical"
DELAYS = np.arange(0, 61, 1.)
FRACTIONS = np.linspace(0, 1, 11)
TEST_FLOWS = np.array([2.4, 3.6, 4.8, 6.4])


def lag_curve(delay_s, flow_fraction, q):
    return np.clip(delay_s * (1 - flow_fraction + 5 * flow_fraction / np.maximum(q, .5)), 0, 60)


def transform(values):
    return gaussian_filter1d(values, 4) - gaussian_filter1d(values, 30)


def candidates(g):
    source = transform(np.log1p(g.visible_median.to_numpy()))
    t = g.t.to_numpy()
    s = np.flatnonzero((t >= 120) & (t < t[-1] - 119.5))
    x = source[s] - source[s].mean()
    q = g.q.to_numpy()[s]
    targets = {name: transform(g[name].to_numpy()) for name in ("co2", "co")}
    rows = []
    for frac in FRACTIONS:
        # Common source samples remove varying-overlap bias.
        delay = lag_curve(DELAYS[:, None], frac, q)
        for name, y in targets.items():
            shifted = np.interp((t[s] + delay).ravel(), t, y).reshape(delay.shape)
            aligned = shifted - shifted.mean(axis=1, keepdims=True)
            denom = np.linalg.norm(x) * np.linalg.norm(aligned, axis=1)
            scores = np.sum(x * aligned, axis=1) / denom
            rows.extend(zip([name] * len(scores), DELAYS, [frac] * len(scores), scores))
    return pd.DataFrame(rows, columns=["target", "d5", "fraction", "r"])


def select(training, model):
    allowed = training[training.fraction == 0] if model == "constant" else training
    # Deterministic tie break: less dependence on flow, then shorter reference lag.
    return allowed.sort_values(["r", "fraction", "d5"], ascending=[False, True, True]).iloc[0]


def main():
    signals = pd.read_csv(ROOT / "results/signals/series.csv")
    data = signals.merge(pd.read_csv(OUT / "brightness.csv"), on=["attachment", "t"], validate="one_to_one")
    blocks = []
    for a, g in data[data.segment == 1].groupby("attachment"):
        blocks.append(candidates(g).assign(attachment=a))
    all_scores = pd.concat(blocks, ignore_index=True)
    rows = []
    estimates = []
    for scope in ("all10", "without5"):
        sub = all_scores if scope == "all10" else all_scores[all_scores.attachment != 5]
        for name, gas in sub.groupby("target"):
            for a in [0, *sorted(gas.attachment.unique())]:
                train = gas if a == 0 else gas[gas.attachment != a]
                median = train.groupby(["d5", "fraction"], as_index=False).r.median()
                for model in ("constant", "flow"):
                    best = select(median, model)
                    test_r = np.nan
                    if a:
                        test_r = gas.loc[(gas.attachment == a) & (gas.d5 == best.d5) & (gas.fraction == best.fraction), "r"].item()
                    rows.append((scope, name, a, model, best.d5, best.fraction, best.r, test_r))
                    if not a:
                        for q, delay in zip(TEST_FLOWS, lag_curve(best.d5, best.fraction, TEST_FLOWS)):
                            estimates.append((scope, name, model, q, delay))
    pd.DataFrame(rows, columns=["scope", "target", "holdout", "model", "d5", "flow_fraction", "training_median_r", "holdout_r"]).to_csv(OUT / "flow_folds.csv", index=False)
    pd.DataFrame(estimates, columns=["scope", "target", "model", "q", "exploratory_lag_s"]).to_csv(OUT / "flow_scenarios.csv", index=False)


if __name__ == "__main__":
    main()
