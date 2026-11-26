"""Fit synchronous oxygen-response curves. Run signals.py first."""
from pathlib import Path
from argparse import ArgumentParser

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.stats import spearmanr

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results" / "relations"
FIELDS = ["co2", "co", "e_co2", "e_co"]
LABELS = [r"$Q_{\mathrm{CO_2}}$ (m³/s)", r"$Q_{\mathrm{CO}}$ (m³/s)",
          r"$E_{\mathrm{CO_2}}$ (10³ m³)", r"$E_{\mathrm{CO}}$ (10³ m³)"]
X_LIMIT = 3300


def read_series(path):
    data = pd.read_csv(path)
    data = data.sort_values(["attachment", "t"])
    data["x"] = data.oxygen - data.groupby("heat").oxygen.transform("first")
    assert data.heat.nunique() == 10
    assert np.isfinite(data[["x", "t", *FIELDS]]).all().all()
    assert data.groupby(["heat", "segment"]).oxygen.diff().min() > -1e-6
    return data


def per_heat_nodes(main, coord, step):
    """A heat contributes one median per local window; only where observed."""
    rows = []
    for heat, d in main.groupby("heat", sort=False):
        u = d[coord].to_numpy()
        y = d[FIELDS].to_numpy()
        for center in np.arange(0, u[-1] + 1e-8, step):
            inside = np.abs(u - center) <= step / 2
            value = y[0] if center == 0 else np.median(y[inside], axis=0)
            rows.append(dict(heat=heat, coordinate=coord, center=center,
                             **dict(zip(FIELDS, value))))
    return pd.DataFrame(rows)


def summarize_nodes(nodes):
    groups = nodes.groupby("center")[FIELDS]
    curve = groups.median()
    curve["n_heat"] = nodes.groupby("center").heat.nunique()
    curve = curve.loc[curve.n_heat >= 3].copy()
    # Across-heat membership may change near the edge. Preserve volume monotonicity.
    curve[["e_co2", "e_co"]] = curve[["e_co2", "e_co"]].cummax()
    for suffix, q in [("p25", .25), ("p75", .75)]:
        quantile = groups.quantile(q).loc[curve.index]
        for target in FIELDS:
            curve[f"{target}_{suffix}"] = quantile[target]
    return curve.reset_index()


def interpolate(curve, x):
    return np.column_stack([np.interp(x, curve.center, curve[f], left=np.nan, right=np.nan)
                            for f in FIELDS])


def weighted_affine(train, x):
    train = train.loc[train.x <= X_LIMIT]
    weights = 1 / np.sqrt(train.groupby("heat").x.transform("size").to_numpy())
    design = np.column_stack([np.ones(len(train)), train.x])
    coef, *_ = np.linalg.lstsq(design * weights[:, None],
                                train[FIELDS].to_numpy() * weights[:, None], rcond=None)
    prediction = np.column_stack([np.ones(len(x)), x]) @ coef
    # A cumulative-emission model must start at zero when the recording starts.
    wx = train.x.to_numpy() * weights
    slope = np.sum(wx[:,None] * train[FIELDS[2:]].to_numpy() * weights[:,None], axis=0) / (wx @ wx)
    prediction[:, 2:] = x[:, None] * slope
    return np.maximum(0, prediction)


def score_loho(main, dx, dt, common_stop=None):
    oxygen_nodes = per_heat_nodes(main, "x", dx)
    time_nodes = per_heat_nodes(main, "t", dt)
    scores = []
    for heat, test in main.groupby("heat", sort=False):
        train = main.loc[main.heat != heat]
        cx = summarize_nodes(oxygen_nodes.loc[oxygen_nodes.heat != heat])
        ct = summarize_nodes(time_nodes.loc[time_nodes.heat != heat])
        x, t = test.x.to_numpy(), test.t.to_numpy()
        px, pt = interpolate(cx, x), interpolate(ct, t)
        affine = weighted_affine(train, x)
        coupled = cumulative_trapezoid(px[:, :2], t, axis=0, initial=0)
        coupled = np.column_stack([px[:, :2], coupled])
        models = {"oxygen_curve": px, "time_curve": pt, "oxygen_affine": affine,
                  "integrated_oxygen_curve": coupled}
        actual = test[FIELDS].to_numpy()
        valid = (x <= X_LIMIT) & np.isfinite(np.column_stack(list(models.values()))).all(axis=1)
        if common_stop is not None:
            valid &= t <= common_stop[heat]
        assert valid.sum() > 0
        for model, predictions in models.items():
            for j, target in enumerate(FIELDS):
                if model == "integrated_oxygen_curve" and j < 2:
                    continue
                error = predictions[valid, j] - actual[valid, j]
                scores.append(dict(heat=heat, attachment=int(test.attachment.iloc[0]),
                                   model=model, target=target, dx=dx, dt=dt,
                                   n_scored=valid.sum(), n_main=len(test),
                                   n_x_range=(x <= X_LIMIT).sum(),
                                   x_last=x[valid][-1], t_last=t[valid][-1],
                                   mae=np.abs(error).mean(), rmse=np.mean(error**2)**.5,
                                   bias=error.mean()))
    return pd.DataFrame(scores)


def correlation_diagnostics(main):
    diagnostics = []
    for heat, d in main.groupby("heat", sort=False):
        d = d.loc[d.x <= X_LIMIT]
        t = d.t.to_numpy()
        idx = np.searchsorted(t, np.arange(0, t[-1] + 1e-7, 20))
        xx = d.x.to_numpy()
        for field in FIELDS:
            yy = d[field].to_numpy()
            diagnostics.append(dict(heat=heat, attachment=int(d.attachment.iloc[0]),
                                    target=field, n_frames=len(d), n_windows=len(idx)-1,
                                    rho_level=spearmanr(xx, yy).statistic,
                                    rho_change_20s=spearmanr(np.diff(xx[idx]), np.diff(yy[idx])).statistic))
    return pd.DataFrame(diagnostics)


def flat_diagnostic(data):
    rows = []
    for (heat, segment), d in data.groupby(["heat", "segment"], sort=False):
        changes = d.oxygen_raw.diff().ne(0).cumsum()
        group = d.groupby(changes)
        table = group.agg(t0=("t", "min"), t1=("t", "max"), oxygen=("oxygen_raw", "first"),
                          co2_low=("co2_raw", "min"), co2_high=("co2_raw", "max"),
                          co_low=("co_raw", "min"), co_high=("co_raw", "max"))
        table = table.loc[table.t1 > table.t0]
        for field in ["co2", "co"]:
            j = (table[field + "_high"] - table[field + "_low"]).idxmax()
            r = table.loc[j]
            rows.append(dict(heat=heat, segment=segment, species=field, max_plateau_s=(table.t1-table.t0).max(),
                             max_gas_range=r[field+"_high"]-r[field+"_low"], oxygen=r.oxygen,
                             t0=r.t0, t1=r.t1, min_gas=r[field+"_low"], max_gas=r[field+"_high"]))
    return pd.DataFrame(rows)


def draw(data, curve):
    curve = curve.loc[curve.center <= X_LIMIT]
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "pdf.fonttype":42, "svg.fonttype":"none"})
    fig, axes = plt.subplots(2, 2, figsize=(8.45, 5.4), sharex=True,
                             layout="constrained")
    handles = {}
    for j, (ax, target) in enumerate(zip(axes.flat, FIELDS)):
        factor = 1 if j < 2 else 1000
        for (heat, seg), d in data.groupby(["heat", "segment"], sort=False):
            number = d.attachment.iloc[0]
            if seg == 2:
                label, color, ls = "Separate tail segments", "#9b4591", "--"
            elif number == 5:
                label, color, ls = "Attachment 5", "#c76225", "-"
            else:
                label, color, ls = "Other main segments", "#a0a7ad", "-"
            line, = ax.plot(d.x, d[target]/factor, color=color, ls=ls, lw=1, alpha=.85)
            handles[label] = line
        color = "#005b6c"
        band = ax.fill_between(curve.center, curve[target+"_p25"]/factor, curve[target+"_p75"]/factor,
                               color=color, alpha=.18, edgecolor="none")
        med, = ax.plot(curve.center, curve[target]/factor, color=color, lw=2)
        handles.update({"Heat median": med, "Middle 50% of heats": band})
        ax.set(ylabel=LABELS[j], xlim=(-40, 3680), ylim=(0,None))
        if j > 1:
            ax.set_xlabel(r"Incremental oxygen volume $x$ (m³)")
        ax.grid(axis="y", alpha=.2)
    names = ["Other main segments","Attachment 5","Separate tail segments","Heat median","Middle 50% of heats"]
    fig.legend([handles[n] for n in names],names,loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(OUT/"oxygen_gas_response.pdf")
    fig.savefig(OUT/"oxygen_gas_response.png",dpi=190)
    plt.close(fig)


def save(df, name):
    df.to_csv(OUT/name, index=False, float_format="%.10g")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=PROJECT/"results/signals/series.csv")
    args = parser.parse_args()
    data = read_series(args.input)
    main_data = data.loc[data.segment == 1]
    OUT.mkdir(parents=True, exist_ok=True)
    nodes = per_heat_nodes(main_data, "x", 100)
    curve = summarize_nodes(nodes)
    save(nodes,"oxygen_knots_by_heat.csv")
    save(curve,"oxygen_response_knots.csv")
    settings = [(100,20),(50,10),(200,40)]
    scores = pd.concat([score_loho(main_data, dx, dt) for dx, dt in settings])
    save(scores,"loho_by_heat.csv")
    summary = scores.groupby(["dx","dt","target","model"],as_index=False).agg(
        macro_mae=("mae","mean"), median_heat_mae=("mae","median"), worst_heat_mae=("mae","max"),
        macro_rmse=("rmse","mean"),n_scored=("n_scored","sum"),n_x_range=("n_x_range","sum"))
    save(summary,"loho_summary.csv")
    # Compare the three grid widths on exactly the same contiguous time range in each heat.
    common_stop = scores.groupby("heat").t_last.min().to_dict()
    sensitivity = pd.concat([score_loho(main_data, dx, dt, common_stop) for dx,dt in settings])
    sensitivity = sensitivity.groupby(["dx","dt","target","model"],as_index=False).agg(
        macro_mae=("mae","mean"), n_scored=("n_scored","sum"))
    assert sensitivity.n_scored.nunique() == 1
    save(sensitivity,"sensitivity_common_support.csv")
    save(correlation_diagnostics(main_data),"levels_and_increments.csv")
    save(flat_diagnostic(data),"oxygen_holds.csv")
    draw(data,curve)


if __name__ == "__main__":
    main()
