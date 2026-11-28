"""Score frozen per-issue predictions for Q3 stage 2. Run after the replay gate."""
from pathlib import Path
import json

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parents[1] / "results/stage2"
KEY = ["model", "period", "shutoff", "gas"]
GASES = ("CO2", "CO")
PERIODS = (0.5, 15., 30., 60., 120., np.inf)
EPS = 1e-12
METRICS = ("measured_mae", "measured_rmse", "hyx_mae", "hyx_rmse",
           "common_measured_mae", "common_hyx_mae", "common_measured_rmse",
           "common_hyx_rmse", "tail5_mae", "read_fraction", "reads")
STAGES = ("early", "middle", "late")


def errors(pred, truth):
    if len(pred) == 0:
        return np.nan, np.nan
    delta = pred - truth
    return np.abs(delta).mean(), np.sqrt(np.square(delta).mean())


def subset_mae(pred, truth, mask):
    return np.abs(pred[mask] - truth[mask]).mean() if mask.any() else np.nan


def load_labels(z, heat):
    segment, sequence, match = z["segment"], z["sequence"], z["match"]
    t, dest, gas, volume = z["t"], z["dest"], z["gas"], z["volume"]
    inside, supported = z["inside"].astype(bool), z["hyx_ok"].astype(bool)
    valid = match >= 0
    n = len(t)
    assert np.all((match >= -1) & (match < n)) and not np.any(valid & ~inside)
    assert np.array_equal(segment[valid], segment[match[valid]])
    assert np.all(np.isfinite(gas[match[valid]]))
    measured = np.full_like(gas, np.nan, dtype=float)
    measured[valid] = gas[match[valid]]
    coverage = []
    for seg in np.unique(segment):
        rows = np.flatnonzero(segment == seg)
        assert np.unique(sequence[rows]).size == len(rows)
        ts = t[rows]
        assert np.all(np.diff(ts) > 0)
        expected_inside = np.isfinite(dest[rows]) & (dest[rows] >= ts[0]) & (dest[rows] <= ts[-1])
        np.testing.assert_array_equal(inside[rows], expected_inside)
        issues = rows[inside[rows]]
        # Direct argmin also tests the tie rule, independently of a searchsorted matcher.
        nearest = rows[np.abs(dest[issues, None] - ts).argmin(axis=1)]
        offsets = t[nearest] - dest[issues]
        np.testing.assert_array_equal(match[issues], np.where(abs(offsets) <= .5, nearest, -1))
        used = rows[valid[rows]]
        offsets = t[match[used]] - dest[used]
        lead = dest[used] - t[used]
        actual = t[match[used]] - t[used]
        row = dict(heat=heat, segment=int(seg), issued=len(rows), inside=int(inside[rows].sum()),
                   measured=len(used), unique_matches=len(np.unique(match[used])),
                   hyx=int(supported[rows].sum()), common=int(supported[used].sum()),
                   coverage=len(used)/len(rows), late_or_outside=int((~inside[rows]).sum()),
                   no_nearby=int((inside[rows] & ~valid[rows]).sum()),
                   mean_abs_match_offset_s=np.abs(offsets).mean() if len(used) else np.nan)
        for name, values in [("lead", lead), ("realized_lead", actual), ("match_offset", offsets)]:
            for label, stat in [("min", np.min), ("median", np.median), ("max", np.max)]:
                row[f"{name}_{label}_s"] = stat(values) if len(values) else np.nan
        coverage.append(row)
    curve = z["curve"]
    assert np.all(np.isfinite(curve[supported])) and not np.any(supported & ~inside)
    assert np.all(np.isfinite(volume))
    return segment, measured, curve, valid, supported, np.digitize(volume, [600, 2400]), coverage


def config_scores(z, heat, cfg, labels, soft):
    segment, measured, curve, valid, supported, stage, _ = labels
    name = cfg["id"]
    pred, read, age = z[name+"_pred"], z[name+"_read"].astype(bool), z[name+"_age"]
    assert pred.shape == measured.shape and np.isfinite(pred).all()
    assert read.shape == age.shape == valid.shape
    base = dict(heat=heat, model=cfg["model"], period=float(cfg["period"]),
                phase=float(cfg["phase"]), shutoff=bool(cfg["shutoff"]))
    phase_rows, stages, ignition = [], [], []
    for seg in np.unique(segment):
        mask = segment == seg
        p, h = mask & valid, mask & supported
        common = p & h
        reads = int(read[mask].sum())
        for g, gas in enumerate(GASES):
            yp, y, yc = pred[:, g], measured[:, g], curve[:, g]
            b = dict(**base, segment=int(seg), gas=gas)
            r = dict(**b, issued=int(mask.sum()), measured=int(p.sum()), hyx=int(h.sum()),
                     common=int(common.sum()), read_fraction=reads/mask.sum(), reads=reads)
            for tag, subset, truth in [("measured", p, y), ("hyx", h, yc),
                                       ("common_measured", common, y), ("common_hyx", common, yc)]:
                r[tag+"_mae"], r[tag+"_rmse"] = errors(yp[subset], truth[subset])
            e = np.abs(yp[p] - y[p])
            k = int(np.ceil(.05 * len(e)))
            r["tail5_n"] = k
            r["tail5_mae"] = np.partition(e, len(e)-k)[-k:].mean() if k else np.nan
            phase_rows.append(r)
            if seg != 0:
                continue
            for j, label in enumerate(STAGES):
                selected = p & (stage == j)
                stages.append(dict(**b, blow_stage=label, scored=int(selected.sum()),
                                   measured_mae=subset_mae(yp, y, selected)))
            if cfg["model"] == "B+C":
                rows = np.arange(len(age))
                updated = np.flatnonzero(mask & np.isfinite(age))
                first = updated[0] if len(updated) else len(age)
                since = (rows-first)*.5
                buckets = (("before_first", since < 0), ("first_60s", (since >= 0) & (since < 60)),
                           ("after_60s", since >= 60))
                for label, which in buckets:
                    selected = p & (stage == 0) & which
                    val = subset_mae(yp, y, selected)
                    ref = subset_mae(soft[:, g], y, selected)
                    if label == "before_first":
                        np.testing.assert_allclose(yp[selected], soft[selected, g], atol=1e-11, rtol=0)
                    ignition.append(dict(**b, bucket=label, scored=int(selected.sum()),
                                         measured_mae=val, soft_mae=ref, delta_observer_minus_soft=val-ref))
    return phase_rows, stages, ignition


def read_frames():
    phases, stages, ignition, coverage = [], [], [], []
    for heat in range(1, 11):
        with np.load(OUT / "frames" / f"heat_{heat:02d}.npz", allow_pickle=False) as z:
            labels = load_labels(z, heat)
            coverage.extend(labels[-1])
            configs = json.loads(z["configs"].item())
            settings = pd.DataFrame(configs)
            assert not settings.duplicated(["model", "period", "phase", "shutoff"]).any()
            assert settings.id.is_unique
            for (model, period, stop), group in settings.groupby(["model", "period", "shutoff"]):
                period = float(period)
                expected = [0.] if np.isinf(period) else np.arange(4)*period/4
                np.testing.assert_allclose(sorted(group.phase), expected)
            lookup = {(c["model"], float(c["period"]), c["phase"], c["shutoff"]): c["id"]
                      for c in configs}
            soft = z[lookup["SO", np.inf, 0., False]+"_pred"]
            for cfg in configs:
                if cfg["model"] == "B+C":
                    key = (float(cfg["period"]), cfg["phase"], cfg["shutoff"])
                    other = lookup[("O2Only+C", *key)]
                    for field in ("_read", "_age"):
                        np.testing.assert_array_equal(z[cfg["id"]+field], z[other+field])
                vals = config_scores(z, heat, cfg, labels, soft)
                for output, rows in zip((phases, stages, ignition), vals):
                    output.extend(rows)
    return tuple(pd.DataFrame(v) for v in (phases, stages, ignition, coverage))


def average(frame, keys, cols):
    return frame.groupby(keys, as_index=False, dropna=False, sort=False)[list(cols)].mean()


def table_pairs(per_heat):
    groups = per_heat.set_index(["model", "period", "shutoff", "gas", "heat"]).sort_index()
    records = []
    def add(gas, ref, test, question, stop=False):
        # Each tuple carries (model, period). Only finite scheduled arms can be shut off.
        def arm(pair):
            return groups.loc[(pair[0], pair[1], stop if np.isfinite(pair[1]) else False, gas)]
        a, b = arm(ref), arm(test)
        assert a.index.equals(b.index) and a.index.to_list() == list(range(1, 11))
        for metric in ("measured_mae", "measured_rmse", "hyx_mae", "tail5_mae"):
            for h, x in (a[metric]-b[metric]).items():
                records.append(dict(reference=ref[0], reference_period=ref[1], model=test[0],
                                    period=test[1], shutoff=stop, gas=gas, metric=metric,
                                    question=question, heat=h, gain=x))
    for gas in GASES:
        add(gas, ("HGB-O", np.inf), ("HGB-SO", np.inf), "hgb_oxygen_to_fusion")
        add(gas, ("HGB-O", np.inf), ("S", np.inf), "hgb_oxygen_to_spectrum")
        add(gas, ("O", np.inf), ("SO", np.inf), "ridge_oxygen_to_fusion")
        for p in PERIODS:
            add(gas, ("S", np.inf), ("B+C", p), "spectrum_to_fusion")
            add(gas, ("O2Only+C", p), ("B+C", p), "spectral_margin")
            if np.isfinite(p):
                add(gas, ("SO", np.inf), ("B+C", p), "feedback")
                for model in ("Hold", "AR1"):
                    for test in ("B+C", "O2Only+C"):
                        add(gas, (model, p), (test, p), "history_to_observer")
        for a, b in zip(PERIODS[1:], PERIODS[:-1]):
            add(gas, ("B+C", a), ("B+C", b), "more_frequent_feedback")
        for p in per_heat.loc[(per_heat.model == "B+C") & per_heat.shutoff, "period"].unique():
            add(gas, ("O2Only+C", p), ("B+C", p), "spectral_margin", stop=True)
    detail = pd.DataFrame(records)
    keys = [col for col in detail if col not in ("heat", "gain")]
    summaries = []
    for key, rows in detail.groupby(keys, sort=False):
        x = rows.gain.to_numpy()
        omit = (x.sum()-x)/(len(x)-1)
        wins = int((x > EPS).sum())
        stable = x.mean() > EPS and wins > 5 and omit.min() > EPS
        verdict = "stable" if stable else ("heat_dependent" if x.mean() > EPS else "no_average_gain")
        summaries.append(dict(zip(keys, key), mean_gain=x.mean(), improved=wins,
                              tied=int((abs(x) <= EPS).sum()), worsened=int((x < -EPS).sum()),
                              delete_one_min=omit.min(), delete_one_max=omit.max(), verdict=verdict))
    return detail, pd.DataFrame(summaries)


def make_period_table(per_heat):
    observed = per_heat.loc[per_heat.model.isin(["B+C", "O2Only+C"]) & ~per_heat.shutoff]
    records, heat_records = [], []
    for (model, gas), rows in observed.groupby(["model", "gas"]):
        scores = rows.pivot(index="heat", columns="period", values="measured_mae")
        assert set(scores.columns) == set(PERIODS) and len(scores) == 10
        assert np.isfinite(scores.to_numpy()).all() and (scores[.5] > 0).all()
        for p in PERIODS:
            growth = scores[p]/scores[.5]-1
            for h, value in growth.items():
                heat_records.append(dict(model=model, gas=gas, period=p, heat=h, increase_pct=100*value,
                                         within_tolerance=value <= .1 + EPS))
            macro = scores[p].mean()
            ratio = macro/scores[.5].mean()-1
            wins = int((growth <= .1 + EPS).sum())
            records.append(dict(model=model, gas=gas, period=p, measured_mae=macro,
                                read_fraction=rows.loc[rows.period == p, "read_fraction"].mean(),
                                mean_increase_pct=100*ratio, heats_within_tolerance=wins,
                                qualifies=ratio <= .1 + EPS and wins >= 8))
    summary = pd.DataFrame(records)
    chosen = summary.loc[summary.qualifies].groupby(["model", "gas"]).period.max().rename("longest_for_gas")
    summary = summary.join(chosen, on=["model", "gas"])
    joint = chosen.groupby(level="model").min().rename("joint_period")
    summary = summary.join(joint, on="model")
    return summary, pd.DataFrame(heat_records)


def main():
    phase, blow, ignition, coverage = read_frames()
    phase.to_csv(OUT / "scores_by_phase.csv", index=False)
    coverage.to_csv(OUT / "coverage.csv", index=False)
    keys = ["heat", "segment", *KEY]
    counts = ("issued", "measured", "hyx", "common", "tail5_n")
    assert (phase.groupby(keys)[list(counts)].nunique() == 1).all().all()
    per_heat = average(phase, keys, [*counts, *METRICS])
    per_heat["phase_count"] = phase.groupby(keys, sort=False).size().to_numpy()
    for field in counts:
        per_heat[field] = per_heat[field].astype(int)
    stop_segments = per_heat.loc[per_heat.segment != 0]
    stop_segments.to_csv(OUT / "stop_segments.csv", index=False)
    main_heat = per_heat.loc[per_heat.segment == 0].drop(columns="segment").copy()
    assert (main_heat.groupby(KEY).size() == 10).all()
    assert main_heat[list(METRICS)].notna().all().all()
    main_heat.to_csv(OUT / "scores_by_heat.csv", index=False)
    macro = average(main_heat, KEY, METRICS)
    names = ["measured_mae", "hyx_mae", "common_measured_mae", "common_hyx_mae"]
    for field in names:
        macro["rank_same_period_"+field] = macro.groupby(["gas", "period", "shutoff"])[field].rank(method="min")
    macro.to_csv(OUT / "scores_ten_heat.csv", index=False)
    def five_conditions(frame):
        mask = ((frame.model == "S") | ((frame.model == "B+C") &
                frame.period.isin([np.inf, 60, 30, .5]))) & ~frame.shutoff
        return frame.loc[mask].copy()
    five = five_conditions(main_heat)
    assert len(five) == 100
    five.to_csv(OUT / "five_conditions_by_heat.csv", index=False)
    five_mean = five_conditions(macro)
    for field in names:
        five_mean["rank_five_"+field] = five_mean.groupby("gas")[field].rank(method="min")
    five_mean.to_csv(OUT / "five_conditions_mean.csv", index=False)
    pairs, summaries = table_pairs(main_heat)
    pairs.to_csv(OUT / "paired_by_heat.csv", index=False)
    summaries.to_csv(OUT / "paired_summary.csv", index=False)
    periods, period_heats = make_period_table(main_heat)
    periods.to_csv(OUT / "period_recommendation.csv", index=False)
    period_heats.to_csv(OUT / "period_by_heat.csv", index=False)

    # A phase can have no rows in one ignition bucket. Report its absence, average
    # the defined phase MAEs, then average only heats with observations in that bucket.
    for source, category, fields, filename in [
        (blow, "blow_stage", ["measured_mae"], "blow_stage"),
        (ignition, "bucket", ["measured_mae", "soft_mae", "delta_observer_minus_soft"], "early_feedback")]:
        source["phase_with_rows"] = (source.scored > 0).astype(int)
        source.to_csv(OUT / (filename+"_by_phase.csv"), index=False)
        source_keys = ["heat", *KEY, category]
        heat = average(source, source_keys, ["scored", *fields])
        heat["phases_with_rows"] = source.groupby(source_keys, sort=False).phase_with_rows.sum().to_numpy()
        heat.to_csv(OUT / (filename+"_by_heat.csv"), index=False)
        groups = [*KEY, category]
        summary = average(heat, groups, ["scored", *fields])
        summary["heats_with_rows"] = heat.groupby(groups, sort=False).measured_mae.count().to_numpy()
        summary.to_csv(OUT / (filename+"_mean.csv"), index=False)
    print(f"Wrote stage 2 tables for {len(coverage)} heat-segments and {len(main_heat)} heat-configurations.", flush=True)


if __name__ == "__main__":
    main()

