"""Independent checks on scoreable issues, archived predictions, and period selection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE = PROJECT.parent / "Q3-hyx-v1/results"
OUT = PROJECT / "results/stage2"
SNAPSHOT = PROJECT.parents[1] / "队伍仓库拉取记录/2026-11-28_main_aba3b7c"
SUMMARY = PROJECT / "robustness/Q3/q3_robustness_summary.json"
GASES = ("CO2", "CO")
PERIODS = (.5, 15., 30., 60., 120., np.inf)
SOFT = {"S": "Q3-A-Main-HGB", "O": "Q3-B-Diag-O2Only", "SO": "Q3-B-Main-TwoStageOOF"}
EXPECTED_MAIN = (1414, 1225, 1337, 1348, 553, 1248, 1355, 1303, 1376, 1379)


def check_matches(z, mapping):
    for field, reference in (("sequence", "sequence"), ("segment", "segment_id"), ("t", "grid_seconds")):
        np.testing.assert_array_equal(z[field], mapping[reference])
    np.testing.assert_allclose(z["gas"], mapping[["co2", "co"]], rtol=0, atol=1e-10)
    np.testing.assert_allclose(z["volume"], mapping["cum_o2"], rtol=0, atol=1e-10)
    matches = np.full(len(mapping), -1)
    summary = {}
    for seg in mapping.segment_id.unique():
        rows = np.flatnonzero(mapping.segment_id.to_numpy() == seg)
        t, d = z["t"][rows], z["dest"][rows]
        eligible = np.isfinite(d) & (d >= t[0]) & (d <= t[-1])
        ix = rows[eligible]
        # Exhaustive comparison against every recorded row in the same segment.
        distances = np.abs(t[:, None] - d[eligible])
        closest = distances.argmin(axis=0)
        good = distances[closest, np.arange(len(ix))] <= .5
        matches[ix[good]] = rows[closest[good]]
        np.testing.assert_array_equal(z["inside"][rows], eligible)
        summary[str(seg)] = dict(issued=len(rows), inside=len(ix), measured=int(good.sum()),
                                 distinct_readings=len(np.unique(matches[ix[good]])),
                                 curve=int(z["hyx_ok"][rows].sum()),
                                 common=int(z["hyx_ok"][ix[good]].sum()))
    np.testing.assert_array_equal(matches, z["match"])
    return matches, summary


def check_source(z, plug):
    volume = z["volume"]
    k = np.arange(len(volume))
    cumulative = volume + (.5 * k) * plug["q0"]
    start = 0
    reference = np.full(len(volume), -1.)
    for j in k:
        if j and volume[j] < volume[j-1]:
            start = j
        end = j - 2 * plug["tau0"]
        if end < start:
            continue
        goal = np.interp(end, k[start:j+1], cumulative[start:j+1]) - plug["V_eff"]
        if goal >= cumulative[start]:
            reference[j] = min(end, np.interp(goal, cumulative[start:j+1], k[start:j+1]))
    np.testing.assert_allclose(z["source_B+C"], reference, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(z["source_B+C"], z["source_O2Only+C"])


def check_replay(z, configs, matched, choices):
    n = len(matched)
    k = np.arange(n)
    idx = (z["segment"] == 0) & (matched >= 0)
    truth = z["gas"][matched[idx]]
    records = []
    for model in ("B+C", "O2Only+C"):
        soft_model = "SO" if model == "B+C" else "O"
        soft = z[configs[soft_model, np.inf, 0., False] + "_pred"]
        source = z["source_" + model]
        for p, stop in [*((p, False) for p in PERIODS), (30., True)]:
            phases = [0.] if np.isinf(p) else np.arange(4) * (p/4)
            for phase in phases:
                cfg = configs[model, p, phase, stop]
                read = np.zeros(n, bool)
                if np.isfinite(p):
                    read[int(np.ceil(2*phase))::int(2*p)] = True
                if stop:
                    read &= np.maximum.accumulate(z["volume"]) < 2900
                np.testing.assert_array_equal(z[cfg+"_read"], read)
                valid = read & (source >= 0) & (source <= k) & np.isfinite(z["gas"]).all(axis=1)
                last = np.maximum.accumulate(np.where(valid, k, -1))
                age = np.where(last >= 0, (k-last)/2, np.inf)
                np.testing.assert_array_equal(age, z[cfg+"_age"])
                pred = z[cfg+"_pred"]
                np.testing.assert_array_equal(pred[last < 0], soft[last < 0])
                if np.isfinite(p) and model == "B+C":
                    hold = configs["Hold", p, phase, stop]
                    ar = configs["AR1", p, phase, stop]
                    last = np.maximum.accumulate(np.where(read, k, -1))
                    known = last >= 0
                    history_age = np.where(known, (k-last)/2, np.inf)
                    for baseline in (hold, ar):
                        np.testing.assert_array_equal(z[baseline+"_read"], read)
                        np.testing.assert_array_equal(z[baseline+"_age"], history_age)
                    persistence = np.zeros_like(pred)
                    persistence[known] = z["gas"][last[known]]
                    np.testing.assert_array_equal(z[hold+"_pred"], persistence)
                    mean, phi = np.array(choices["ar_mu"]), np.array(choices["ar_phi"])
                    elapsed = history_age[known, None] + choices["ar_lead_s"]
                    expected = np.zeros_like(pred)
                    expected[known] = mean + (persistence[known]-mean) * phi**elapsed
                    np.testing.assert_allclose(z[ar+"_pred"], expected, atol=1e-12, rtol=0)
                errors = np.abs(pred[idx] - truth).mean(axis=0)
                records.extend(dict(model=model, gas=gas, period=p, stop=stop, phase=phase, mae=mae)
                               for gas, mae in zip(GASES, errors))
    return records


def check_archive(z, configs, soft_table, probes, tolerance):
    wanted = soft_table[soft_table.model.isin(SOFT.values())]
    predictions = {v: configs[k, np.inf, 0., False] for k, v in SOFT.items()}
    checks = [(row, z[predictions[row.model]+"_pred"]) for row in wanted.itertuples()]
    for row in probes.itertuples():
        model = "B+C" if row.model == "observer" else "Hold"
        key = (model, row.period, row.phase, row.shutoff)
        pred = (np.zeros_like(z["gas"]) if model == "Hold" and np.isinf(row.period)
                else z[configs[key]+"_pred"])
        checks.append((row, pred))
    max_diff = 0.
    for row, pred in checks:
        g = GASES.index(row.gas)
        ok = (z["segment"] == row.segment) & z["hyx_ok"]
        assert int(ok.sum()) == row.scored
        err = pred[ok, g] - z["curve"][ok, g]
        if len(err):
            delta = np.array([np.abs(err).mean()-row.mae, np.sqrt(np.mean(err**2))-row.rmse])
            max_diff = max(max_diff, float(np.abs(delta).max()))
        else:
            assert np.isnan(row.mae) and np.isnan(row.rmse)
    assert max_diff <= tolerance, f"Archive MAE/RMSE maximum difference: {max_diff}"
    return len(checks), max_diff


def check_conclusions(rows):
    scores = rows.groupby(["model", "period", "stop", "gas", "heat"]).mae.mean()
    pairs = pd.read_csv(OUT/"paired_summary.csv").query(
        "question == 'spectral_margin' and metric == 'measured_mae'")
    paired_heats = pd.read_csv(OUT/"paired_by_heat.csv").query(
        "question == 'spectral_margin' and metric == 'measured_mae'").set_index(
        ["period", "shutoff", "gas", "heat"]).sort_index()
    assert len(pairs) == (len(PERIODS) + 1) * 2
    for row in pairs.itertuples():
        key = (row.period, row.shutoff, row.gas)
        change = (scores.loc[("O2Only+C", *key)] - scores.loc[("B+C", *key)]).sort_index()
        np.testing.assert_allclose(change, paired_heats.loc[key].gain, atol=1e-12, rtol=0)
        omitted = [change.drop(h).mean() for h in change.index]
        np.testing.assert_allclose([change.mean(), min(omitted), max(omitted)],
                                   [row.mean_gain, row.delete_one_min, row.delete_one_max],
                                   rtol=0, atol=1e-12)
        assert (change > 1e-12).sum() == row.improved
    rec = pd.read_csv(OUT/"period_recommendation.csv").set_index(["model", "gas", "period"])
    chosen = {}
    for model in ("B+C", "O2Only+C"):
        choices = []
        for gas in GASES:
            baseline = scores.loc[model, .5, False, gas]
            passed = []
            for p in PERIODS:
                result = scores.loc[model, p, False, gas]
                within = int((result <= 1.1*baseline).sum())
                qualifies = result.mean() <= 1.1*baseline.mean() and within >= 8
                row = rec.loc[model, gas, p]
                assert within == row.heats_within_tolerance and qualifies == row.qualifies
                np.testing.assert_allclose(100*(result.mean()/baseline.mean()-1),
                                           row.mean_increase_pct, atol=1e-10, rtol=0)
                if qualifies:
                    passed.append(p)
            longest = max(passed)
            assert (rec.loc[model, gas].longest_for_gas == longest).all()
            choices.append(longest)
        joint = min(choices)
        assert (rec.loc[model].joint_period == joint).all()
        chosen[model] = ["inf" if np.isinf(p) else float(p) for p in [*choices, joint]]
    return chosen


def main():
    gate = json.loads((PROJECT/"scratch/replay/comparison.json").read_bytes())
    if not (gate["passed"] and gate["exact_selected_parameters"]):
        raise ValueError("Archive replay has not passed")
    mapping = pd.read_csv(SNAPSHOT/"src/Q0/results/q0_half_second_row_mapping.csv")
    soft = pd.read_csv(ARCHIVE/"q3_loho_per_heat.csv")
    probe = pd.read_csv(ARCHIVE/"q3_probe_downsampling.csv").query(
        "aggregation == 'phase' and mode == 'B+C' and model in ['observer','same_persistence']")
    choices = json.loads((OUT/"selected.json").read_bytes())
    summary = {}
    all_scores = []
    for h in range(1, 11):
        with np.load(OUT/"frames"/f"heat_{h:02d}.npz", allow_pickle=False) as raw:
            z = {name: raw[name] for name in raw.files}
        settings = json.loads(z["configs"].item())
        configs = {(c["model"], float(c["period"]), c["phase"], c["shutoff"]):c["id"]
                   for c in settings}
        assert len(configs) == len(settings)
        matches, coverage = check_matches(z, mapping.query("attachment == @h").sort_values("sequence"))
        assert coverage["0"]["measured"] == EXPECTED_MAIN[h-1]
        check_source(z, gate["q2_plug_archive"][str(h)])
        scores = check_replay(z, configs, matches, choices[str(h)])
        all_scores.extend(dict(heat=h, **row) for row in scores)
        count, diff = check_archive(z, configs, soft.query("heat == @h"), probe.query("heat == @h"),
                                    gate["float_absolute_tolerance"] + 1e-12)
        summary[str(h)] = dict(coverage=coverage, archived_score_rows=count,
                               max_archive_metric_difference=diff, checked_observer_gas_phases=len(scores))
    counts = {k:sum(s["coverage"]["0"][k] for s in summary.values())
              for k in ("issued","inside","measured","distinct_readings","curve","common")}
    assert list(counts.values()) == [13446, 12780, 12538, 11228, 12683, 12514]
    assert summary["5"]["coverage"]["1"]["measured"] == 0
    assert summary["7"]["coverage"]["1"]["measured"] == 18
    periods = check_conclusions(pd.DataFrame(all_scores))
    report = dict(status="passed", device="CPU", main_counts=counts, heats=summary,
                  verified_periods_co2_co_joint=periods)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Verified 10 held-out heats, {counts['measured']} main-segment matches, {periods}")


if __name__ == "__main__":
    main()
