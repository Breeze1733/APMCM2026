"""Compare native Q1 outputs and rerun both repairs on cynQ1's fixed hidden points."""
import csv
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src/Q1/scripts"))

from reconstruct import fit_routeB_rflr_bspline
CYN = ROOT / "src/backup/cynQ1"
CACHE = ROOT / ".cache/q1-hyx"
sys.path.insert(0, str(CYN / "scripts"))
spec = importlib.util.spec_from_file_location("cyn_reconstruct", CYN / "scripts/reconstruct.py")
cyn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cyn)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metrics(parts):
    errors, references = np.concatenate(parts, axis=1)
    return (len(errors), np.abs(errors).mean(), np.sqrt(np.mean(errors**2)),
            100 * np.median(np.abs(errors) / references))


def main():
    points = read_rows(CYN / "results/modified_points.csv")
    errors = {"HYX": [], "CYN": []}
    node_gaps, area_gaps = [], []
    for audit in read_rows(CYN / "results/audit.csv"):
        heat = int(audit["attachment"])
        tag = f"att{heat:02d}_*"
        with np.load(next((CACHE / "raw").glob(tag + ".npz"))) as raw:
            x = raw["intensity"].astype(float)
            w = raw["wavelengths"]
            if heat == 1:
                process = read_rows(CYN / "results/heat01_process_corrected.csv")
                for local, remote in (("sequence", "sequence"), ("cum_o2", "cumulative_oxygen_m3"),
                                      ("co2", "co2"), ("co", "co")):
                    np.testing.assert_array_equal(raw[local], [float(row[remote]) for row in process])
            source_hash = str(raw["source_sha256"])
        with next((ROOT / "Data").glob(f"Attachment {heat}. *")).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == source_hash == audit["xlsb_sha256"]
        with np.load(next((CACHE / "models").glob(tag + "_routeB.npz"))) as model:
            t, seg, flags, hyx = (model[k] for k in ("t_nominal", "segment_id", "flags", "reconstructed"))
            assert str(model["source_sha256"]) == source_hash
            np.testing.assert_array_equal(model["wavelengths"], w)
        np.testing.assert_array_equal((flags & 1) != 0, x == 65535)
        marked = cyn.detect(x) != 0
        published = [p for p in points if int(p["attachment"]) == heat]
        idx = tuple(np.array([(int(p["source_sequence"])-1, int(p["channel_one_based"])-1)
                              for p in published]).T)
        assert marked.sum() == len(published) and marked[idx].all()
        np.testing.assert_array_equal(x[idx], [float(p["observed"]) for p in published])
        np.testing.assert_array_equal(t[idx[0]], [float(p["time_s"]) for p in published])
        np.testing.assert_allclose(w[idx[1]], [float(p["wavelength_nm"]) for p in published], rtol=0, atol=1e-6)
        nodes = x.copy()
        nodes[idx] = [float(p["restored"]) for p in published]
        node_gaps.append((np.abs(hyx - nodes) / nodes).astype("float32").ravel())
        area = np.trapezoid(nodes, w, axis=1)
        gap = np.abs(np.trapezoid(hyx, w, axis=1) - area) / area
        area_gaps.append(gap)
        print("heat, frames, ceiling, HYX-bit16, CYN, both, largest area gap (sequence, %):",
              heat, len(t), (x == 65535).sum(), np.count_nonzero(flags & 16), marked.sum(),
              np.count_nonzero(flags[idx] & 16), gap.argmax()+1, 100*gap.max(), flush=True)

        centers = [round((len(t)-1)*fraction) for fraction in (.26, .60)]
        excluded = marked.copy()
        for c in centers:
            excluded[c-18:c+19] = True
        basis = cyn.fit_block_bases(x, excluded)
        work = x.copy()
        work[marked] = np.nan
        score = np.zeros(x.shape, dtype=bool)
        for k, c in enumerate(centers):
            window = slice(c-10, c+11)
            eligible = ~marked[window] & (x[window] < 65535)
            rng = np.random.default_rng([342716, heat, k])
            hidden = (rng.random(eligible.shape) < .10) & eligible
            mask = marked[window] | hidden
            work[window][mask] = np.nan
            score[window][5:-5, 4:-4] = hidden[5:-5, 4:-4]
            local = cyn.repair(t[window], w, work[window], mask)
            pred, _ = cyn.apply_block_repair(work[window], mask, local, basis, start_row=window.start)
            truth = x[window][score[window]]
            errors["CYN"].append((pred[score[window]].astype(float)-truth, truth))
        fitted, _, _ = fit_routeB_rflr_bspline(work, w, t, seg, rank=20, lam_t=.0001,
                                                lam_w=.03, common=False, nodal_only=True)
        truth = x[score]
        errors["HYX"].append((fitted["reconstructed"][score]-truth, truth))
    print("Node gap, median / p95 (%):", 100*np.quantile(np.concatenate(node_gaps), [.5,.95]))
    print("Area gap, median / p95 (%):", 100*np.quantile(np.concatenate(area_gaps), [.5,.95]))
    for name, parts in errors.items():
        print(name, "n / MAE / RMSE / median APE (%):", metrics(parts))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
