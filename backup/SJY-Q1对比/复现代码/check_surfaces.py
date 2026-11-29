"""Audit every original node, in-segment cell midpoint and interior edge midpoint."""
import csv
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
from scipy.interpolate import RectBivariateSpline
from threadpoolctl import threadpool_limits

from model_adapters import HERE, ROOT, fit, hyx, load_heat, segment_ids


def metrics(h, method, x, seq, wave, nodes, model):
    t = .5*(seq-1)
    seg = segment_ids(h, seq)
    tol = 1e-8 * max(1., np.max(np.abs(x)))
    edge_t = edge_w = consistency = 0.
    n_mid = n_bad_mid = n_edges_t = n_edges_w = 0
    low, high = np.inf, -np.inf
    wc = (wave[1:] + wave[:-1])*.5
    for s in np.unique(seg):
        times = t[seg == s]
        tc = (times[1:] + times[:-1])*.5
        if method == "HYX":
            def evaluate(ts, wl):
                return hyx.evaluate_routeB(model, ts, wl, s)
        else:
            evaluate = RectBivariateSpline(times,wave,nodes[seg==s],kx=1,ky=1,s=0)
        middle = evaluate(tc,wc)
        n_mid += middle.size
        n_bad_mid += np.count_nonzero(~np.isfinite(middle)|(middle<0))
        low, high = min(low,np.min(middle)), max(high,np.max(middle))
        consistency = max(consistency,np.max(abs(evaluate(times,wave)-nodes[seg==s])))
        # Evaluate each shared edge from both neighboring open cells, one
        # representable coordinate on either side. The orthogonal coordinate
        # is its physical midpoint. Outer and inter-segment edges are excluded.
        left = evaluate(np.nextafter(times[1:-1],-np.inf),wc)
        right = evaluate(np.nextafter(times[1:-1],np.inf),wc)
        edge_t = max(edge_t, np.max(np.abs(right-left),initial=0.))
        n_edges_t += left.size
        left = evaluate(tc,np.nextafter(wave[1:-1],-np.inf))
        right = evaluate(tc,np.nextafter(wave[1:-1],np.inf))
        edge_w = max(edge_w, np.max(np.abs(right-left),initial=0.))
        n_edges_w += left.size
    n_bad_nodes = np.count_nonzero(~np.isfinite(nodes)|(nodes<0))
    passed = n_bad_mid==0 and n_bad_nodes==0 and max(edge_t,edge_w,consistency)<=tol
    return dict(attachment=h, method=method, segments=len(np.unique(seg)),
                internal_gaps=len(np.unique(seg))-1, node_count=nodes.size,
                invalid_or_negative_nodes=int(n_bad_nodes), node_min=nodes.min(),node_max=nodes.max(),
                cell_midpoints=n_mid, invalid_or_negative_midpoints=int(n_bad_mid),
                midpoint_min=low,midpoint_max=high,time_seams=n_edges_t,wave_seams=n_edges_w,
                max_time_seam_difference=edge_t,max_wave_seam_difference=edge_w,
                max_node_evaluation_difference=consistency,tolerance=tol,
                minimum_certified_control=(model["minimum_bezier_control"] if model is not None else ""),
                pass_checks=bool(passed))


def main():
    records = []
    for h in range(1,11):
        cache = HERE.parent/"scratch"/"对比结果"/f"附件{h:02d}_原谱拟合.npz"
        if cache.is_file():
            with np.load(cache) as data:
                x, seq, wave = data["X"], data["seq"], data["wave"]
                surfaces = {"本组":data["ours"], "CYN":data["cyn"], "HYX":data["hyx"]}
        else:
            x, seq, wave = load_heat(h)
            surfaces = {name:fit(h,x,seq,wave,name)[0] for name in ("本组","CYN")}
        for name in ("本组","CYN","HYX"):
            model = None
            if name=="HYX":
                model, _, _ = hyx.fit_routeB_rflr_bspline(
                    x, wave, .5*(seq-1),segment_ids(h,seq),rank=20,lam_t=.0001,
                    lam_w=.03,common=False,nodal_only=False)
                nodes = model["reconstructed"]
                if name in surfaces:
                    np.testing.assert_allclose(nodes,surfaces[name],rtol=0.,atol=1e-8*x.max())
            else:
                nodes = surfaces[name]
            records.append(metrics(h,name,x,seq,wave,nodes,model))
        print(h,[(r["method"],r["pass_checks"]) for r in records[-3:]],flush=True)
    path = HERE / "原谱曲面_节点中点与接边核验.csv"
    with path.open("w",newline="",encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    assert all(r["pass_checks"] for r in records)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
