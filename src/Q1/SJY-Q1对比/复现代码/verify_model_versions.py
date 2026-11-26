"""Record frozen sources and repeat one full heat under 1 and 2 BLAS threads."""
import hashlib
import importlib.metadata
import json
import platform
import sys

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from model_adapters import ROOT, HERE, CYN_DIR, HYX_DIR, fit, load_heat


def main():
    files = [HERE / "model_adapters.py", ROOT / "Q1/q1/reconstruction.py",
             ROOT / "Q1/q1/solve.py", CYN_DIR / "reconstruct.py", CYN_DIR / "rank_repair.py",
             HYX_DIR / "anomalies.py", HYX_DIR / "reconstruct.py", HYX_DIR / "data_io.py"]
    versions = {pkg: importlib.metadata.version(pkg)
                for pkg in ("numpy", "scipy", "scikit-learn", "numba", "threadpoolctl")}
    digest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    x, seq, wave = load_heat(1)
    with threadpool_limits(limits=1):
        y1, m1 = fit(1, x, seq, wave, "HYX")
        pools = [{k: pool.get(k) for k in ("user_api","internal_api","version","num_threads",
                                             "threading_layer","architecture")}
                 for pool in threadpool_info()]
    with threadpool_limits(limits=2):
        y2, m2 = fit(1, x, seq, wave, "HYX")
    diff = np.abs(y1-y2)
    study = dict(attachment=1, heat="6B03205", nodes=x.size,
                 marks_one_thread=int(m1.sum()), marks_two_threads=int(m2.sum()),
                 different_marks=[dict(sequence=int(seq[i]), wavelength_nm=float(wave[j]),
                                       one_thread=bool(m1[i,j]), two_threads=bool(m2[i,j]))
                                  for i,j in zip(*np.nonzero(m1!=m2))],
                 mean_abs_output_difference=float(diff.mean()), max_abs_output_difference=float(diff.max()))
    result = dict(team_snapshot="0ff045f41ea4a78c942f932fc6a11d4b29a12611",
                  evaluated_blas_threads=1, python=sys.version, system=platform.platform(),
                  packages=versions, threadpools=pools, sha256=digest, hyx_thread_check=study)
    (HERE/"冻结版本与线程复核.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",
                                             encoding="utf-8")
    print(study)


if __name__ == "__main__":
    main()
