"""Project .venv entry point. Train controls in the verified HYX runtime."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from importlib.metadata import version
import shutil

import numpy as np


def merge_cuda_frames(project):
    out = project / "results/stage2"
    work = project / "scratch/stage2_cuda"
    for h in range(1, 11):
        name = f"heat_{h:02}.npz"
        frame = out / "frames" / name
        with np.load(frame) as original:
            data = dict(original)
        cfg = {c["model"]: c["id"] for c in json.loads(str(data["configs"]))
               if c["period"] == "inf" and not c["shutoff"]}
        with np.load(out / "gpu_hgb" / name) as trees:
            np.testing.assert_array_equal(data["sequence"], trees["sequence"])
            updated = {cfg[m] + "_pred": trees[f"{p}_pred"] for m, p in
                       (("S", "s"), ("HGB-O", "o"), ("HGB-SO", "so"))}
        with np.load(work / f"o2_fold_{h:02}.npz") as ridge:
            updated[cfg["O"] + "_pred"] = ridge[f"soft_{h:02}"]
        with np.load(work / "observer_frames" / name) as observer:
            updated.update(dict(observer))
        for key, values in updated.items():
            np.testing.assert_allclose(values, data[key], atol=1e-8, rtol=0)
        data.update(updated)
        tmp = frame.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(frame)


def main():
    scripts = Path(__file__).resolve().parent
    project = scripts.parent
    gate = project / "scratch/replay/comparison.json"
    if not gate.is_file():
        raise SystemExit("Run reproduce_stage2.py before the supplemental comparisons.")
    result = json.loads(gate.read_text(encoding="utf-8"))
    if not result["passed"] or not result["exact_selected_parameters"]:
        raise SystemExit("Replay gate failed. See scratch/replay/comparison.json.")
    environment = result["software_replay"]
    native = platform.python_version() == environment["python"] and all(
        version(name) == required for name, required in environment.items() if name != "python")
    exe = sys.executable if native else project / "scratch/archive-env/Scripts/python.exe"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    def run(script, interpreter=sys.executable):
        subprocess.run([interpreter, "-B", "-u", str(scripts / script)],
                       cwd=project.parents[1], env=env, check=True)
    run("stage2_frames.py", exe)
    # Keep the CPU reference current even when rerunning in an existing work directory.
    shutil.copytree(project / "results/stage2/frames", project / "scratch/stage2_cuda/cpu_frames",
                    dirs_exist_ok=True)
    for script in ("stage2_gpu_ridge.py", "stage2_gpu_hgb.py", "stage2_cuda.py"):
        run(script)
    merge_cuda_frames(project)
    for script in ("stage2_tables.py", "stage2_plot.py", "stage2_verify.py"):
        run(script)


if __name__ == "__main__":
    main()
