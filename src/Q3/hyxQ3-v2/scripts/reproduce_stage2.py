"""Rebuild the aba3b7c upstream artifacts and run the unedited HYX ten-fold program."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT.parents[1]
SNAPSHOT = BASE / "队伍仓库拉取记录/2026-11-28_main_aba3b7c"
ARCHIVE = PROJECT.parent / "Q3-hyx-v1"
REPLAY = PROJECT / "scratch/replay"
PACKAGE = REPLAY / "src/Q3/hyxQ3"
TABLES = ("q3_loho_per_heat.csv", "q3_probe_downsampling.csv")
ARCHIVE_PYTHON = PROJECT / "scratch/archive-env/Scripts/python.exe"
FROZEN = (
    "src/Q0/results/q0_half_second_row_mapping.csv",
    "src/Q1/results/q1_q3_handoff.json",
    "src/Q2/results/q2_q3_handoff.json",
    "src/Q2/results/curves.csv",
)
# Match structure and all finite entries. Counts and identifiers must be exact.
# Float differences beyond rounding are reported individually and block the gate.
ROUNDING = 1e-8


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare_environment():
    versions = json.loads((ARCHIVE / "results/q3_summary.json").read_bytes())["software"]
    check = (
        "from importlib.metadata import version; import json,platform; "
        "print(json.dumps({'python':platform.python_version(),"
        + ",".join(f"{k!r}:version({k!r})" for k in versions if k != "python") + "}))"
    )
    if ARCHIVE_PYTHON.exists():
        current = subprocess.run([ARCHIVE_PYTHON, "-B", "-c", check], capture_output=True)
        if not current.returncode and json.loads(current.stdout) == versions:
            return
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Install uv to recreate the archive's Python runtime in scratch/archive-env")
    subprocess.run([uv, "venv", "--allow-existing", "--python", versions["python"],
                    ARCHIVE_PYTHON.parents[1]], check=True)
    packages = [f"{name}=={value}" for name,value in versions.items() if name != "python"]
    subprocess.run([uv, "pip", "install", "--python", ARCHIVE_PYTHON, *packages,
                    "psutil==7.2.2", "threadpoolctl==3.8.0"], check=True)
    if json.loads(subprocess.check_output([ARCHIVE_PYTHON, "-B", "-c", check])) != versions:
        raise RuntimeError("Cannot recreate the archive's recorded software versions")


def stage_inputs():
    for q in ("Q0", "Q1", "Q2"):
        shutil.copytree(SNAPSHOT / "src" / q / "scripts",
                        REPLAY / "src" / q / "scripts", dirs_exist_ok=True)
        (REPLAY / "src" / q / "results").mkdir(parents=True, exist_ok=True)
    shutil.copytree(SNAPSHOT / "Data", REPLAY / "Data", dirs_exist_ok=True)
    shutil.copy2(SNAPSHOT / "src/Q0/results/q0_timebase_handoff.json",
                 REPLAY / "src/Q0/results")
    source = ARCHIVE / "scripts"
    for p in source.glob("*.py"):
        if digest(p) != digest(SNAPSHOT / "src/Q3/hyxQ3/scripts" / p.name):
            raise ValueError(f"Q3 script disagrees with team archive: {p}")
    shutil.copytree(source, PACKAGE / "scripts", dirs_exist_ok=True)


def run_script(path, python=None):
    log = REPLAY / (path.stem + ".log")
    env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    print(f"Starting {path.name}, log {log}", flush=True)
    with log.open("w", encoding="utf-8") as f:
        subprocess.run([str(python or sys.executable), "-B", "-u", path], cwd=REPLAY, env=env,
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    print(f"Completed {path.name}", flush=True)


def rebuild():
    stage_inputs()
    run_script(REPLAY / "src/Q0/scripts/report_half_second.py")
    # The payload includes a Q0 file hash, so a Git checkout's newline policy
    # can affect provenance even when all 13,589 grid coordinates are identical.
    mapping = Path("src/Q0/results/q0_half_second_row_mapping.csv")
    expected, actual = SNAPSHOT / mapping, REPLAY / mapping
    pd.testing.assert_frame_equal(pd.read_csv(actual), pd.read_csv(expected), check_exact=True)
    if digest(expected) != digest(actual):
        if expected.read_bytes().replace(b"\r\n", b"\n") != actual.read_bytes().replace(b"\r\n", b"\n"):
            raise RuntimeError("Q0 replay serialization differs beyond newline convention")
        shutil.copyfile(expected, actual)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run_script, REPLAY / f"src/{q}/scripts/run_{q.lower()}.py",
                            ARCHIVE_PYTHON if q == "Q1" else None)
                for q in ("Q1", "Q2")]
        for job in jobs:
            job.result()


def freeze_contracts():
    """Preserve the refits; present the exact four archived contracts to Q3."""
    arch = json.loads((ARCHIVE / "results/q3_summary.json").read_bytes())
    for name in FROZEN:
        frozen, live = SNAPSHOT / name, REPLAY / name
        original = REPLAY / "refitted" / name
        if digest(frozen) != arch["input_lineage"][name]["sha256"]:
            raise ValueError(f"Archived input hash mismatch: {name}")
        if not original.exists() or digest(live) != digest(frozen):
            original.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(live, original)
        shutil.copy2(frozen, live)


def compare():
    output = {}
    for filename in TABLES:
        a_path, b_path = ARCHIVE / "results" / filename, PACKAGE / "results" / filename
        a, b = pd.read_csv(a_path), pd.read_csv(b_path)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            raise ValueError(f"Shape or column mismatch in {filename}")
        stats = {}
        passed = True
        for name in a:
            av, bv = a[name], b[name]
            if not pd.api.types.is_float_dtype(av):
                exact = av.equals(bv)
                passed &= exact
                stats[name] = {"exact": exact}
                continue
            x, y = av.to_numpy(), bv.to_numpy()
            same_nonfinite = bool(np.array_equal(np.isnan(x), np.isnan(y)) and
                                  np.array_equal(np.isposinf(x), np.isposinf(y)) and
                                  np.array_equal(np.isneginf(x), np.isneginf(y)))
            finite = np.isfinite(x) & np.isfinite(y)
            difference = np.abs(x[finite] - y[finite])
            max_abs = float(difference.max(initial=0))
            above = int(np.count_nonzero(difference > ROUNDING))
            passed &= same_nonfinite and above == 0
            stats[name] = dict(max_abs=max_abs, above_rounding=above,
                               differing_finite=int(np.count_nonzero(difference)),
                               finite=int(finite.sum()), same_nonfinite=same_nonfinite)
        output[filename] = dict(rows=len(a), columns=len(a.columns), passed=bool(passed),
                                sha256_archive=digest(a_path), sha256_replay=digest(b_path),
                                column_stats=stats)
    arch = json.loads((ARCHIVE / "results/q3_summary.json").read_bytes())
    loc = json.loads((PACKAGE / "results/q3_summary.json").read_bytes())
    q2file = Path("src/Q2/results/q2_q3_handoff.json")
    def folds(root):
        return {str(row["att"]): row["fold_D1_plug"]
                for row in json.loads((root / q2file).read_bytes())["heats"]}
    exact_selection = loc["selected"] == arch["selected"]
    exact_inputs = loc["input_lineage"] == arch["input_lineage"]
    exact_scripts = loc["sha256"]["training_scripts"] == arch["sha256"]["training_scripts"]
    exact_cache = loc["sha256"]["raw_and_Q1"] == arch["sha256"]["raw_and_Q1"]
    exact_table_bytes = all(v["sha256_archive"] == v["sha256_replay"] for v in output.values())
    report = dict(passed=all(v["passed"] for v in output.values()) and exact_table_bytes and
                         exact_selection and exact_inputs and exact_scripts and exact_cache,
                  float_absolute_tolerance=ROUNDING, device="CPU",
                  software_replay=loc["software"], software_archive=arch["software"],
                  runtime_q3_s=loc["runtime_s"], comparison=output,
                  exact_selected_parameters=exact_selection,
                  exact_upstream_contracts=exact_inputs,
                  exact_table_bytes=exact_table_bytes,
                  q2_plug_archive=folds(SNAPSHOT), q2_plug_rebuilt=folds(REPLAY / "refitted"),
                  exact_q3_scripts=exact_scripts, exact_cache=exact_cache,
                  rebuilt_cache_sha256_match={k:v == arch["sha256"]["raw_and_Q1"].get(k)
                      for k,v in loc["sha256"]["raw_and_Q1"].items()},
                  refitted_contract_sha256={k:digest(REPLAY / "refitted" / k) for k in FROZEN},
                  frozen_contract_sha256={k:digest(REPLAY / k) for k in FROZEN})
    (REPLAY / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Gate passed: {report['passed']}. Details: {REPLAY / 'comparison.json'}", flush=True)
    if not report["passed"]:
        raise RuntimeError("Archive replay gate needs review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=["all", "upstream", "q3", "compare"], default="all")
    action = parser.parse_args().step
    if action != "compare":
        prepare_environment()
    if action in ("all", "upstream"):
        rebuild()
    if action in ("all", "q3"):
        freeze_contracts()
        run_script(PACKAGE / "scripts/run_q3.py", ARCHIVE_PYTHON)
    if action in ("all", "q3", "compare"):
        compare()
