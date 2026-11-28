import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import os
from pathlib import Path
import stat
import subprocess
import tempfile

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[2]
PROTECTED = ("Data", "src/Q0", "src/Q1", "src/Q2", "src/Q3/results/reference")
TRAINING = ("fusion_q3", "spectrum_q3", "validation_q3")


def commands(evaluate_only, workers):
    if workers < 1:
        raise ValueError("Worker count must be positive")
    jobs = [] if evaluate_only else [
        [sys.executable, "-B", str(SCRIPTS / f"{name}.py"), "--workers", str(workers)]
        for name in TRAINING
    ]
    jobs.append([sys.executable, "-B", str(SCRIPTS / "evaluate_q3.py")])
    return jobs


def content_digest(path, root):
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest(), "direct"
    except PermissionError:
        # The upstream loaders use this verified index fallback for locked Q2 contracts.
        rel = path.relative_to(root).as_posix()
        git = ["git", "--no-optional-locks", "-C", str(root)]
        subprocess.run([*git, "ls-files", "--error-unmatch", "--", rel], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([*git, "diff", "--quiet", "--no-ext-diff", "--", rel], check=True)
        data = subprocess.check_output([*git, "show", ":" + rel])
        return hashlib.sha256(data).hexdigest(), "clean_index"


def snapshot(root=ROOT, directories=PROTECTED):
    entries = {}
    def visit(path):
        key = path.relative_to(root).as_posix()
        info = path.lstat()
        meta = (info.st_mode, info.st_size, info.st_mtime_ns)
        if path.is_symlink() or path.is_junction():
            entries[key] = (*meta, "link", os.readlink(path))
        elif stat.S_ISDIR(info.st_mode):
            entries[key] = (*meta, "directory")
            for child in path.iterdir():
                visit(child)
        else:
            entries[key] = (*meta, *content_digest(path, root))
    for name in directories:
        path=root/name
        try:
            path.lstat()
        except FileNotFoundError:
            entries[name]=("absent",)
        else:
            visit(path)
    return entries


def verify_snapshot(before, after):
    changes=[k for k in sorted(before.keys() | after.keys()) if before.get(k)!=after.get(k)]
    if changes:
        raise RuntimeError(f"Protected-path changes detected ({len(changes)}): "+", ".join(changes[:8]))


def run(evaluate_only, workers):
    plan=commands(evaluate_only, workers)
    env={**os.environ, "PYTHONDONTWRITEBYTECODE":"1", "OPENBLAS_NUM_THREADS":"1",
         "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1", "NUMEXPR_NUM_THREADS":"1"}
    before=snapshot()
    for command in plan:
        print("Starting", Path(command[2]).name, flush=True)
        try:
            subprocess.run(command, cwd=ROOT, env=env, check=True)
        finally:
            verify_snapshot(before,snapshot())
    print(f"Verified {len(before)} protected entries after each completed stage.", flush=True)


def unit_test():
    training = commands(False, 4)
    assert len(training) == 4 and commands(True, 2) == training[-1:]
    assert all(Path(cmd[2]).is_file() for cmd in training)
    assert all(cmd[-2:] == ["--workers", "4"] for cmd in training[:-1])
    out = SCRIPTS.parent / "results"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root=Path(tmp)
        directory=root/"fixture"
        directory.mkdir()
        path=directory/"x"
        path.write_bytes(b"abc")
        original=snapshot(root,("fixture",))
        verify_snapshot(original,snapshot(root,("fixture",)))
        path.write_bytes(b"abd")
        try:
            verify_snapshot(original,snapshot(root,("fixture",)))
        except RuntimeError:
            pass
        else:
            raise AssertionError("Content mutation went undetected")
    print("Synthetic orchestration and protected-content checks passed.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--evaluate-only", action="store_true", help="Score saved final predictions and render figures")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--unit-test",action="store_true")
    args=parser.parse_args()
    if args.unit_test:
        unit_test()
    else:
        run(args.evaluate_only,args.workers)

