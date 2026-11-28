"""Evaluate the three frozen HYX HGB ensembles on CUDA, preserving tree order."""
from pathlib import Path
import hashlib
import json
import os
import sys
from statistics import median
from time import perf_counter

import numpy as np
import torch


PROJECT = Path(__file__).resolve().parents[1]
INPUTS = PROJECT / "scratch/gpu_hgb_inputs"
OUTPUTS = PROJECT / "results/stage2/gpu_hgb"
PREFIXES = ("s", "o", "so")
FEATURE_COUNTS = dict(s=74, o=16, so=90)
MAX_DEPTH = 4
RTOL = 1e-12
ATOL = 1e-12


class CudaTrees:
    """Two gases, one frozen ensemble per gas. All model tensors reside on CUDA."""
    def __init__(self, tree, device="cuda"):
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("CUDA-enabled PyTorch and a visible GPU are required")
        nodes = np.asarray(tree.nodes)
        roots = np.asarray(tree.roots)
        baseline = np.asarray(tree.baseline)
        if nodes.ndim != 2 or nodes.shape[1] != 4 or roots.shape != (2, 50) or baseline.shape != (2,):
            raise ValueError("Expected HYX packed nodes, 2×50 roots and two gas baselines")
        self.feature = torch.tensor(nodes[:, 0], dtype=torch.long, device=self.device)
        self.value = torch.tensor(nodes[:, 1], dtype=torch.float64, device=self.device)
        self.left = torch.tensor(nodes[:, 2], dtype=torch.long, device=self.device)
        self.right = torch.tensor(nodes[:, 3], dtype=torch.long, device=self.device)
        self.roots = torch.tensor(roots, dtype=torch.long, device=self.device)
        self.baseline = torch.tensor(baseline, dtype=torch.float64, device=self.device)

    @torch.inference_mode()
    def predict(self, features):
        x = torch.as_tensor(features, device=self.device, dtype=torch.float64)
        if x.ndim != 2:
            raise ValueError("Expected a matrix of issue rows by features")
        row = torch.arange(len(x), device=self.device)[:, None, None]
        nodes = self.roots.expand(len(x), -1, -1)
        for _ in range(MAX_DEPTH):
            feature = self.feature[nodes]
            left = x[row, feature.clamp_min(0)] <= self.value[nodes]
            child = torch.where(left, self.left[nodes], self.right[nodes])
            nodes = torch.where(feature >= 0, child, nodes)
        if (self.feature[nodes] >= 0).any().item():
            raise ValueError("The packed tree exceeds the frozen maximum depth of four")
        leaves = self.value[nodes]
        # HYX adds each boosting iteration sequentially in binary64.
        pred = self.baseline.expand(len(x), -1).clone()
        for leaf in leaves.unbind(dim=2):
            pred.add_(leaf)
        return pred.clamp_min_(0).cpu().numpy()


def predict_cuda(tree, features):
    return CudaTrees(tree).predict(features)


def small_benchmark(gpu, cpu, x, reference):
    take = np.linspace(0, len(x)-1, num=min(64, len(x)), dtype=int)
    batch = np.ascontiguousarray(x[take])
    a, b = cpu.predict(batch), gpu.predict(batch)
    np.testing.assert_allclose(a, reference[take], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(b, a, rtol=RTOL, atol=ATOL)
    def ms(fn):
        samples = []
        for _ in range(5):
            start = perf_counter()
            fn(batch)
            # GPU predict() already copied the result back to the host.
            samples.append(1000 * (perf_counter()-start))
        return median(samples)
    return dict(rows=len(batch), representative_rows=take.tolist(),
                max_abs_cpu_gpu=float(np.max(abs(a-b))), cpu_median_ms=ms(cpu.predict),
                cuda_median_ms=ms(gpu.predict), repeats=5,
                timing="warmed; model resident; CUDA includes batch upload and result download")


def save_npz(path, arrays):
    temp = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)


def run_heat(path, out_dir, benchmark=True):
    # CPU reference is the exact archived evaluator used to compile the trial tree.
    sys.path.insert(0, str(PROJECT.parent / "Q3-hyx-v1/scripts"))
    try:
        from models_q3 import Trees
    finally:
        sys.path.pop(0)
    path, out_dir = Path(path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = {}
    with np.load(path, allow_pickle=False) as z:
        sequence = z["sequence"]
        assert sequence.ndim == 1 and len(sequence) and np.all(np.diff(sequence) > 0)
        arrays = {"sequence": sequence.copy()}
        for prefix in PREFIXES:
            cpu = Trees(*(z[f"{prefix}_{k}"] for k in ("nodes", "roots", "baseline")))
            x, reference = z[prefix+"_features"], z[prefix+"_cpu_pred"]
            assert x.shape == (len(sequence), FEATURE_COUNTS[prefix])
            assert reference.shape == (len(x), 2) and np.isfinite(x).all() and np.isfinite(reference).all()
            gpu = CudaTrees(cpu)
            detail = small_benchmark(gpu, cpu, x, reference) if benchmark else {}
            start = perf_counter()
            y = gpu.predict(x)
            seconds = perf_counter() - start
            np.testing.assert_allclose(y, reference, atol=ATOL, rtol=RTOL)
            arrays[prefix+"_pred"] = y
            audit[prefix] = dict(rows=len(x), n_features=x.shape[1], predictions=y.size,
                                 max_abs_cpu_gpu=float(np.abs(y-reference).max()),
                                 exact=bool(np.array_equal(y, reference)), full_cuda_ms=1000*seconds,
                                 small_sample=detail)
    destination = out_dir/path.name
    save_npz(destination, arrays)
    audit["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    audit["output_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    return audit


def main():
    checks = {}
    for heat in range(1, 11):
        name = f"heat_{heat:02}.npz"
        checks[str(heat)] = run_heat(INPUTS/name, OUTPUTS, benchmark=(heat == 1))
        print(f"CUDA HGB held-out heat {heat:02} passed", flush=True)
    report = dict(passed=True, device=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, python=sys.executable, atol=ATOL, rtol=RTOL,
                  computation="CPU sklearn training; CUDA FP64 inference; measurement includes transfers.",
                  models=PREFIXES, folds=checks)
    path = OUTPUTS / "gpu_hgb_check.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


if __name__ == "__main__":
    main()

