"""Query one continuous heat/segment at paired physical times (s) and wavelengths (nm)."""
import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent


def evaluate(path, time_s, wavelength_nm):
    """Broadcast paired queries; refuse extrapolation. Each grid file represents just one segment."""
    tq, wq = np.broadcast_arrays(time_s, wavelength_nm)
    if not (np.isfinite(tq).all() and np.isfinite(wq).all()):
        raise ValueError("Query coordinates must be finite.")
    with np.load(path, allow_pickle=False) as grid:
        t, w = grid["t"], grid["wavelength"]
        interpolate = RegularGridInterpolator((t, w), grid["intensity"], bounds_error=True)
        return interpolate(np.stack((tq,wq), axis=-1)).reshape(tq.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heat", type=int, choices=range(1,11))
    parser.add_argument("segment", type=int, choices=(0,1))
    parser.add_argument("time", type=float)
    parser.add_argument("wavelength", type=float)
    parser.add_argument("--data", type=Path, default=HERE/"data")
    args = parser.parse_args()
    path = args.data/f"grid{args.heat:02d}_seg{args.segment}.npz"
    if not path.is_file():
        parser.error(f"Segment file does not exist: {path}")
    print(float(evaluate(path, args.time, args.wavelength)))
