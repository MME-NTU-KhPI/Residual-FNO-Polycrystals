"""Predict the stress-localization tensor A(x) of one periodic volume from a YAML configuration:

    uv run infer --config configs/infer/<name>.yaml --input <volume> --output <folder>

The configuration holds the options of `src/inference/kstep.py`: checkpoint, K, dtype and device. `--set key=value` changes or adds one. The input is a volume file (HDF5 with `voxels` and `C_grain`, or an
.npz with `C66`, or with `voxels` and `C_grain`). The output folder gets `pred_<seed>.npz` for an input named `sve_<seed>.hdf5` and `pred_<name>.npz` for another name. It holds the key A,
(n, n, n, 6, 6) in Pa per unit Mandel strain; a file that is already there is replaced.
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

from src import settings
from src.inference import kstep


def output_name(path):
    match = re.fullmatch(r"sve_(\d+)", Path(path).stem)
    return f"pred_{match.group(1) if match else Path(path).stem}.npz"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="infer", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="configs/infer/<name>.yaml")
    ap.add_argument("--input", required=True, help="the volume file")
    ap.add_argument("--output", required=True, help="the folder for pred_<seed>.npz")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="change or add one key of the configuration (repeatable)")
    a = ap.parse_args(argv)
    try:
        cfg = settings.load_config(a.config, a.set)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    t0 = time.time()
    A, info = kstep.run(cfg, a.input)
    out = Path(a.output) / output_name(a.input)
    if out.exists():
        print(f"overwrites {out}", file=sys.stderr)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, A=A)
    print(f"{a.input} grid {A.shape[:3]} -> {out} ({A.dtype}, {time.time() - t0:.2f} s)" + "".join(f"; {k} {v}" for k, v in info.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
