"""The prediction of A(x) of one periodic volume with a trained model.

`load_arm` rebuilds the model of a weight file and casts it to `dtype`. `read_volume` reads a volume file. `predict` runs the model for K steps on the raw Mandel stiffness of the volume,
and `run` is what `uv run infer` calls: it takes the options of a configuration (checkpoint, K, dtype, device) and the path of a volume.
A is (n, n, n, 6, 6) in Pa per unit Mandel strain, the layout of the ground truth.
"""
from pathlib import Path

import h5py
import numpy as np
import torch

from src.data.microstructure import upper_triangle
from src.models import kstep as kmodels
from src.solvers.fem import element_torch

OPTIONS = ("checkpoint", "K", "dtype", "device")
DTYPES = {"float64": torch.float64, "float32": torch.float32}


def load_arm(path, dtype=torch.float64):
    """(model, checkpoint dict) of the weight file `path`: the model in evaluation mode, in `dtype`, with the weights of the best validation state."""
    ck = torch.load(path, map_location="cpu")
    model = kmodels.build_arm(ck["arm"], ck["stats"])
    model.load_state_dict(ck["state"])
    return model.to(dtype).eval(), ck


def read_volume(path):
    """(C66, A, voxels) of a volume file, an HDF5 file or an .npz. C66 is the Mandel stiffness of every voxel (n, n, n, 6, 6) in Pa, from `C66` or from `voxels` and `C_grain`;
    A (the ground truth) and voxels are None when the file has none."""
    opener = np.load if Path(path).suffix == ".npz" else (lambda p: h5py.File(p, "r"))
    with opener(path) as f:
        voxels = f["voxels"][...] if "voxels" in f else None
        if "C66" in f:
            C66 = f["C66"][...]
        elif voxels is not None and "C_grain" in f:
            C66 = f["C_grain"][...][voxels]
        else:
            raise SystemExit(f"{path} holds neither C66 nor voxels and C_grain")
        return C66, (f["A"][...] if "A" in f else None), voxels


def predict(arm, C66, K, device="cpu"):
    """A (n, n, n, 6, 6) of the model `arm` after K steps, in the dtype of the model, from the Mandel stiffness C66 (n, n, n, 6, 6) in Pa."""
    dtype = next(arm.parameters()).dtype
    c21 = torch.from_numpy(upper_triangle(np.asarray(C66))).to(dtype).permute(3, 0, 1, 2)[None].to(device)
    with torch.no_grad():
        out = arm.predict(c21, K)[K]
    return element_torch.a36_to_nnn66(out)[0].cpu().numpy()


def run(options, path):
    """(A, info) for `uv run infer`: the prediction for the volume in `path` and a dict of what was used. The options are checkpoint, K (a whole number of 1 or more) and dtype
    (float64 or float32), all three required, and device (default cpu)."""
    unknown = sorted(set(options) - set(OPTIONS))
    missing = [k for k in ("checkpoint", "K", "dtype") if options.get(k) is None]
    if unknown or missing:
        raise SystemExit(f"the options are {', '.join(OPTIONS)} (checkpoint, K and dtype required); the configuration has {sorted(options)}")
    if options["dtype"] not in DTYPES:
        raise SystemExit(f"dtype {options['dtype']!r} is not one of {sorted(DTYPES)}")
    K = options["K"]
    if not isinstance(K, int) or isinstance(K, bool) or K < 1:
        raise SystemExit(f"K must be a whole number of 1 or more, got {K!r}")
    device = options.get("device", "cpu")
    arm, ck = load_arm(options["checkpoint"], DTYPES[options["dtype"]])
    C66, _, _ = read_volume(path)
    return predict(arm.to(device), C66, K, device), dict(checkpoint=options["checkpoint"], arm=ck["arm"], K=K, dtype=options["dtype"])
