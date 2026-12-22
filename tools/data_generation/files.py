"""The volume file and its ground truth, shared by the two data tools.

A volume file `data/<data set>/<material>/sve_<seed>.hdf5` holds `voxels` (n, n, n) int32, `quat` (G, 4) float64 (the unit quaternion (w, x, y, z) of each grain), `C_grain` (G, 6, 6) float64
(Pa, Mandel notation), `A` (n, n, n, 6, 6) float64 with gzip level 1 (the ground truth, Pa per unit Mandel strain), `sigma_avg` (6, 6) and `iters` (6,), and the attributes of `attributes`.
"""
import os
from pathlib import Path

import h5py
import numpy as np

from src.data import corpus
from src.solvers.fem import fft_solver

LOAD = 1e-4
TOL = 1e-10
MAXIT = 500
SCHEME = "fem_solid185_bbar_fft"


def attributes(seed, n, ngrain, material, quat_order):
    """The attributes of the file that name the volume and its material; `quat_order` says how `C_grain` follows from `quat`."""
    c11, c12, c44 = corpus.MATERIALS[material]
    code = next(k for k, v in corpus.CODES.items() if v == material)
    return {"seed": int(seed), "n": int(n), "ngrain": int(ngrain), "material": code, "c11_GPa": c11, "c12_GPa": c12, "c44_GPa": c44, "zener": 2 * c44 / (c11 - c12), "orientation": quat_order}


def ground_truth(voxels, C_grain, tol=TOL, maxit=MAXIT):
    """(arrays, attrs) of the solution of the six load cases for C = C_grain[voxels]: A, sigma_avg = the volume mean of A @ (1e-4 I), iters, and the facts of the solver. ValueError when a load case
    does not converge in `maxit` iterations."""
    sol = fft_solver.solve(C_grain[voxels], "bbar", tol=tol, maxit=maxit, workers=1)
    if not sol.converged:
        raise ValueError(f"a load case did not converge in {maxit} iterations (residual {float(np.max(sol.residual)):.2e})")
    arrays = {"A": sol.A, "sigma_avg": (sol.A @ (LOAD * np.eye(6))).mean((0, 1, 2)), "iters": np.asarray(sol.iterations, dtype=np.int64)}
    facts = {"scheme": SCHEME, "tol": tol, "maxit": maxit, "converged": True, "iterations": int(np.max(sol.iterations)), "residual": float(np.max(sol.residual)), "threads": 1}
    return arrays, facts


def write_volume(path, arrays, attrs):
    """Writes the file through `<path>.part` and a rename; a final file is never overwritten."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists: a volume file is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with h5py.File(tmp, "w") as f:
        for name, value in arrays.items():
            if name == "A":
                f.create_dataset(name, data=value, compression="gzip", compression_opts=1)
            else:
                f[name] = value
        f.attrs.update(attrs)
    os.replace(tmp, path)
