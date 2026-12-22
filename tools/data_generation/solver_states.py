"""The solver states of the training volumes of a data set: the start states of the training (Table 8, row 7; `src/training/start_states.py`).

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 uv run solver_states --data-set matviz3d --material copper [--out <folder>] [--procs 4]

For each training volume of the data set (never a validation or a test volume) it writes one file `state_<seed>.npz` with the arrays n1 to n5: the iterate of the Fourier-preconditioned conjugate
gradients of `src/solvers/fem/fft_solver.py` after n iterations, `fft_solver.solve(C, "bbar", maxit=n).w`, for the six unit Mandel strains, in the 18-channel layout of the network (channel
6 c + l = component c of load case l), float32, (18, n, n, n). The file `manifest.json` holds the seeds, the names of the arrays and the md5 of every state file, which
`SolverStore.load` checks. The command reads the datasets `voxels` and `C_grain` of the volume files only, runs at most 4 processes of one thread each, and never writes into a folder
that holds state files. The default folder is `outputs/solver-states/<data set>/<material>`, where the trainer looks.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

from src.data import datasets  # noqa: E402
from src.solvers.fem import fft_solver  # noqa: E402
from src.training import energy, start_states  # noqa: E402

ITERATES = (1, 2, 3, 4, 5)
MAX_PROCS = 4
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def layout(w):
    """The solver field (6, n, n, n, 3) (load case, nodes, component) -> (18, n, n, n) float64, channel 6 c + l = component c of load case l."""
    w = np.asarray(w, dtype=np.float64)
    return np.ascontiguousarray(w.transpose(4, 0, 1, 2, 3)).reshape(18, *w.shape[1:4])


def solve_layout(C6, maxit, tol=1e-10):
    """The iterate of the solver for the stiffness volume C6 (n, n, n, 6, 6) after `maxit` iterations (or the converged solution to `tol`), in the 18-channel layout, float64."""
    return layout(fft_solver.solve(C6, "bbar", tol=tol, maxit=maxit).w)


def iterates(C6, dtype=np.float32):
    """(5, 18, n, n, n): the iterates n = 1 to 5 of the volume C6 in the layout."""
    return np.stack([solve_layout(C6, k) for k in ITERATES]).astype(dtype)


def make_one(seed, out, root):
    C6 = energy.read_c6(seed, root)
    rows = iterates(C6)
    path = Path(out) / f"state_{seed}.npz"
    np.savez(path, **{f"n{k}": rows[k - 1] for k in ITERATES})
    return seed, hashlib.md5(path.read_bytes()).hexdigest()


def make_states(out, seeds, root, procs=1, info=None):
    """Writes the state files of `seeds` (volume files under `root`) and the manifest into the folder `out`, which holds no state file; returns the md5 of each file."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: a set of solver states is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in seeds]
    saved = {v: os.environ.get(v) for v in THREAD_VARS}
    for v in THREAD_VARS:
        os.environ[v] = "1"
    t0 = time.time()
    try:
        if procs == 1:
            md5 = dict(make_one(s, out, root) for s in seeds)
        else:
            with cf.ProcessPoolExecutor(max_workers=procs, mp_context=mp.get_context("spawn")) as ex:
                md5 = dict(ex.map(make_one, seeds, [out] * len(seeds), [root] * len(seeds)))
    finally:
        for v, x in saved.items():
            if x is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = x
    manifest = dict(**(info or {}), seeds=seeds, arrays=[f"n{k}" for k in ITERATES], iterations=list(ITERATES), dtype="float32", layout="(18, n, n, n), channel 6 c + l = component c of load case l",
                    md5={str(s): md5[s] for s in seeds}, processes=procs, wall_seconds=time.time() - t0)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return md5


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-set", required=True, choices=list(datasets.DATA_SETS), help="the named data set; its training volumes only")
    ap.add_argument("--material", choices=["copper", "zener-8"], default="copper")
    ap.add_argument("--out", default=None, help="the folder of the state files and the manifest, which holds no state file (default: outputs/solver-states/<data set>/<material>)")
    ap.add_argument("--procs", type=int, default=1, help=f"processes of one thread each (at most {MAX_PROCS})")
    a = ap.parse_args(argv)
    if not 1 <= a.procs <= MAX_PROCS:
        ap.error(f"at most {MAX_PROCS} processes")
    seeds = datasets.data_set_lists(a.data_set)["train"]
    out = a.out or start_states.default_directory(a.data_set, a.material)
    md5 = make_states(out, seeds, datasets.folder(a.data_set, a.material), a.procs, info=dict(data_set=a.data_set, material=a.material))
    print(f"{len(md5)} state files in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
