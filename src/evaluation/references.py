"""The references of the models: the uniform-strain guess A = C and the truncated conjugate gradients of the element solver, against the ground truth of a range of seeds.

    CUDA_VISIBLE_DEVICES="" uv run references --data-set matviz3d --material copper --first 50160 --count 40 --procs 4 --out outputs/references.json

For each seed the command reads `data/<data set>/<material>/sve_<seed>.hdf5` in float64. The guess is A = C(x), the stiffness of the voxel. The truncated solver is
`fft_solver.solve(C, "bbar", maxit=k)` from w = 0 with the tolerance 1e-10: k iterations of conjugate gradients with a Fourier preconditioner on the SOLID185 B-bar operator, for each k of `--ks`
(default 1 to 8). The error is the pooled relative error sqrt(sum |P - A|^2 / sum |A|^2) of the prediction P against the ground truth A over the volumes, the voxels and the 36 components.
The result file holds the two sums of every volume and k, so that every pooled or per-volume value can be formed again, with the iterations, the residuals and the convergence flag of the
solver. With `--procs 1` the volumes run in the main process, with `--procs 2` to 8 in that many spawned processes of one thread each. The result file must not exist.
"""
import argparse
import concurrent.futures as cf
import contextlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

from src.data import datasets
from src.solvers.fem import fft_solver

KS = tuple(range(1, 9))
TOL = 1e-10
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def volume_row(seed, root, ks):
    C, A = datasets.read_volume(seed, root)
    num, den = datasets.sums(C, A)
    row = {"seed": int(seed), "den": den, "guess": {"num": num, "error": float(np.sqrt(num / den))}, "cg": {}}
    for k in ks:
        sol = fft_solver.solve(C, "bbar", maxit=int(k), tol=TOL, workers=1)
        num, _ = datasets.sums(sol.A, A)
        row["cg"][str(k)] = {"num": num, "error": float(np.sqrt(num / den)), "iterations": [int(v) for v in sol.iterations], "residual": [float(v) for v in sol.residual],
                             "converged": bool(sol.converged)}
    return row


def pooled(rows, key, k=None):
    pick = (lambda r: r["guess"]["num"]) if key == "guess" else (lambda r: r["cg"][str(k)]["num"])
    return float(np.sqrt(sum(pick(r) for r in rows) / sum(r["den"] for r in rows)))


def _row(task):
    return volume_row(*task)


@contextlib.contextmanager
def one_thread():
    saved = {v: os.environ.get(v) for v in THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    try:
        yield
    finally:
        for v, x in saved.items():
            if x is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = x


def run(root, first, count, ks=KS, procs=1):
    """The result dict for the seeds `first` to `first + count - 1` of the folder `root`: the rows of every volume, the pooled errors and the error of each volume."""
    seeds = list(range(first, first + count))
    jobs = [(s, root, tuple(ks)) for s in seeds]
    t0 = time.time()
    if procs == 1:
        rows = [volume_row(*j) for j in jobs]
    else:
        with one_thread(), cf.ProcessPoolExecutor(max_workers=procs, mp_context=mp.get_context("spawn")) as ex:
            rows = list(ex.map(_row, jobs))
    return {"folder": str(root), "first": first, "count": count, "seeds": seeds, "ks": list(ks), "dtype": "float64", "solver": f"fft_solver.solve(C, 'bbar', maxit=k) from w = 0, tol {TOL:g}",
            "procs": procs, "wall_seconds": time.time() - t0, "rows": rows, "pooled": {"guess": pooled(rows, "guess"), "cg": {str(k): pooled(rows, "cg", k) for k in ks}},
            "per_volume": {"guess": {str(r["seed"]): r["guess"]["error"] for r in rows},
                           "cg": {str(k): {str(r["seed"]): r["cg"][str(k)]["error"] for r in rows} for k in ks}}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-set", default=datasets.DEFAULT, choices=list(datasets.DATA_SETS), help="the volumes data/<data set>/<material>")
    ap.add_argument("--material", choices=["copper", "zener-8"], default="copper")
    ap.add_argument("--first", type=int, required=True, help="the first seed")
    ap.add_argument("--count", type=int, required=True, help="the number of seeds")
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS), help="the numbers of CG iterations (default: 1 to 8)")
    ap.add_argument("--procs", type=int, default=1, help="the number of processes, 1 to 8 (default: 1)")
    ap.add_argument("--out", required=True, help="the result file (JSON); it must not exist")
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        print(f"references: {a.out} exists: a result file is never overwritten", file=sys.stderr)
        return 2
    if a.count < 1 or not 1 <= a.procs <= 8 or any(k < 1 for k in a.ks):
        ap.error("--count and --ks are positive, and --procs lies between 1 and 8")
    root = datasets.folder(a.data_set, a.material)
    missing = [s for s in range(a.first, a.first + a.count) if not (root / f"sve_{s}.hdf5").exists()]
    if missing:
        print(f"references: {len(missing)} volume files are missing in {root}, the first sve_{missing[0]}.hdf5: nothing was read", file=sys.stderr)
        return 2
    doc = run(root, a.first, a.count, a.ks, a.procs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"references {a.material} seeds {a.first} to {a.first + a.count - 1}: A = C {100 * doc['pooled']['guess']:.4f} %")
    for k in a.ks:
        print(f"  CG k = {k}: {100 * doc['pooled']['cg'][str(k)]:.6g} %")
    print(f"{doc['wall_seconds']:.0f} s, file {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
