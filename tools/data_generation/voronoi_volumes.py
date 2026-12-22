"""The earlier Voronoi volumes: periodic Voronoi microstructures from a seed, with their ground truth.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 uv run voronoi_volumes --material copper --first 1000 --count 200 [--n 32] [--ngrain G] [--out DIR] [--procs 4]

For each seed the command makes `ngrain` seed points and orientations (`src/data/corpus.py`, the seed fixes both and the material only sets the stiffness), assigns each voxel to the nearest point with
periodic images, takes the stiffness of the grains of the material, and solves the six load cases with the element solver of `src/solvers/fem/fft_solver.py` (B-bar, tolerance 1e-10, 500
iterations at most). It writes `<out>/sve_<seed>.hdf5` (the layout of `files.py`); the default `--out` is `data/voronoi/<material>`, and a seed whose file exists is skipped. The grid is `--n`
voxels on an edge (default 32), and `--ngrain` defaults to n^3 // 20 (1,638 grains for n = 32). Larger grids, for example `--n 64`, need an `--out` of their own (docs/DATA.md).
"""
import argparse
import concurrent.futures as cf
import multiprocessing as mp
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from src.data import corpus, datasets  # noqa: E402
from tools.data_generation import files  # noqa: E402

ORIENTATION = "quat (w,x,y,z), active rotation g; C_grain = g g g g : C0"
MAX_PROCS = 4


def make_volume(seed, n, ngrain, material):
    """(arrays, attrs) of the volume of one seed."""
    pts, quat, C_grain = corpus.microstructure(seed, ngrain, material)
    voxels = corpus.voxelise(pts, n)
    arrays, facts = files.ground_truth(voxels, C_grain)
    attrs = {**files.attributes(seed, n, ngrain, material, ORIENTATION), **facts}
    return {"voxels": voxels, "quat": quat, "C_grain": C_grain, **arrays}, attrs


def make_one(job):
    seed, n, ngrain, material, out = job
    path = Path(out) / f"sve_{seed}.hdf5"
    if path.exists():
        return seed, "exists"
    files.write_volume(path, *make_volume(seed, n, ngrain, material))
    return seed, "written"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--material", choices=list(corpus.MATERIALS), default="copper")
    ap.add_argument("--first", type=int, required=True, help="the first seed")
    ap.add_argument("--count", type=int, required=True, help="the number of seeds")
    ap.add_argument("--n", type=int, default=32, help="the voxels on an edge (default 32)")
    ap.add_argument("--ngrain", type=int, default=None, help="the number of grains (default n^3 // 20)")
    ap.add_argument("--out", default=None, help="the folder of the files (default data/voronoi/<material>)")
    ap.add_argument("--procs", type=int, default=1, help=f"processes of one thread each (at most {MAX_PROCS})")
    a = ap.parse_args(argv)
    if a.count < 1 or a.n < 2 or not 1 <= a.procs <= MAX_PROCS:
        ap.error(f"--count is 1 or more, --n is 2 or more and --procs lies between 1 and {MAX_PROCS}")
    out = a.out or datasets.folder("voronoi", a.material)
    jobs = [(s, a.n, a.ngrain or a.n ** 3 // 20, a.material, str(out)) for s in range(a.first, a.first + a.count)]
    if a.procs == 1:
        results = list(map(make_one, jobs))
    else:
        with cf.ProcessPoolExecutor(max_workers=a.procs, mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(make_one, jobs))
    print(f"{sum(r == 'written' for _, r in results)} files written, {sum(r == 'exists' for _, r in results)} existed, in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
