"""A volume file from MatViz3D: the grains and orientations of a stress run, with their ground truth.

    uv run matviz3d_volume STRESS_FILE --seed N --out data/matviz3d [--seed-sites crystallization_seeds.csv] [--materials copper zener-8]

STRESS_FILE is the HDF5 file of a MatViz3D stress run (`--run_stress_calc --solver fft --stress_mode stiffness`; the commands are in docs/DATA.md). The group that `last_set` names holds `voxels`,
the grain map with the ids 1 to G in [x, y, z] order, and `local_cs`, the Bunge angles (phi1, Phi, phi2) in radians of the passive matrix g, row g for grain g and row 0 unused. For each material
the command writes `<out>/<material>/sve_<seed>.hdf5` (the layout of `files.py`) with the datasets `voxels` (the ids minus 1), `quat` (the unit quaternion (w, x, y, z), w not negative, of the
active rotation R = g^T), `C_grain` = R R R R : C0 with C0 the cubic stiffness of the material, `bunge_rad` (the angles as MatViz3D wrote them), `seed_sites` (the seed sites of the run, when
`--seed-sites` names the file crystallization_seeds.csv of the same run), and the ground truth `A`, `sigma_avg` and `iters` of the element solver (B-bar, tolerance 1e-10, 2,000 iterations at most).
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

from src.data import corpus
from src.data.microstructure import cubic_stiffness, orientation_matrix, to_mandel4
from tools.data_generation import files

MAXIT = 2000
ORIENTATION = "quat (w,x,y,z), active rotation R = g^T of the Bunge matrix g of bunge_rad; C_grain = R R R R : C0"


def matrix_to_quat(R):
    """The unit quaternion (w, x, y, z) with w not negative of rotation matrices R (..., 3, 3); the largest of 1 + trace and 1 + R_ii - R_jj - R_kk fixes the formula."""
    R = np.asarray(R, dtype=float)
    batch = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    d = np.stack([np.trace(R, axis1=1, axis2=2), R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]], axis=1)
    case = d.argmax(axis=1)
    q = np.empty((len(R), 4))
    for c in range(4):
        r = R[case == c]
        if not len(r):
            continue
        if c == 0:
            s = 2 * np.sqrt(1 + np.trace(r, axis1=1, axis2=2))
            q[case == c] = np.column_stack([s / 4, (r[:, 2, 1] - r[:, 1, 2]) / s, (r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 1, 0] - r[:, 0, 1]) / s])
        elif c == 1:
            s = 2 * np.sqrt(1 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2])
            q[case == c] = np.column_stack([(r[:, 2, 1] - r[:, 1, 2]) / s, s / 4, (r[:, 0, 1] + r[:, 1, 0]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s])
        elif c == 2:
            s = 2 * np.sqrt(1 - r[:, 0, 0] + r[:, 1, 1] - r[:, 2, 2])
            q[case == c] = np.column_stack([(r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 0, 1] + r[:, 1, 0]) / s, s / 4, (r[:, 1, 2] + r[:, 2, 1]) / s])
        else:
            s = 2 * np.sqrt(1 - r[:, 0, 0] - r[:, 1, 1] + r[:, 2, 2])
            q[case == c] = np.column_stack([(r[:, 1, 0] - r[:, 0, 1]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s, (r[:, 1, 2] + r[:, 2, 1]) / s, s / 4])
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    return q.reshape(batch + (4,))


def grain_stiffness(quat, material):
    """C_grain (G, 6, 6) in Pa, Mandel: the expression of `corpus.microstructure` on the quaternions."""
    c11, c12, c44 = corpus.MATERIALS[material]
    C0 = cubic_stiffness(c11 * 1e9, c12 * 1e9, c44 * 1e9)
    return np.stack([to_mandel4(np.einsum("pi,qj,rk,sl,ijkl->pqrs", g, g, g, g, C0)) for g in (corpus.quat_to_matrix(q) for q in np.asarray(quat))])


def read_matviz3d(path):
    """(voxels, bunge_rad) of the group that `last_set` names in a MatViz3D stress file: the grain map (n, n, n) int32 with the ids 1 to G reduced by 1, and the angles (G, 3) float32.
    ValueError when the ids are not the numbers 1 to G of the rows of the angle table."""
    with h5py.File(path, "r") as f:
        group = f[str(int(f["last_set"][()]))]
        ids, local_cs = group["voxels"][()].astype(np.int32), group["local_cs"][()].astype(np.float32)
    if ids.ndim != 3 or len(set(ids.shape)) != 1 or local_cs.ndim != 2 or local_cs.shape[1] != 3:
        raise ValueError(f"{path}: the grain map must be a cube and local_cs must have the shape (G + 1, 3)")
    if not np.array_equal(np.unique(ids), np.arange(1, local_cs.shape[0])):
        raise ValueError(f"{path}: the ids of the grain map must be the numbers 1 to {local_cs.shape[0] - 1} of the rows of local_cs")
    return ids - 1, local_cs[1:]


def read_seed_sites(path):
    """The seed sites (G, 3) int32 of a crystallization_seeds.csv of MatViz3D (header x,y,z,color; the color column runs 1 to G in order)."""
    lines = Path(path).read_text().splitlines()
    rows = np.array([[int(v) for v in line.split(",")] for line in lines[1:] if line.strip()], dtype=np.int64)
    if lines[0].strip() != "x,y,z,color" or not np.array_equal(rows[:, 3], np.arange(1, len(rows) + 1)):
        raise ValueError(f"{path} must have the header x,y,z,color and the colors 1 to G in order")
    return rows[:, :3].astype(np.int32)


def make_volume(voxels, bunge_rad, material, seed, seed_sites=None, maxit=MAXIT):
    """(arrays, attrs) of one material: the stiffness of the grains from the angles, and the ground truth."""
    quat = matrix_to_quat(np.stack([orientation_matrix(row) for row in np.asarray(bunge_rad, dtype=np.float64)]))
    C_grain = grain_stiffness(quat, material)
    arrays = {"voxels": voxels.astype(np.int32), "quat": quat, "C_grain": C_grain, "bunge_rad": np.asarray(bunge_rad, dtype=np.float32)}
    if seed_sites is not None:
        arrays["seed_sites"] = seed_sites
    truth, facts = files.ground_truth(arrays["voxels"], C_grain, maxit=maxit)
    return {**arrays, **truth}, {**files.attributes(seed, voxels.shape[0], len(quat), material, ORIENTATION), **facts}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stress_file", type=Path, help="the HDF5 file of a MatViz3D stress run")
    ap.add_argument("--seed", type=int, required=True, help="the seed of the volume: the number in the file name sve_<seed>.hdf5")
    ap.add_argument("--out", type=Path, required=True, help="the folder; the files go to <out>/<material>/sve_<seed>.hdf5")
    ap.add_argument("--seed-sites", type=Path, help="crystallization_seeds.csv of the same run")
    ap.add_argument("--materials", nargs="+", default=list(corpus.MATERIALS), choices=list(corpus.MATERIALS), help="the materials (default: all)")
    ap.add_argument("--maxit", type=int, default=MAXIT, help="the most iterations of a load case (default %(default)s)")
    a = ap.parse_args(argv)
    try:
        voxels, bunge = read_matviz3d(a.stress_file)
        sites = read_seed_sites(a.seed_sites) if a.seed_sites else None
        for material in a.materials:
            path = a.out / material / f"sve_{a.seed}.hdf5"
            files.write_volume(path, *make_volume(voxels, bunge, material, a.seed, sites, a.maxit))
            print(f"wrote {path}")
    except (OSError, ValueError, KeyError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
