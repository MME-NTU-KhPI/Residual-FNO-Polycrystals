"""The named data sets, the volume files, the standardization and the pooled error.

A volume is one HDF5 file `data/<data set>/<material>/sve_<seed>.hdf5` with the datasets `voxels` (the grain index of every voxel), `C_grain` (the Mandel stiffness of every grain, Pa) and
`A` (the ground truth, (n, n, n, 6, 6), Pa per unit Mandel strain). The seeds of a data set are consecutive: the first `sizes[0]` train, the next `sizes[1]` validate and the last `sizes[2]` are the test set.
`train_stats` is the standardization of the training volumes: the mean and the standard deviation of each channel, averaged over the channel orbits of the cube group, for the 21 channels of C and
the 36 channels of A. `c0`, the stiffness scale of the residual input, is the mean of the six diagonal entries of the Mandel stiffness over the training voxels, in Pa.
"""
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np
import torch

from src import settings
from src.data.microstructure import upper_triangle
from src.data.symmetries import Octahedral


class DataSet(NamedTuple):
    first: int
    sizes: tuple


DATA_SETS = {
    "matviz3d": DataSet(50000, (140, 20, 40)),
    "voronoi": DataSet(1000, (140, 20, 40)),
    "matviz3d-final-test": DataSet(50280, (0, 0, 40)),
    "voronoi-second-test": DataSet(1280, (0, 0, 40)),
}
DEFAULT = "matviz3d"


def folder(data_set, material="copper"):
    """The folder `data/<data set>/<material>` of the volume files."""
    return settings.DATA / data_set / material


def seed_lists(first, n_train, n_val, n_test):
    """{"train", "val", "test"}: consecutive lists of seeds in this order, from `first`."""
    a, b = first + n_train, first + n_train + n_val
    return {"train": list(range(first, a)), "val": list(range(a, b)), "test": list(range(b, b + n_test))}


def data_set_lists(name=DEFAULT):
    """The seed lists of the data set `name`."""
    ds = DATA_SETS[name]
    return seed_lists(ds.first, *ds.sizes)


def read_volume(seed, root):
    """(C6, A), both float64 (n, n, n, 6, 6): the Mandel stiffness of every voxel and the ground truth A[x, y, z, i, l] = stress component i under load l."""
    with h5py.File(Path(root) / f"sve_{int(seed)}.hdf5", "r") as f:
        return f["C_grain"][...][f["voxels"][...]], f["A"][...].astype(np.float64)


def load_arrays(seeds, root):
    """The training arrays: C as (S, n, n, n, 21) float32 (the upper triangle of the Mandel stiffness) and A as (S, n, n, n, 36) float32."""
    Cs, As = [], []
    for s in seeds:
        with h5py.File(Path(root) / f"sve_{int(s)}.hdf5", "r") as f:
            vox, Cg, A = f["voxels"][...], f["C_grain"][...], f["A"][...]
        Cs.append(upper_triangle(Cg[vox]).astype(np.float32))
        As.append(A.astype(np.float32).reshape(A.shape[:3] + (36,)))
    return np.stack(Cs), np.stack(As)


def _float64(x):
    return x.detach().cpu().double().numpy() if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.float64)


def sums(P, R):
    """(sum |P - R|^2, sum |R|^2) in float64."""
    P, R = _float64(P), _float64(R)
    return float(((P - R) ** 2).sum()), float((R ** 2).sum())


class Pooled:
    """The pooled relative error over volumes: sqrt(sum of the squared differences / sum of the squared references), the sums in float64."""

    def __init__(self):
        self.num = self.den = 0.0

    def add(self, P, R):
        """Adds one volume; returns its own error."""
        n, d = sums(P, R)
        self.num += n
        self.den += d
        return float(np.sqrt(n / d))

    @property
    def value(self):
        return float(np.sqrt(self.num / self.den))


def stiffness_stats(X):
    """(xm, xs, c0) of the stiffness channels X (V, 21, n, n, n): the orbit statistics of the 21 channels and the stiffness scale c0."""
    xm, xs = Octahedral.orbit_stats(X, Octahedral(dev="cpu", head="a36").orbits21)
    i, j = np.triu_indices(6)
    return xm, xs, float(X[:, [k for k in range(21) if i[k] == j[k]]].double().mean())


def train_stats(C21, A36):
    """The standardization of the training volumes (arrays as `load_arrays` returns them): xm, xs (1, 21, 1, 1, 1), ym, ys (1, 36, 1, 1, 1) and c0."""
    X = torch.from_numpy(np.ascontiguousarray(np.asarray(C21).transpose(0, 4, 1, 2, 3)))
    Y = torch.from_numpy(np.ascontiguousarray(np.asarray(A36).transpose(0, 4, 1, 2, 3)))
    xm, xs, c0 = stiffness_stats(X)
    ym, ys = Octahedral.orbit_stats(Y, Octahedral(dev="cpu", head="a36").orbits_y)
    return dict(xm=xm, xs=xs, ym=ym, ys=ys, c0=c0)
