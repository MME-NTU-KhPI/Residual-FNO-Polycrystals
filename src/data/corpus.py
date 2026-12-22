"""Periodic Voronoi microstructures from a seed: the grains, their orientations and their stiffness.

The seed fixes the seed points of the grains and their orientations; the material is a separate argument, so one seed gives the same grains for every material.
`tools/data_generation/voronoi_volumes.py` solves the volumes of these microstructures. Voxels are indexed [x, y, z] and the Mandel notation of
`src/data/microstructure.py` is used throughout.
"""
import numpy as np
from scipy.spatial import cKDTree

from src.data.microstructure import cubic_stiffness, to_mandel4

MATERIALS = {"copper": (168.4, 121.4, 75.4), "zener-8": (168.4, 121.4, 188.0)}   # c11, c12, c44 in GPa
CODES = {"Cu": "copper", "Z8": "zener-8"}


def quat_to_matrix(q):
    """The rotation matrix (3, 3) of the unit quaternion q = (w, x, y, z)."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def microstructure(seed, ngrain, material="copper"):
    """(points, quaternions, stiffness) of `ngrain` grains: the seed points (ngrain, 3) in the unit cube, the orientations (ngrain, 4) drawn uniformly, and the Mandel stiffness (ngrain, 6, 6) in Pa."""
    rng = np.random.default_rng(seed)
    pts = rng.random((ngrain, 3))
    q = rng.normal(size=(ngrain, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    c11, c12, c44 = MATERIALS[CODES.get(material, material)]
    C0 = cubic_stiffness(c11 * 1e9, c12 * 1e9, c44 * 1e9)
    C = np.stack([to_mandel4(np.einsum('pi,qj,rk,sl,ijkl->pqrs', g, g, g, g, C0)) for g in (quat_to_matrix(qq) for qq in q)])
    return pts, q, C


def voxelise(pts, n):
    """The grain index (n, n, n) int32 of every voxel: the nearest seed point to the voxel centre, with periodic images of the points."""
    offs = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    imgs = (pts[None] + offs[:, None]).reshape(-1, 3)
    owner = np.tile(np.arange(len(pts)), len(offs))
    c = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    _, idx = cKDTree(imgs).query(np.stack([X, Y, Z], -1).reshape(-1, 3))
    return owner[idx].reshape(n, n, n).astype(np.int32)
