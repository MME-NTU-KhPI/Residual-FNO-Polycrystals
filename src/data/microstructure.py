"""Stiffness, Mandel notation and the symmetries of the cube.

Mandel notation orders the six components xx, yy, zz, xy, yz, xz (`MANDEL_MAP`) and gives the shear components the factor sqrt(2) (`MANDEL_F`), so that the 6 x 6 rotation of a stiffness
or of a localization tensor is orthogonal. `cubic_stiffness` gives the fourth-order stiffness of a cubic crystal in its own axes, `orientation_matrix` the orientation of a grain from the
three angles that a MatViz3D file stores, `to_mandel4` and `to_mandel2` convert tensors, `upper_triangle` takes the 21 independent entries of a Mandel matrix, and `von_mises` is the von Mises stress.
`octahedral_group`, `mandel_rotation`, `channel_maps` and `spatial_action` describe the 48 symmetries of the cube on the channels and on the voxels of a field (`src/data/symmetries.py` applies them).
"""
import itertools

import numpy as np

C11, C12, C44 = 168.4e9, 121.4e9, 75.4e9   # copper, Pa
MANDEL_MAP = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
MANDEL_F = np.array([1.0, 1.0, 1.0, np.sqrt(2), np.sqrt(2), np.sqrt(2)])


def cubic_stiffness(c11=C11, c12=C12, c44=C44):
    """The fourth-order stiffness (3, 3, 3, 3) of a cubic crystal in its own axes."""
    C = np.zeros((3, 3, 3, 3))
    for i, j, k, l in itertools.product(range(3), repeat=4):
        if i == j == k == l:
            C[i, j, k, l] = c11
        elif i == j and k == l:
            C[i, j, k, l] = c12
        elif (i == k and j == l) or (i == l and j == k):
            C[i, j, k, l] = c44
    return C


def _Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def _Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def orientation_matrix(angles):
    """The orientation g (3, 3) of a grain from its Bunge angles (phi1, Phi, phi2) in radians, as MatViz3D writes them: g = (Rz(phi2) Rx(Phi) Rz(phi1))^T."""
    p1, P, p2 = np.asarray(angles, dtype=float)
    return (_Rz(p2) @ _Rx(P) @ _Rz(p1)).T


def von_mises(T):
    """The von Mises stress sqrt(3/2 s:s) of the deviator s of the stress tensors T (..., 3, 3)."""
    d = T - np.eye(3) * np.trace(T, axis1=-2, axis2=-1)[..., None, None] / 3
    return np.sqrt(1.5 * np.einsum('...ij,...ij->...', d, d))


def to_mandel4(C):
    """(..., 3, 3, 3, 3) -> (..., 6, 6) in Mandel notation."""
    out = np.empty(C.shape[:-4] + (6, 6))
    for I, (i, j) in enumerate(MANDEL_MAP):
        for J, (k, l) in enumerate(MANDEL_MAP):
            out[..., I, J] = MANDEL_F[I] * MANDEL_F[J] * C[..., i, j, k, l]
    return out


def to_mandel2(T):
    """(..., 3, 3) -> (..., 6) in Mandel notation."""
    return np.stack([MANDEL_F[I] * T[..., i, j] for I, (i, j) in enumerate(MANDEL_MAP)], -1)


def upper_triangle(C6):
    """The 21 independent components of Mandel matrices, (..., 6, 6) -> (..., 21)."""
    i, j = np.triu_indices(6)
    return C6[..., i, j]


def octahedral_group():
    """The 48 signed permutation matrices of the cube (rotations and reflections, which are symmetries of an even-rank tensor) as integer (3, 3) arrays, the identity first."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            Q = np.zeros((3, 3), dtype=int)
            for j in range(3):
                Q[perm[j], j] = signs[j]
            out.append(Q)
    out.sort(key=lambda Q: -int(np.array_equal(Q, np.eye(3, dtype=int))))
    return out


def mandel_rotation(Q):
    """The (6, 6) matrix R with mandel2(Q T Q^T) = R mandel2(T) for symmetric T. It is orthogonal, so a stiffness or localization tensor transforms as R M R^T."""
    R = np.zeros((6, 6))
    for I, (i, j) in enumerate(MANDEL_MAP):
        T = np.zeros((3, 3))
        if i == j:
            T[i, i] = 1.0
        else:
            T[i, j] = T[j, i] = 1.0 / np.sqrt(2)
        R[:, I] = to_mandel2(Q @ T @ Q.T)
    return R


def channel_maps(Q):
    """The linear maps of the symmetry Q on the 21 upper-triangle channels and on the 36 channels of a Mandel matrix: C' = R C R^T."""
    R = mandel_rotation(Q)
    iu, ju = np.triu_indices(6)
    M21 = np.zeros((21, 21))
    for k, (i, j) in enumerate(zip(iu, ju)):
        E = np.zeros((6, 6))
        E[i, j] = E[j, i] = 1.0
        M21[:, k] = (R @ E @ R.T)[iu, ju]
    M36 = np.zeros((36, 36))
    for k in range(36):
        E = np.zeros(36)
        E[k] = 1.0
        M36[:, k] = (R @ E.reshape(6, 6) @ R.T).reshape(36)
    return M21, M36


def spatial_action(Q):
    """The axis permutation and flips that move a voxel field by Q, F'(x) = F(Q^T x): (inv, flips). Flip the listed input axes first, then transpose by `inv`."""
    p = [int(np.argmax(np.abs(Q[:, j]))) for j in range(3)]
    s = [int(Q[p[j], j]) for j in range(3)]
    inv = [p.index(k) for k in range(3)]
    flips = [j for j in range(3) if s[j] < 0]
    return inv, flips
