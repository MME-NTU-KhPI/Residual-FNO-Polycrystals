"""The SOLID185 hexahedron of ANSYS on a unit voxel, in B-bar form: the strain-displacement matrix and the element stiffness.

ANSYS uses KEYOPT(2) = 0 for SOLID185, which is full 2 x 2 x 2 integration with the B-bar method; this is the variant "bbar". The variant "plain" is full integration without B-bar.

Conventions
    Node order   the corners of a voxel from its lowest corner as ANSYS I, J, K, L, M, N, O, P, with (ox, oy, oz) the offset in voxels along x, y, z: 0 (0,0,0), 1 (1,0,0), 2 (1,1,0), 3 (0,1,0),
                 4 (0,0,1), 5 (1,0,1), 6 (1,1,1), 7 (0,1,1) (`NODE_OFFSETS`). The 24 degrees of freedom of an element are node-major: u[3 a + c], c = 0, 1, 2 for ux, uy, uz.
    Natural      (xi, eta, zeta) in [-1, 1] along x, y, z; node a sits at 2 (ox, oy, oz) - 1. The Jacobian is I / 2 and det J = 1/8.
    Gauss        the 8 points (+-1, +-1, +-1) / sqrt(3) in the node order, each of weight 1, so each weighs det J = 1/8 and the weights sum to the voxel volume 1.
    Units        a voxel edge of 1; the element stiffness takes the unit of the stiffness times the length.
    Voigt        strain (exx, eyy, ezz, gxy, gyz, gxz) with the engineering shear g = 2 e; stress with the tensor shear. The strain-displacement matrix B is 6 x 24 in this order (`strain_matrix`).
    Mandel       the notation of this repository: e_M = (exx, eyy, ezz, sqrt2 exy, sqrt2 eyz, sqrt2 exz) and s_M likewise. With F = diag(1, 1, 1, sqrt2, sqrt2, sqrt2),
                 C_V[I, J] = C_M[I, J] / (F[I] F[J]) (`mandel_to_voigt`).
    B-bar        B_bar_g = B_g + (1/3) m (b_mean - b_g), m = (1, 1, 1, 0, 0, 0), b_g = m^T B_g the dilatation row at Gauss point g and b_mean its mean over the 8 points. The deviatoric strain
                 stays that of B and the dilatation is the element mean at every point. The stiffness is k = sum_g w_g det J B_bar_g^T C_V B_bar_g with the full C.
"""
import functools

import numpy as np

from src.data import microstructure as ms

VARIANTS = ("plain", "bbar")
NODE_OFFSETS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
NODE_NATURAL = 2 * NODE_OFFSETS - 1
GAUSS = NODE_NATURAL / np.sqrt(3.0)
F = ms.MANDEL_F


def _check(variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")


def mandel_to_voigt(C):
    """(..., 6, 6) Mandel stiffness -> Voigt with engineering shear: C_V[I, J] = C_M[I, J] / (F[I] F[J])."""
    return np.asarray(C) / np.outer(F, F)


def _plain_B(points):
    t = 1.0 + NODE_NATURAL[None] * points[:, None, :]
    dN = np.empty(t.shape)
    for i, (j, k) in enumerate(((1, 2), (0, 2), (0, 1))):
        dN[..., i] = NODE_NATURAL[:, i] * t[..., j] * t[..., k] / 8.0
    dN *= 2.0
    B = np.zeros((len(points), 6, 24))
    for a in range(8):
        x, y, z = dN[:, a, 0], dN[:, a, 1], dN[:, a, 2]
        c = 3 * a
        B[:, 0, c], B[:, 1, c + 1], B[:, 2, c + 2] = x, y, z
        B[:, 3, c], B[:, 3, c + 1] = y, x
        B[:, 4, c + 1], B[:, 4, c + 2] = z, y
        B[:, 5, c], B[:, 5, c + 2] = z, x
    return B


def strain_matrix(variant, points=None):
    """(P, 6, 24) Voigt strain-displacement matrix at natural points (P, 3); the 8 Gauss points when `points` is None."""
    _check(variant)
    P = GAUSS if points is None else np.atleast_2d(np.asarray(points, dtype=float))
    B = _plain_B(P)
    if variant == "bbar":
        b_mean = _plain_B(GAUSS)[:, :3].sum(1).mean(0)
        B[:, :3] += (b_mean - B[:, :3].sum(1))[:, None, :] / 3.0
    return B


@functools.cache
def _tensor(variant):
    B = strain_matrix(variant)
    T = np.einsum('gia,gjb->ijab', B, B) / 8.0
    T.flags.writeable = False
    return T


def element_stiffness(C, variant="bbar"):
    """(..., 6, 6) Mandel stiffness -> (..., 24, 24) element stiffness on the unit voxel; linear in C."""
    _check(variant)
    return np.tensordot(mandel_to_voigt(C), _tensor(variant), axes=([-2, -1], [0, 1]))
