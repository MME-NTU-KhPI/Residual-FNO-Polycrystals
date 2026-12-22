"""The Fourier solver for the periodic finite-element problem of the SOLID185 element: conjugate gradients, matrix-free, with a Fourier preconditioner.

The method is that of Schneider, Merkert and Kabel (2017), with the B-bar element of `src.solvers.fem.solid185` (variant "bbar") in place of the trilinear hexahedron with reduced integration
("plain" is the full-integration element). The conjugate gradients run in float64 and are preconditioned by the operator of a homogeneous reference stiffness on the same element, which is
block circulant and so diagonal in Fourier space. `solve` gives the ground truth A of the data sets.

Conventions
    Unknown      w, the periodic part of the displacement, (n, n, n, 3) at the n^3 periodic nodes; u = E x + w for the macroscopic strain E. Node (i, j, k) is the lowest corner of voxel [i, j, k], and
                 corner (ox, oy, oz) of that voxel is node ((i + ox) mod n, (j + oy) mod n, (k + oz) mod n). Fields are (..., n, n, n, 3); leading axes are independent load cases.
    System       K w = b. K is the sum of the element matrices over the periodic wrap, and b is minus the assembled force of the uniform strain E. The affine part gives the strain E in every
                 element (the patch test). K is symmetric and positive semidefinite with the 3 translations as null space; b has zero mean, and so have the iterates.
    Load cases   The load case k of `solve` is the Mandel unit strain k: 1 on the diagonal for k < 3 and 1 / sqrt(2) on the off-diagonal pair for k >= 3.
    Symbol       a plane wave w = what exp(i q . x) with q = 2 pi m / n gives K_ref w = S(q) what exp(i q . x); the symbol S(q) is Hermitian, and `precondition` inverts it for q != 0.
    Stop rule    a load case stops when its recursive residual ||r|| / ||b|| is below `tol` and the residual b - K w recomputed from the iterate is below `tol` too; if that one is not, the load case
                 restarts from it. A load case whose ||b|| is below RHS_FLOOR times the norm of its unassembled element forces (a homogeneous material) has w = 0 and 0 iterations.
"""
import time
from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft

from src.data import microstructure as ms
from src.solvers.fem import solid185 as fe

OFFSETS = fe.NODE_OFFSETS
F = ms.MANDEL_F
EPS = np.finfo(float).eps
RHS_FLOOR = 1000 * EPS
SYMMETRY = 1e-9


@dataclass
class Solution:
    A: np.ndarray
    w: np.ndarray
    iterations: np.ndarray
    residual: np.ndarray
    converged: bool
    history: list
    seconds: float


def _variant(variant):
    if variant not in fe.VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, expected one of {fe.VARIANTS}")


def _volume(C):
    C = np.asarray(C)
    if C.ndim != 5 or C.shape[-2:] != (6, 6) or not C.shape[0] == C.shape[1] == C.shape[2]:
        raise ValueError(f"C must have shape (n, n, n, 6, 6), got {C.shape}")
    if C.shape[0] < 2:
        raise ValueError(f"C needs at least 2 voxels per edge, got {C.shape[0]}")
    C = C.astype(float, copy=False)
    if not np.isfinite(C).all():
        raise ValueError("C holds a non-finite value")
    if np.abs(C - C.swapaxes(-1, -2)).max() > SYMMETRY * np.abs(C).max():
        raise ValueError(f"C is not symmetric to a relative {SYMMETRY:g}")
    return C


def _stiffness(C_ref):
    C_ref = np.asarray(C_ref, dtype=float)
    if C_ref.shape != (6, 6):
        raise ValueError(f"C_ref must have shape (6, 6), got {C_ref.shape}")
    if not np.isfinite(C_ref).all():
        raise ValueError("C_ref holds a non-finite value")
    if np.abs(C_ref - C_ref.T).max() > SYMMETRY * np.abs(C_ref).max():
        raise ValueError(f"C_ref is not symmetric to a relative {SYMMETRY:g}")
    ev = np.linalg.eigvalsh((C_ref + C_ref.T) / 2)
    if ev[0] <= 0 or ev[0] <= 6 * EPS * ev[-1]:
        raise ValueError(f"C_ref is not positive definite: eigenvalues {ev[0]:.3e} to {ev[-1]:.3e}")
    return C_ref


def _tensor(E):
    E = np.asarray(E, dtype=float)
    if E.shape == (6,):
        T = np.zeros((3, 3))
        for I, (i, j) in enumerate(ms.MANDEL_MAP):
            T[i, j] = T[j, i] = E[I] / F[I]
        return T
    if E.shape != (3, 3):
        raise ValueError(f"E must be a (3, 3) tensor or a (6,) Mandel vector, got shape {E.shape}")
    if np.abs(E - E.T).max() > SYMMETRY * max(np.abs(E).max(), np.finfo(float).tiny):
        raise ValueError("E is not symmetric")
    return E


def _unit_strains():
    return np.stack([_tensor(np.eye(6)[k]) for k in range(6)])


def _voigt(T):
    """(..., 3, 3) strain tensors -> (..., 6) Voigt strain with the engineering shear."""
    return np.stack([T[..., i, j] * (1.0 if I < 3 else 2.0) for I, (i, j) in enumerate(ms.MANDEL_MAP)], -1)


def _fields(w, n):
    w = np.asarray(w, dtype=float)
    if w.ndim < 4 or w.shape[-4:] != (n, n, n, 3):
        raise ValueError(f"a field must have shape (..., {n}, {n}, {n}, 3), got {w.shape}")
    return w.reshape((-1, n, n, n, 3))


class _Operator:
    """K for one stiffness volume: the element strains of all load cases in two matrix products, the stress in a batch of 6 x 6."""

    def __init__(self, C, variant):
        _variant(variant)
        self.n = C.shape[0]
        B = fe.strain_matrix(variant)
        self.B = B.reshape(48, 24)
        self.B_t = np.ascontiguousarray(self.B.T)
        self.B_w = np.ascontiguousarray(self.B / 8.0)
        self.B_mean = B.mean(0)
        self.CV = fe.mandel_to_voigt(C).reshape(-1, 6, 6)
        self.CV_t = np.ascontiguousarray(self.CV.swapaxes(-1, -2))

    def _corners(self, u):
        n, L = self.n, u.shape[3]
        return np.stack([np.roll(u, (-ox, -oy, -oz), (0, 1, 2)) for ox, oy, oz in OFFSETS], -2).reshape(n ** 3 * L, 24)

    def _scatter(self, f):
        n = self.n
        f = f.reshape(n, n, n, -1, 8, 3)
        out = np.zeros(f.shape[:4] + (3,))
        for a, (ox, oy, oz) in enumerate(OFFSETS):
            out += np.roll(f[..., a, :], (ox, oy, oz), (0, 1, 2))
        return out

    def apply(self, w):
        """(L, n, n, n, 3) -> (L, n, n, n, 3): the element forces k_e w_e, summed over the periodic wrap."""
        n, L = self.n, w.shape[0]
        eps = (self._corners(np.moveaxis(w, 0, 3)) @ self.B_t).reshape(n ** 3, L * 8, 6)
        sig = (eps @ self.CV_t).reshape(n ** 3 * L, 48)
        return np.ascontiguousarray(np.moveaxis(self._scatter(sig @ self.B_w), 3, 0))

    def element_force(self, E):
        """(L, 3, 3) strains -> (n^3, L, 24): the unassembled forces of the uniform strain, Bmean^T C_e E."""
        sig = np.einsum('nij,lj->nli', self.CV, _voigt(E))
        return sig @ self.B_mean

    def rhs(self, E):
        f = self.element_force(E)
        return _project(-np.moveaxis(self._scatter(f), 3, 0)), np.linalg.norm(f, axis=(0, 2))

    def mean_strain(self, w):
        """(L, n, n, n, 3) -> (L, n, n, n, 6): the Mandel strain of w averaged over the 8 Gauss points of each element."""
        n, L = self.n, w.shape[0]
        eps = (self._corners(np.moveaxis(w, 0, 3)) @ self.B_mean.T).reshape(n, n, n, L, 6) / F
        return np.moveaxis(eps, 3, 0)


def apply_operator(w, C, variant="bbar"):
    """K w for the periodic nodal field w (..., n, n, n, 3): the folded sparse matrix P^T K P of `solid185.assemble_sparse`, matrix-free."""
    C = _volume(C)
    w = np.asarray(w, dtype=float)
    return _Operator(C, variant).apply(_fields(w, C.shape[0])).reshape(w.shape)


def rhs(C, E, variant="bbar"):
    """(n, n, n, 3): minus the assembled force of the affine field E x, folded onto the periodic nodes."""
    C = _volume(C)
    return _Operator(C, variant).rhs(_tensor(E)[None])[0][0]


def reference_symbol(C_ref, n, variant="bbar"):
    """The (n, n, n // 2 + 1, 3, 3) complex symbol S(q) of the periodic operator of the homogeneous stiffness C_ref (6, 6, Mandel)."""
    _variant(variant)
    if int(n) != n or n < 2:
        raise ValueError(f"n must be an integer of at least 2, got {n}")
    k = fe.element_stiffness(_stiffness(C_ref), variant).reshape(8, 3, 8, 3)
    q = 2 * np.pi * np.fft.fftfreq(n, 1.0 / n) / n
    qz = 2 * np.pi * np.arange(n // 2 + 1) / n
    phase = np.exp(1j * (q[:, None, None, None] * OFFSETS[:, 0] + q[None, :, None, None] * OFFSETS[:, 1]
                         + qz[None, None, :, None] * OFFSETS[:, 2]))
    return np.einsum('xyza,acbd,xyzb->xyzcd', phase.conj(), k, phase, optimize=True)


def _inverse(symbol):
    S = np.array(symbol, dtype=complex)
    S[0, 0, 0] = np.eye(3)
    inv = np.linalg.inv(S)
    inv[0, 0, 0] = 0.0
    return inv


def _apply_inverse(r, inv, workers):
    n = inv.shape[0]
    rh = sfft.rfftn(r, axes=(-4, -3, -2), workers=workers)
    return sfft.irfftn(np.einsum('xyzcd,...xyzd->...xyzc', inv, rh), s=(n, n, n), axes=(-4, -3, -2), workers=workers)


def precondition(r, symbol, workers=1):
    """K_ref^-1 r for the fields r (..., n, n, n, 3): the 3 x 3 blocks of `symbol` inverted per wavevector, zero at q = 0."""
    symbol = np.asarray(symbol)
    n = symbol.shape[0]
    if symbol.shape != (n, n, n // 2 + 1, 3, 3):
        raise ValueError(f"symbol must have shape (n, n, n // 2 + 1, 3, 3), got {symbol.shape}")
    r = np.asarray(r, dtype=float)
    _fields(r, n)
    return _apply_inverse(r, _inverse(symbol), workers)


def _project(r):
    """r (L, n, n, n, 3) without its mean over the nodes: the mean of b - K w is round-off, K and b have none in exact arithmetic."""
    return r - r.mean((1, 2, 3), keepdims=True)


def _dot(a, b):
    return np.einsum('lxyzc,lxyzc->l', a, b)


def _cg(op, inv, b, floor, tol, maxit, workers):
    L = b.shape[0]
    bn = np.sqrt(_dot(b, b))
    active = bn > floor
    x, r = np.zeros_like(b), b.copy()
    z = np.zeros_like(b)
    z[active] = _apply_inverse(r[active], inv, workers)
    p, rz = z.copy(), _dot(r, z)
    iterations, history = np.zeros(L, dtype=int), [[] for _ in range(L)]
    residual, converged, last = np.zeros(L), ~active, np.full(L, np.inf)
    for it in range(1, maxit + 1):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        pi = p[idx]
        Kp = op.apply(pi)
        pKp = _dot(pi, Kp)
        good = np.isfinite(pKp) & (pKp > 0)
        alpha = np.where(good, rz[idx] / np.where(good, pKp, 1.0), 0.0)
        x[idx] += alpha[:, None, None, None, None] * pi
        r[idx] -= alpha[:, None, None, None, None] * Kp
        rel = np.sqrt(_dot(r[idx], r[idx])) / bn[idx]
        iterations[idx] = it
        for l, v in zip(idx, rel):
            history[l].append(float(v))
        broken = idx[~good]
        active[broken] = False
        check = idx[good & (rel < tol)]
        if check.size:
            true = _project(b[check] - op.apply(x[check]))
            true_rel = np.sqrt(_dot(true, true)) / bn[check]
            for l, v in zip(check, true_rel):
                history[l][-1] = float(v)
            ok = true_rel < tol
            stalled = ~ok & (true_rel >= last[check])
            last[check] = true_rel
            converged[check[ok]], residual[check[ok]] = True, true_rel[ok]
            active[check[ok | stalled]] = False
            r[check[~ok]] = true[~ok]
        cont = np.flatnonzero(active)
        if cont.size:
            z[cont] = _apply_inverse(r[cont], inv, workers)
            rz_new = _dot(r[cont], z[cont])
            restarted = np.isin(cont, check[~ok]) if check.size else np.zeros(cont.size, bool)
            beta = np.where(restarted, 0.0, rz_new / np.where(rz[cont] > 0, rz[cont], 1.0))
            p[cont] = z[cont] + beta[:, None, None, None, None] * p[cont]
            rz[cont] = rz_new
    left = np.flatnonzero(~converged)
    if left.size:
        true = _project(b[left] - op.apply(x[left]))
        residual[left] = np.sqrt(_dot(true, true)) / bn[left]
    return x, iterations, residual, converged, history


def solve(C, variant="bbar", C_ref=None, tol=1e-10, maxit=500, workers=1):
    """The six load cases of the periodic problem of the stiffness volume C (n, n, n, 6, 6, Mandel, Pa) and the localization tensor A.

    `A[x, y, z, i, k]` is the element-mean stress (Mandel, Pa) for the Mandel unit strain k, `w` the (6, n, n, n, 3) periodic displacement,
    `iterations` and `residual` (the final ||b - K w|| / ||b||) per load case, `history` the relative residual of each iteration.
    `converged` is False when a load case did not reach `tol` in `maxit` iterations.
    """
    t0 = time.perf_counter()
    C = _volume(C)
    _variant(variant)
    n = C.shape[0]
    C_ref = _stiffness(C.mean((0, 1, 2)) if C_ref is None else C_ref)
    op = _Operator(C, variant)
    b, scale = op.rhs(_unit_strains())
    inv = _inverse(reference_symbol(C_ref, n, variant))
    w, iterations, residual, converged, history = _cg(op, inv, b, RHS_FLOOR * scale, tol, maxit, workers)
    total = np.eye(6) + np.moveaxis(op.mean_strain(w), 0, 3)
    A = np.matmul(C, total.swapaxes(-1, -2))
    return Solution(A=A, w=w, iterations=iterations, residual=residual, converged=bool(converged.all()), history=history,
                    seconds=time.perf_counter() - t0)
