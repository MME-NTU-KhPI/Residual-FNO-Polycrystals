"""The SOLID185 B-bar element in torch: the residual r = b - K(C) w and the stress layer, on periodic grids.

It is the same discrete problem as `src.solvers.fem.fft_solver`; only the layout differs. The fields are batched and channels first, so that a network can read them:

    w, b, r   (B, 18, n, n, n), channel 6 c + l = displacement component c of load case l, the periodic part per unit Mandel strain l; node (i, j, k) is the lowest corner of voxel [i, j, k].
    A         (B, 36, n, n, n), channel 6 i + l = element-mean stress component i (Mandel, Pa) of load case l, the layout of the ground truth.
    C6        (B, n, n, n, 6, 6), the Mandel stiffness (Pa); `c21_to_c6` builds it from the 21 upper-triangle channels (B, 21, n, n, n).

`Element(dtype, device)` holds the constants of the B-bar element. `ke(C6)` is the element stiffness of every voxel, (B, n^3, 24, 24); `gather(w)` the 8 corner displacements of every voxel and
load case, (B, n^3, 6, 24); `apply(ke, w)` is K w, the element forces summed over the periodic wrap; `rhs(C6)` is b, minus the assembled force of the six unit strains, with zero mean;
`residual(ke, b, w)` is b - K w with its mean removed; `stress(C6, w)` is the B-bar stress layer A = C (I + mean strain of w over the 8 Gauss points). The `_u` forms (`apply_u`, `residual_u`,
`stress_u`) take the gathered displacements, so that one gather serves the stress of step k and the residual of step k + 1. C is symmetrized in `ke`.
"""
import numpy as np
import torch
import torch.nn.functional as Fn

from src.data import microstructure as ms
from src.solvers.fem import solid185 as fe
from src.solvers.operators import c21_to_c6 as _c21_to_c6

VARIANT = "bbar"
OFFSETS = [tuple(int(v) for v in o) for o in fe.NODE_OFFSETS]
F = ms.MANDEL_F


def c21_to_c6(c21):
    """(B, 21, n, n, n) channels first -> (B, n, n, n, 6, 6) symmetric."""
    return _c21_to_c6(c21.permute(0, 2, 3, 4, 1))


def a36_to_nnn66(A36):
    """(B, 36, n, n, n) -> (B, n, n, n, 6, 6) with [i, l] = stress i of load l."""
    B, n = A36.shape[0], A36.shape[2]
    return A36.permute(0, 2, 3, 4, 1).reshape(B, n, n, n, 6, 6)


def nnn66_to_a36(A66):
    return A66.reshape(A66.shape[:4] + (36,)).permute(0, 4, 1, 2, 3)


class Element:
    def __init__(self, dtype=torch.float64, device="cpu"):
        self.dtype, self.device = dtype, device
        B = fe.strain_matrix(VARIANT)
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)  # noqa: E731
        self.T = t(np.einsum('gia,gjb->ijab', B, B) / 8.0).reshape(36, 576)
        self.Bmean = t(B.mean(0))
        self.Bmean_mandel_t = t((B.mean(0) / F[:, None]).T)
        self.FF = t(np.outer(F, F))
        self.Fv = t(F)

    def gather(self, w):
        """(B, 18, n, n, n) -> (B, n^3, 6, 24), contiguous: the 8 corner displacements of every voxel for every load case."""
        B, n = w.shape[0], w.shape[2]
        wp = Fn.pad(w, (0, 1, 0, 1, 0, 1), mode="circular")
        s = torch.stack([wp[:, :, ox:ox + n, oy:oy + n, oz:oz + n] for ox, oy, oz in OFFSETS], 1)
        return s.reshape(B, 8, 3, 6, n ** 3).permute(0, 4, 3, 1, 2).reshape(B, n ** 3, 6, 24).contiguous()

    def _scatter(self, f, n):
        """(B, n^3, 6, 24) element forces -> (B, 18, n, n, n) summed onto the periodic nodes."""
        B = f.shape[0]
        f = f.reshape(B, n, n, n, 6, 8, 3).permute(5, 0, 6, 4, 1, 2, 3)
        out = sum(torch.roll(f[a], (ox, oy, oz), (-3, -2, -1)) for a, (ox, oy, oz) in enumerate(OFFSETS))
        return out.reshape(B, 18, n, n, n)

    @staticmethod
    def _center(x):
        return x - x.mean((2, 3, 4), keepdim=True)

    def ke(self, C6):
        """(B, n, n, n, 6, 6) Mandel stiffness -> (B, n^3, 24, 24) element stiffness of every voxel (C is symmetrized, so ke is symmetric)."""
        C6 = C6.to(self.dtype)
        C6 = 0.5 * (C6 + C6.transpose(-1, -2))
        CV = (C6 / self.FF).reshape(C6.shape[:4] + (36,))
        return (CV @ self.T).reshape(C6.shape[0], -1, 24, 24)

    def apply_u(self, ke, u, n):
        """K w from the gathered corner displacements u of w, (B, 18, n, n, n): the element forces u ke (ke symmetric), summed onto the nodes."""
        return self._scatter(torch.matmul(u, ke), n)

    def apply(self, ke, w):
        """K w, (B, 18, n, n, n)."""
        return self.apply_u(ke, self.gather(w), w.shape[2])

    def rhs(self, C6):
        """b, (B, 18, n, n, n): minus the assembled force Bmean^T C_e E of the six Mandel unit strains, zero mean."""
        C6 = C6.to(self.dtype)
        B, n = C6.shape[0], C6.shape[1]
        CV = (C6 / self.FF).reshape(B, n ** 3, 6, 6)
        sig = (CV * self.Fv).transpose(-1, -2)
        return self._center(-self._scatter(sig @ self.Bmean, n))

    def residual_u(self, ke, b, u, n):
        return self._center(b - self.apply_u(ke, u, n))

    def residual(self, ke, b, w):
        """b - K w with the mean removed, (B, 18, n, n, n)."""
        return self.residual_u(ke, b, self.gather(w), w.shape[2])

    def stress_u(self, C6, u, n):
        """The B-bar stress layer from the gathered corner displacements: A = C (I + mean strain of w), (B, 36, n, n, n)."""
        C6 = C6.to(self.dtype)
        B = C6.shape[0]
        eps = u @ self.Bmean_mandel_t
        A = C6.reshape(B, n ** 3, 6, 6)
        A = A + (A[:, :, :, None, :] * eps[:, :, None, :, :]).sum(-1)
        return nnn66_to_a36(A.reshape(B, n, n, n, 6, 6))

    def stress(self, C6, w):
        return self.stress_u(C6, self.gather(w), w.shape[2])
