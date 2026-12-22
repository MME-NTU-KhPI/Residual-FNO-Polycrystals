"""The FFT-based solver in torch, for a batch of volumes at once on the CPU or a GPU, in float32 or float64.

It solves the same element equations K w = b as `fft_solver` (the fields are laid out as in `element_torch`) by conjugate gradients, with the
preconditioner of a homogeneous reference stiffness, which is diagonal in Fourier space:

    solver = FftSolver(torch.float32, "cuda")
    out = solver.solve(c21, k)    c21 (B, 21, n, n, n), the upper triangle of the Mandel stiffness in Pa, channels first
                                  out.A (B, 36, n, n, n) stress of load case l in channel 6 i + l, out.w (B, 18, n, n, n) displacement

`solve` runs exactly k iterations with no stopping test and no restart, and it makes no transfer between the host and the device. A volume with the same stiffness in every voxel has no load and gives NaN. The set-up is
inside every call: the element matrices, the right-hand side and, for each volume, the reference stiffness (the mean of its stiffness) with the
inverse of its symbol. The constants of the Fourier grid and the indices of the upper triangle are made once for a size and a device.
"""
from collections import namedtuple

import numpy as np
import torch

from src.solvers.fem import element_torch

Solution = namedtuple("Solution", "A w")
COMPLEX = {torch.float32: torch.complex64, torch.float64: torch.complex128}
_TRIU = {}


def triu_index(like):
    """(i, j): the indices of the upper triangle of a 6 x 6 matrix as long tensors on the device of the tensor `like`, made once for a device."""
    device = like.device
    if device not in _TRIU:
        _TRIU[device] = tuple(torch.as_tensor(a, device=device) for a in np.triu_indices(6))
    return _TRIU[device]


def c21_to_c6(c21):
    """(B, 21, n, n, n) channels first -> (B, n, n, n, 6, 6) symmetric, with the indices on the device of c21."""
    i, j = triu_index(c21)
    c = c21.permute(0, 2, 3, 4, 1)
    out = c.new_zeros(c.shape[:-1] + (6, 6))
    out[..., i, j] = c
    out[..., j, i] = c
    return out


def fourier_grid(n, device):
    """(n, n, n // 2 + 1, 8) complex128: exp(i q . o) for the 8 corners o of an element and q = 2 pi m / n, with m the integer frequencies of `rfftn`."""
    q = 2 * torch.pi * torch.fft.fftfreq(n, 1.0 / n, dtype=torch.float64) / n
    qz = 2 * torch.pi * torch.arange(n // 2 + 1, dtype=torch.float64) / n
    o = torch.tensor(element_torch.OFFSETS, dtype=torch.float64)
    phase = torch.exp(1j * (q[:, None, None, None] * o[:, 0] + q[None, :, None, None] * o[:, 1] + qz[None, None, :, None] * o[:, 2]))
    return phase.to(device)


def reference_symbol(el64, C_ref, grid):
    """(B, n, n, n // 2 + 1, 3, 3) complex128: the symbol of the periodic operator of the homogeneous stiffness C_ref (B, 6, 6) in float64; `el64` is an `Element` of float64."""
    B = C_ref.shape[0]
    k = el64.ke(C_ref.reshape(B, 1, 1, 1, 6, 6)).reshape(B, 8, 3, 8, 3).to(torch.complex128)
    return torch.einsum('xyza,Bacbd,xyzb->Bxyzcd', grid.conj(), k, grid)


def inverse_blocks(symbol):
    """The inverse of the 3 x 3 blocks of the symbol (B, n, n, n // 2 + 1, 3, 3) as adjugate over determinant. The block of the zero frequency (the translations) is the zero matrix."""
    S = symbol.clone()
    S[:, 0, 0, 0] = torch.eye(3, dtype=S.dtype, device=S.device)
    a, b, c = S[..., 0, 0], S[..., 0, 1], S[..., 0, 2]
    d, e, f = S[..., 1, 0], S[..., 1, 1], S[..., 1, 2]
    g, h, i = S[..., 2, 0], S[..., 2, 1], S[..., 2, 2]
    c11, c12, c13 = e * i - f * h, f * g - d * i, d * h - e * g
    c21, c22, c23 = c * h - b * i, a * i - c * g, b * g - a * h
    c31, c32, c33 = b * f - c * e, c * d - a * f, a * e - b * d
    det = a * c11 + b * c12 + c * c13
    inv = torch.stack([torch.stack([c11, c21, c31], -1), torch.stack([c12, c22, c32], -1), torch.stack([c13, c23, c33], -1)], -2) / det[..., None, None]
    inv[:, 0, 0, 0].zero_()
    return inv


def precondition(r, inv):
    """The preconditioner on r (B, 3, 6, n^3): a real transform, the product with the inverse symbol inv (B, 3, 3, n, n, n // 2 + 1) at every wave vector, and the inverse transform."""
    n, B = inv.shape[3], r.shape[0]
    rh = torch.fft.rfftn(r.reshape(B, 3, 6, n, n, n), dim=(-3, -2, -1))
    zh = torch.einsum('Bcdxyz,Bdlxyz->Bclxyz', inv, rh)
    return torch.fft.irfftn(zh, s=(n, n, n), dim=(-3, -2, -1)).reshape(B, 3, 6, -1)


def _dot(a, b):
    return (a * b).sum((1, 3))


def _cols(v):
    return v[:, None, :, None]


class FftSolver:
    def __init__(self, dtype, device="cpu"):
        if dtype not in COMPLEX:
            raise ValueError(f"dtype must be torch.float32 or torch.float64, got {dtype}")
        self.dtype, self.cdtype, self.device = dtype, COMPLEX[dtype], torch.device(device)
        self.el = element_torch.Element(dtype, self.device)
        self.el64 = self.el if dtype == torch.float64 else element_torch.Element(torch.float64, self.device)
        self._grids = {}

    def grid(self, n):
        """The constants of the Fourier grid of size n, made once."""
        if n not in self._grids:
            self._grids[n] = fourier_grid(n, self.device)
        return self._grids[n]

    def setup(self, c21):
        """(C6, element matrices, right-hand side, inverse symbol (B, 3, 3, n, n, n // 2 + 1) of the complex dtype of the solver) of the volumes c21."""
        shape = tuple(c21.shape)
        if len(shape) != 5 or shape[1] != 21 or not shape[2] == shape[3] == shape[4] or not c21.is_floating_point():
            raise ValueError(f"c21 must be a floating-point (B, 21, n, n, n) tensor, got {c21.dtype} {shape}")
        C6 = c21_to_c6(c21.to(self.dtype))
        ke, b = self.el.ke(C6), self.el.rhs(C6)
        C_ref = C6.mean(dim=(1, 2, 3), dtype=torch.float64)
        inv = inverse_blocks(reference_symbol(self.el64, C_ref, self.grid(shape[2]))).to(self.cdtype).permute(0, 4, 5, 1, 2, 3).contiguous()
        return C6, ke, b, inv

    def solve(self, c21, k):
        """The stress A (B, 36, n, n, n) and the displacement w (B, 18, n, n, n) of the volumes c21 after exactly k iterations, for the six load cases."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a whole number from 1, got {k!r}")
        with torch.no_grad():
            C6, ke, b, inv = self.setup(c21)
            x = self._iterate(ke, b, inv, k)
            return Solution(A=self.el.stress(C6, x), w=x)

    def _iterate(self, ke, b, inv, k):
        el, B, n = self.el, b.shape[0], b.shape[-1]
        shape = (B, 18, n, n, n)
        r = b.reshape(B, 3, 6, -1)
        x, r = torch.zeros_like(r), r.clone()
        z = precondition(r, inv)
        p, rz = z.clone(), _dot(r, z)
        for it in range(1, k + 1):
            Kp = el.apply(ke, p.reshape(shape)).reshape(B, 3, 6, -1)
            alpha = rz / _dot(p, Kp)
            x += _cols(alpha) * p
            if it == k:
                break
            r -= _cols(alpha) * Kp
            z = precondition(r, inv)
            rz_new = _dot(r, z)
            p = z + _cols(rz_new / rz) * p
            rz = rz_new
        return x.reshape(shape)
