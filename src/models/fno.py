"""The Fourier neural operator of the architecture fno-1-pass, and the layers that the Fourier core of fno-4-step reuses.

`SpectralConv3d(cin, cout, modes)` is the spectral layer of Li et al. on a periodic volume: the real FFT over the three axes (norm "ortho"), a product with a weight matrix (cin, cout) at each kept
mode, and the inverse FFT. The kept modes are the lowest and the highest m1 frequencies of the first axis, the same m2 of the second axis (four corner blocks, each with its own weights `weights1`
to `weights4`) and the lowest m3 of the last, real-FFT axis. The layer refuses a volume with 2 m1 > n1, 2 m2 > n2 or 2 m3 > n3, where the corner blocks would overlap. Each weight is a real tensor
(cin, cout, m1, m2, m3, 2) holding the real and the imaginary part, so that `Module.to(torch.float64)` keeps both. The initial weight is 1 / (cin cout) times a uniform random number in [0, 1), as in the
original code. The plane k3 = 0 of the output spectrum is made Hermitian before the inverse transform, so that the layer is the real part of the full inverse DFT.

`Block(width, modes)` is the sum of a `SpectralConv3d` and a 1 x 1 x 1 convolution. `FNO3d(cin=21, cout=36, width, modes, layers=4, hidden=128)` is a 1 x 1 x 1 lift, `layers` blocks each followed by GELU,
and a projection of two 1 x 1 x 1 convolutions with GELU between them. It has no normalization and no padding, so it is equivariant to every periodic shift of its input.
`fno_macs` counts the multiply-adds of one pass on n^3 voxels (a complex multiply-add counts as `COMPLEX_MACS` = 4 real ones) and estimates the operations of the FFTs.
"""
import math

import torch
import torch.nn as nn

HIDDEN = 128
LAYERS = 4
COMPLEX_MACS = 4


class SpectralConv3d(nn.Module):
    def __init__(self, cin, cout, modes):
        super().__init__()
        modes = tuple(int(m) for m in modes)
        if len(modes) != 3 or min(modes) < 1:
            raise ValueError(f"the modes are three whole numbers of 1 or more; got {modes}")
        self.cin, self.cout, self.modes = int(cin), int(cout), modes
        scale = 1.0 / (self.cin * self.cout)
        shape = (self.cin, self.cout, *modes, 2)
        self.weights1 = nn.Parameter(scale * torch.rand(shape))
        self.weights2 = nn.Parameter(scale * torch.rand(shape))
        self.weights3 = nn.Parameter(scale * torch.rand(shape))
        self.weights4 = nn.Parameter(scale * torch.rand(shape))

    def forward(self, x):
        n1, n2, n3 = x.shape[-3:]
        m1, m2, m3 = self.modes
        if 2 * m1 > n1 or 2 * m2 > n2 or 2 * m3 > n3:
            raise ValueError(f"a volume of {n1} x {n2} x {n3} voxels is too small for the modes {self.modes}: it needs at least {2 * m1} x {2 * m2} x {2 * m3} voxels")
        xf = torch.fft.rfftn(x, dim=(-3, -2, -1), norm="ortho")
        out = xf.new_zeros(x.shape[0], self.cout, n1, n2, n3 // 2 + 1)
        low1, high1, low2, high2 = slice(0, m1), slice(n1 - m1, n1), slice(0, m2), slice(n2 - m2, n2)
        for w, s1, s2 in ((self.weights1, low1, low2), (self.weights2, high1, low2), (self.weights3, low1, high2), (self.weights4, high1, high2)):
            out[:, :, s1, s2, :m3] = torch.einsum("bixyz,ioxyz->boxyz", xf[:, :, s1, s2, :m3], torch.view_as_complex(w))
        plane = out[..., 0]
        out[..., 0] = 0.5 * (plane + plane.flip((-2, -1)).roll((1, 1), (-2, -1)).conj())
        return torch.fft.irfftn(out, s=(n1, n2, n3), dim=(-3, -2, -1), norm="ortho")


class Block(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.spectral = SpectralConv3d(width, width, modes)
        self.pointwise = nn.Conv3d(width, width, 1)

    def forward(self, v):
        return self.spectral(v) + self.pointwise(v)


class FNO3d(nn.Module):
    def __init__(self, cin=21, cout=36, width=20, modes=(8, 8, 5), layers=LAYERS, hidden=HIDDEN):
        super().__init__()
        if min(int(cin), int(cout), int(width), int(layers), int(hidden)) < 1:
            raise ValueError(f"cin, cout, width, layers and hidden are whole numbers of 1 or more; got {(cin, cout, width, layers, hidden)}")
        self.cin, self.cout, self.width, self.modes, self.layers, self.hidden = int(cin), int(cout), int(width), tuple(int(m) for m in modes), int(layers), int(hidden)
        self.lift = nn.Conv3d(self.cin, self.width, 1)
        self.blocks = nn.ModuleList([Block(self.width, self.modes) for _ in range(self.layers)])
        self.proj1 = nn.Conv3d(self.width, self.hidden, 1)
        self.proj2 = nn.Conv3d(self.hidden, self.cout, 1)
        self.act = nn.GELU()

    def forward(self, x):
        v = self.lift(x)
        for block in self.blocks:
            v = self.act(block(v))
        return self.proj2(self.act(self.proj1(v)))


def fno_macs(width, modes, layers=LAYERS, hidden=HIDDEN, cin=21, cout=36, n=32):
    """(multiply-adds, FFT operations) of one pass of FNO3d on one volume of n^3 voxels. The multiply-adds are those of the lift, the 1 x 1 x 1 convolutions of the blocks, the projection
    and the spectral products. The FFT estimate is 5 N log2 N real operations for a complex transform of N = n^3 points and half of it for a real transform, with one forward and one inverse
    transform of every channel in every block."""
    N = n ** 3
    spectral = layers * 4 * math.prod(modes) * width * width * COMPLEX_MACS
    macs = N * cin * width + layers * N * width * width + N * (width * hidden + hidden * cout) + spectral
    return macs, round(layers * width * 5 * N * math.log2(N))
