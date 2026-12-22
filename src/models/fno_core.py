"""The Fourier core: the network of one correction step of fno-4-step.

`FourierCore(cin=57, cout=18, width=32, modes=(8, 8, 8), layers=4)` is an input group of three periodic 3 x 3 x 3 convolutions (cin -> width -> width -> width), `layers` Fourier blocks v -> GELU(Block(v))
(the `Block` of `src/models/fno.py`), and an output group of three periodic 3 x 3 x 3 convolutions (width -> width -> width -> cout). GELU stands between the convolutions of each group and after
every block, and none after the last convolution of a group. A convolution has a bias and the default initial values of PyTorch. There is no normalization, so the network is equivariant to every periodic
shift of its input. `build_arm` of `src/models/kstep.py` sets the weights of the last convolution to zero, so that the untrained model gives A = C at every step.
`dropout=P` applies one `nn.Dropout3d(P)` after the activation of each Fourier block, never in the two groups; it has no weights, and in evaluation mode it does nothing.
`form(width)` describes the core (kernel, channels, activation, padding); it is stored in the statistics of a checkpoint, and `build_arm` builds the core from statistics that hold it only.
`spectral_macs` counts the multiply-adds of the spectral products of one pass, which the hooks of `count_macs` do not see.
"""
import math

import torch.nn as nn

from src.models import fno

KERNEL = 3
CIN, COUT = 57, 18


def form(width):
    return dict(kernel=KERNEL, input=[CIN, width, width, width], output=[width, width, width, COUT], activation="gelu", padding="circular")


def spectral_macs(width, modes, layers):
    return layers * 4 * math.prod(modes) * width * width * fno.COMPLEX_MACS


def conv(cin, cout):
    return nn.Conv3d(cin, cout, KERNEL, padding=KERNEL // 2, padding_mode="circular")


class FourierCore(nn.Module):
    def __init__(self, cin=CIN, cout=COUT, width=32, modes=(8, 8, 8), layers=fno.LAYERS, dropout=0.0):
        super().__init__()
        if min(int(cin), int(cout), int(width), int(layers)) < 1:
            raise ValueError(f"cin, cout, width and layers are whole numbers of 1 or more; got {(cin, cout, width, layers)}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout is a number from 0 up to, but not including, 1; got {dropout!r}")
        self.cin, self.cout, self.width, self.modes, self.layers = int(cin), int(cout), int(width), tuple(int(m) for m in modes), int(layers)
        cin, cout, width = self.cin, self.cout, self.width
        self.inp = nn.Sequential(conv(cin, width), nn.GELU(), conv(width, width), nn.GELU(), conv(width, width))
        self.blocks = nn.ModuleList([fno.Block(width, self.modes) for _ in range(self.layers)])
        self.out = nn.Sequential(conv(width, width), nn.GELU(), conv(width, width), nn.GELU(), conv(width, cout))
        self.act = nn.GELU()
        self.drop = nn.Dropout3d(dropout) if dropout else None

    def forward(self, x):
        v = self.inp(x)
        for block in self.blocks:
            v = self.act(block(v))
            if self.drop is not None:
                v = self.drop(v)
        return self.out(v)
