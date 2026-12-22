"""Layers of the networks."""
import math

import torch.nn as nn


class SmoothLeaky(nn.Module):
    """a x + (1 - a) (softplus_b(x) - ln 2 / b): a smooth leaky unit with f(0) = 0. It tends to LeakyReLU(a) as b grows. The U-Net uses a = 0.2 and b = 3."""

    def __init__(self, a=0.2, b=3.0):
        super().__init__()
        self.a, self.b = float(a), float(b)

    def forward(self, x):
        return self.a * x + (1.0 - self.a) * (nn.functional.softplus(x, beta=self.b) - math.log(2.0) / self.b)

    def extra_repr(self):
        return f"a={self.a:g}, b={self.b:g}"
