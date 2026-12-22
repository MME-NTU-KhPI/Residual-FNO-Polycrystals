"""The architectures of the paper: the iterative model `KStep` with a U-Net or a Fourier core as its network, its variants without the force residual, and the one-pass Fourier neural operator.

`KStep` is the iteration of the paper. It starts from w_0 = 0 (or a given start state) and repeats, for k = 1, ..., K,
    w_k = w_(k-1) + (N(C, w_(k-1), r_(k-1)) with its spatial mean removed),    r_k = b - K(C) w_k,
with one network N, the same weights at every step, and no step index. C enters standardized (`datasets.train_stats`), w in voxel edges per unit strain, and r divided by the stiffness scale c0.
The force residual is normalized per volume and load case j: s_j is the RMS of r_j / c0 over the nodes and the three components, the network reads r_j / max(s_j, eps_j) with
eps_j = `LOAD_FLOOR` x RMS(b_j / c0), and its update is multiplied by s_j. So a step with r = 0 changes nothing, and a step with 10 r gives 10 times the update. The stress A_k is the B-bar
stress layer of w_k. `forward(c21, K)` returns every step and runs at any K, because the weights are shared; c21 is the raw stiffness (B, 21, n, n, n), and A has the shape (B, 36, n, n, n) in Pa.
`predict(c21, K)` returns {K: A}. With `residual=True`, the output also holds the residuals `r` of the steps and the nodal force `b`, (B, 18, n, n, n), and `rr[k]`, |r_k|^2 / |b|^2 per volume and load case, (B, 6).

The architectures (`TRAIN_K` gives the number of steps K of the training):
    unet-1-pass, unet-2-step, unet-4-step, unet-8-step   `KStep` with the same U-Net (four levels of 32, 64, 64 and 64 channels, 1,460,658 weights), trained at K = 1, 2, 4 and 8.
    fno-4-step                                           `KStep` with the Fourier core (`src/models/fno_core.py`) as its network, K = 4: the architecture of the final models.
    unet-4-step-no-residual, fno-4-step-no-residual      the 18 channels of the force residual are zero at every step, and the update is multiplied by the six constants `force_scale`
                                                         of the training volumes in place of s_j (`KStepNoResidual`). The residual r_k is still computed, for the energy loss.
    unet-4-step-residual-size-only, fno-4-step-residual-size-only
                                                         the 18 channels are zero, and the update is multiplied by s_j of the true residual (`KStepResidualSizeOnly`).
    fno-1-pass                                           `FNO`, the Fourier neural operator `FNO3d` of `src/models/fno.py` from the standardized C to the standardized A in one pass, K = 1.
The first convolution of a network without the residual input keeps the weights that read the zero channels at their initial values. The last layer of `UNet` and of the core starts at zero,
so that an untrained model gives w = 0 and A = C. The size of a Fourier network is `stats['fno']`, and the form of the core is `stats['fno_core']`.
`dropout=P` puts one `nn.Dropout3d(P)` after the second activation of each of the seven blocks of `UNet`, or after each Fourier block of the core.
"""
import torch
import torch.nn as nn

from src.models import fno_core
from src.models.fno import FNO3d
from src.models.layers import SmoothLeaky
from src.solvers.fem import element_torch

NO_RESIDUAL = "unet-4-step-no-residual"
RESIDUAL_SIZE_ONLY = "unet-4-step-residual-size-only"
FNO_1_PASS = "fno-1-pass"
FNO_4_STEP = "fno-4-step"
FNO_RESIDUAL_SIZE_ONLY = "fno-4-step-residual-size-only"
FNO_NO_RESIDUAL = "fno-4-step-no-residual"
TRAIN_K = {"unet-1-pass": 1, "unet-4-step": 4, "unet-2-step": 2, "unet-8-step": 8, NO_RESIDUAL: 4, RESIDUAL_SIZE_ONLY: 4, FNO_1_PASS: 1, FNO_4_STEP: 4, FNO_RESIDUAL_SIZE_ONLY: 4,
           FNO_NO_RESIDUAL: 4}
FNO_STEP_ARMS = (FNO_4_STEP, FNO_RESIDUAL_SIZE_ONLY, FNO_NO_RESIDUAL)
FNO_ARMS = (FNO_1_PASS, *FNO_STEP_ARMS)
ARMS = tuple(TRAIN_K)
BASE_WIDTHS = (32, 64, 64, 64)
LOAD_FLOOR = 1e-8


def _conv(cin, cout):
    return nn.Conv3d(cin, cout, 3, padding=1, padding_mode="circular")


def _block(cin, cout, dropout=0.0):
    return nn.Sequential(_conv(cin, cout), SmoothLeaky(0.2, 3.0), _conv(cout, cout), SmoothLeaky(0.2, 3.0), *([nn.Dropout3d(dropout)] if dropout else []))


class UNet(nn.Module):
    def __init__(self, widths=BASE_WIDTHS, cin=57, cout=18, dropout=0.0):
        super().__init__()
        self.widths = tuple(widths)
        w = self.widths
        self.enc = nn.ModuleList([_block(cin if i == 0 else w[i - 1], w[i], dropout) for i in range(len(w))])
        self.dec = nn.ModuleList([_block(w[i + 1] + w[i], w[i], dropout) for i in range(len(w) - 1)])
        self.pool = nn.AvgPool3d(2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.out = nn.Conv3d(w[0], cout, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x if i == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()
        for blk in reversed(self.dec):
            x = blk(torch.cat([self.up(x), skips.pop()], 1))
        return self.out(x)


def load_rms(x):
    """The RMS over the three components and the nodes of every load case of a field (B, 18, n, n, n), channel 6 c + l: (B, 6)."""
    return x.reshape(x.shape[0], 3, 6, -1).pow(2).mean((1, 3)).sqrt()


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_macs(model, shape):
    """The multiply-adds of the convolutions of one forward pass on an input of `shape` (bias terms and activations not counted)."""
    total = [0]

    def hook(m, inp, out):
        total[0] += out.numel() // out.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2]

    hooks = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.Conv3d)]
    try:
        with torch.no_grad():
            model(torch.zeros(shape, dtype=next(model.parameters()).dtype))
    finally:
        for h in hooks:
            h.remove()
    return total[0] * shape[0]


def core_macs(net, stats, n):
    """The multiply-adds of one pass of the Fourier core `net` on one volume of n^3 voxels: the hooks of `count_macs` on its convolutions plus the spectral products by formula."""
    cfg = stats["fno"]
    return count_macs(net, (1, 57, n, n, n)) + fno_core.spectral_macs(cfg["width"], cfg["modes"], cfg["layers"])


class _Standardized(nn.Module):
    """The buffers of every architecture: the standardization of C and of A (`datasets.train_stats`) and the stiffness scale c0."""

    def __init__(self, stats):
        super().__init__()
        for k in ("xm", "xs", "ym", "ys"):
            self.register_buffer(k, stats[k].detach().clone().float())
        self.c0 = float(stats["c0"])

    def predict(self, C, K):
        """{k: A} for the steps k in `K` (a number or a list): A (B, 36, n, n, n) in Pa, from the raw stiffness C (B, 21, n, n, n)."""
        Ks = sorted(set(int(k) for k in (K if hasattr(K, "__iter__") else [K])))
        out = self.forward(C, Ks[-1], A_at=Ks)
        return dict(zip(out["ks"], out["A"]))


def _fno_config(name, stats):
    cfg = stats.get("fno")
    if not isinstance(cfg, dict) or set(cfg) != {"width", "modes", "layers", "hidden"}:
        raise ValueError(f"the architecture {name} needs stats['fno'], a dict with the keys width, modes, layers and hidden; got {cfg!r}")
    return cfg


class FNO(_Standardized):
    """fno-1-pass: a Fourier neural operator, one pass, no steps."""

    def __init__(self, stats):
        super().__init__(stats)
        cfg = _fno_config(FNO_1_PASS, stats)
        self.net = FNO3d(21, 36, cfg["width"], cfg["modes"], cfg["layers"], cfg["hidden"])
        self.train_K = TRAIN_K[FNO_1_PASS]

    def forward(self, c21, K=1, w0=None, residual=False, A_at=None):
        if K != 1 or w0 is not None or residual:
            raise ValueError("the Fourier neural operator takes one pass: K = 1, no start state, no residual")
        return dict(w=[], A=[self.net((c21 - self.xm) / self.xs) * self.ys + self.ym], ks=[1])


class KStep(_Standardized):
    def __init__(self, net, stats, train_K):
        super().__init__(stats)
        self.net, self.train_K = net, train_K
        self._elements = {}

    def element(self, like):
        """The `Element` in the dtype and on the device of the tensor `like`."""
        key = (like.dtype, like.device)
        if key not in self._elements:
            self._elements[key] = element_torch.Element(like.dtype, like.device)
        return self._elements[key]

    def update(self, xin, w, r, floor=None):
        """The correction of the network at (standardized C, w, r / c0), with its spatial mean removed: (B, 18, n, n, n). `floor` is eps_j, (B, 6)."""
        s = load_rms(r)
        den = (s if floor is None else torch.maximum(s, floor)).clamp_min(torch.finfo(r.dtype).tiny)
        per_load = lambda v: v.reshape(-1, 1, 6, 1, 1, 1)  # noqa: E731
        shape = (r.shape[0], 3, 6) + r.shape[2:]
        upd = self.net(torch.cat([xin, w, (r.reshape(shape) / per_load(den)).reshape(r.shape)], 1))
        upd = (upd.reshape(shape) * per_load(s)).reshape(upd.shape)
        return upd - upd.mean((2, 3, 4), keepdim=True)

    def forward(self, c21, K=None, w0=None, residual=False, A_at=None):
        K = self.train_K if K is None else int(K)
        el = self.element(c21)
        n = c21.shape[-1]
        C6 = element_torch.c21_to_c6(c21)
        ke, b = el.ke(C6), el.rhs(C6)
        xin = (c21 - self.xm) / self.xs
        w = torch.zeros_like(b) if w0 is None else w0
        r = b if w0 is None else el.residual_u(ke, b, el.gather(w0), n)
        floor = LOAD_FLOOR * load_rms(b / self.c0)
        bn = (b.reshape(b.shape[0], 3, 6, -1) ** 2).sum((1, 3)) if residual else None
        ws, As, ks, rr, rs = [], [], [], [], []
        for k in range(1, K + 1):
            w = w + self.update(xin, w, r / self.c0, floor)
            ws.append(w)
            last = k == K
            want_A = A_at is None or k in A_at
            u = el.gather(w) if (not last or want_A or residual) else None
            if want_A:
                As.append(el.stress_u(C6, u, n))
                ks.append(k)
            if not last or residual:
                r = el.residual_u(ke, b, u, n)
                if residual:
                    rs.append(r)
                    rr.append((r.reshape(b.shape[0], 3, 6, -1) ** 2).sum((1, 3)) / bn)
        out = dict(w=ws, A=As, ks=ks)
        if residual:
            out.update(r=rs, rr=rr, b=b)
        return out


class KStepNoResidual(KStep):
    """The residual channels are zero, and the correction is scaled by the constants `force_scale` of the training volumes."""

    def __init__(self, net, stats, train_K):
        super().__init__(net, stats, train_K)
        scale = torch.as_tensor(stats.get("force_scale", float("nan"))).detach().clone().double().reshape(-1)
        if tuple(scale.shape) != (6,) or not bool((torch.isfinite(scale) & (scale > 0)).all()):
            raise ValueError(f"this architecture needs stats['force_scale'], the 6 constants of `force_scale` (finite and positive); got {stats.get('force_scale')!r}")
        self.register_buffer("force_scale", scale.float())

    def update(self, xin, w, r, floor=None):
        upd = self.net(torch.cat([xin, w, torch.zeros_like(r)], 1))
        upd = (upd.reshape(r.shape[0], 3, 6, *r.shape[2:]) * self.force_scale.to(upd.dtype).reshape(1, 1, 6, 1, 1, 1)).reshape(upd.shape)
        return upd - upd.mean((2, 3, 4), keepdim=True)


class KStepResidualSizeOnly(KStep):
    """The residual channels are zero, and the correction is scaled by the size of the current residual, as in `KStep`."""

    def update(self, xin, w, r, floor=None):
        upd = self.net(torch.cat([xin, w, torch.zeros_like(r)], 1))
        upd = (upd.reshape(r.shape[0], 3, 6, *r.shape[2:]) * load_rms(r).reshape(-1, 1, 6, 1, 1, 1)).reshape(upd.shape)
        return upd - upd.mean((2, 3, 4), keepdim=True)


def force_scale(c21, c0, batch=4):
    """The (6,) float64 constants of the architectures without the residual input, (s_n, s_n, s_n, s_s, s_s, s_s): the mean over the volumes c21 (V, 21, n, n, n) and the three normal loads,
    and over the three shear loads, of the RMS of b / c0 with b the nodal force of the six unit strains in float64. It comes from the stiffness alone."""
    el = element_torch.Element(torch.float64, "cpu")
    x = torch.as_tensor(c21)
    rms = torch.cat([load_rms(el.rhs(element_torch.c21_to_c6(x[i:i + batch].double())) / c0) for i in range(0, x.shape[0], batch)])
    scale = rms.reshape(-1, 2, 3).mean((0, 2)).repeat_interleave(3)
    if not bool((torch.isfinite(scale) & (scale > 0)).all()):
        raise ValueError(f"force_scale: the constants {scale.tolist()} are not finite and positive")
    return scale


def build_arm(name, stats, dropout=0.0):
    """The model `name` of `ARMS`, with the standardization and the sizes in `stats`; `dropout` is the chance of its channel dropout."""
    if name in FNO_ARMS:
        if dropout and name == FNO_1_PASS:
            raise ValueError(f"{name} takes no dropout")
        if name == FNO_1_PASS:
            return FNO(stats)
        cfg = _fno_config(name, stats)
        form = fno_core.form(cfg["width"])
        if stats.get("fno_core") != form:
            raise ValueError(f"{name} needs stats['fno_core'], the form of the Fourier core {form}; got {stats.get('fno_core')!r}")
        net = fno_core.FourierCore(width=cfg["width"], modes=cfg["modes"], layers=cfg["layers"], dropout=dropout)
        nn.init.zeros_(net.out[-1].weight)
        nn.init.zeros_(net.out[-1].bias)
        return {FNO_NO_RESIDUAL: KStepNoResidual, FNO_RESIDUAL_SIZE_ONLY: KStepResidualSizeOnly}.get(name, KStep)(net, stats, TRAIN_K[name])
    if name not in TRAIN_K:
        raise ValueError(f"architecture {name!r} is not one of {ARMS}")
    net = UNet(BASE_WIDTHS, dropout=dropout)
    return (KStepNoResidual if name == NO_RESIDUAL else KStepResidualSizeOnly if name == RESIDUAL_SIZE_ONLY else KStep)(net, stats, TRAIN_K[name])
