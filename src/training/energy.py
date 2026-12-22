"""The energy loss of the losses energy-only, labels-energy-adaptive and labels-energy-fixed: the discrete SOLID185 B-bar energy of the iterative model, its Voigt-Reuss scale, the loader that reads
no ground truth, the validation value and the rules that read it.

For volume v and Mandel load j, Pi_vj(w) = 1/2 w_j.K w_j - b_j.w_j = -1/2 w_j.(b_j + r_j) with r_j = b_j - K w_j, in Pa times the voxel volume. Its gradient is -r_j, so the training step needs the
residuals r_k of every step k = 1 to K, which `KStep.forward(..., residual=True)` returns in the key `r`. The scaled energy is Pn = Pi / S with S_vj = 1/2 n^3 (<C>_jj - (<C^-1>^-1)_jj),
from the voxel stiffness alone (no FFT, no ground truth). Fields are (B, 18, n, n, n) with channel 6 c + l = component c of load l, as in `element_torch`.

`load_c` reads the datasets `voxels` and `C_grain` and nothing else, and `stats_from_c` takes xm, xs and c0 from C and gives `ym` and `ys` the constants 0 and 1, because the model registers
the four buffers and `KStep.forward` never reads the last two. `val_E` evaluates the energy of w_K in float64 and computes no stress layer.
"""
import math
from pathlib import Path

import h5py
import numpy as np
import torch

from src.data import datasets
from src.data.microstructure import upper_triangle
from src.solvers.fem import element_torch

THR_PLATEAU = 5.2e-6
THR_BEST = 1.8e-5
GUARD_FACTOR = 3.0
VAL_DTYPE = torch.float64
_ELEMENTS = {}


def scale_S(C6):
    """The (B, 6) float64 scale S_vj = 1/2 n^3 (<C>_jj - (<C^-1>^-1)_jj) per volume and Mandel load, from C6 (B, n, n, n, 6, 6) in Pa (or one volume); no FFT."""
    C = torch.as_tensor(C6).to(torch.float64)
    if C.dim() == 5:
        C = C[None]
    n = C.shape[1]
    voigt = C.mean((1, 2, 3))
    reuss = torch.linalg.inv(torch.linalg.inv(C).mean((1, 2, 3)))
    return 0.5 * n ** 3 * (torch.diagonal(voigt, dim1=-2, dim2=-1) - torch.diagonal(reuss, dim1=-2, dim2=-1))


def step_energies(out, b):
    """(K, B, 6) float64: Pi_vj(w_k) = -1/2 sum over the nodes and components of w_k (b + r_k), k = 1 to K, from the output of `KStep.forward(..., residual=True)`."""
    f64 = torch.float64
    b = b.to(f64)
    B = b.shape[0]
    return torch.stack([-0.5 * (w.to(f64) * (b + r.to(f64))).reshape(B, 3, 6, -1).sum((1, 3)) for w, r in zip(out["w"], out["r"])])


def loss_E(Pi, S):
    """The 0-d float64 mean over the steps, the volumes and the 6 loads of Pi / S; S (B, 6) float64 is data and carries no gradient."""
    if S.shape != Pi.shape[1:]:
        raise ValueError(f"S has shape {tuple(S.shape)} and Pi has shape {tuple(Pi.shape)}: S must be (B, 6) for Pi (K, B, 6)")
    return (Pi / S.detach().to(device=Pi.device, dtype=Pi.dtype)[None]).mean()


def element64(device="cpu"):
    """The `Element` in the validation dtype (float64), one for each device."""
    key = (VAL_DTYPE, torch.device(device))
    if key not in _ELEMENTS:
        _ELEMENTS[key] = element_torch.Element(VAL_DTYPE, device)
    return _ELEMENTS[key]


def _energy_residual(el, c21, w):
    """(Pi, |b - K w| / |b|), both (B, 6) in the dtype of `el`, for the stiffness c21 (B, 21, n, n, n) and the field w."""
    C = element_torch.c21_to_c6(c21.to(el.dtype))
    ke, b = el.ke(C), el.rhs(C)
    w = w.to(el.dtype)
    Kw = el.apply(ke, w)
    B = w.shape[0]

    def red(x):
        return x.reshape(B, 3, 6, -1).sum((1, 3))

    r = b - Kw
    r = r - r.mean((2, 3, 4), keepdim=True)
    return 0.5 * red(w * Kw) - red(b * w), (red(r * r) / red(b * b)).sqrt()


@torch.no_grad()
def val_E(arm, data_val, K, batch=4):
    """dict(V_E, residual) on `data_val` = `load_c(...)` (keys c21, S). The model gives w_K without a stress layer, and its energy is evaluated in float64.
    V_E is the mean over the volumes and the 6 loads of Pi / S, and residual the mean of the ratios |b - K w_K| / |b|."""
    c21 = data_val["c21"]
    S = data_val["S"].to(c21.device)
    el = element64(c21.device)
    was_training = arm.training
    arm.eval()
    pn, res = [], []
    try:
        for i in range(0, c21.shape[0], batch):
            x = c21[i:i + batch]
            Pi, ratio = _energy_residual(el, x, arm(x, K=K, A_at=[])["w"][-1])
            pn.append((Pi / S[i:i + batch].to(Pi.dtype)).double().cpu())
            res.append(ratio.double().cpu())
    finally:
        arm.train(was_training)
    pn, res = torch.cat(pn).numpy(), torch.cat(res).numpy()
    return dict(V_E=np.float64(pn.mean()), residual=np.float64(res.mean()))


def read_c6(seed, root):
    """The Mandel stiffness (n, n, n, 6, 6) float64 of the voxels of one volume. It reads the datasets `voxels` and `C_grain` only."""
    with h5py.File(Path(root) / f"sve_{int(seed)}.hdf5", "r") as f:
        voxels = f["voxels"][...]
        grains = f["C_grain"][...]
    return grains[voxels].astype(np.float64)


def load_c(seeds, root):
    """dict(seeds, c21, S): c21 (V, 21, n, n, n) float32, channels first, and S (V, 6) float64 from the float64 stiffness, finite and positive. It never reads `A`."""
    seeds = [int(s) for s in seeds]
    S = torch.empty(len(seeds), 6, dtype=torch.float64)
    c21 = None
    for i, s in enumerate(seeds):
        C6 = read_c6(s, root)
        if c21 is None:
            c21 = torch.empty((len(seeds), 21) + C6.shape[:3], dtype=torch.float32)
        c21[i] = torch.from_numpy(upper_triangle(C6).astype(np.float32).transpose(3, 0, 1, 2).copy())
        S[i] = scale_S(C6)[0]
    if not bool((torch.isfinite(S) & (S > 0)).all()):
        raise ValueError("the scale S is not finite and positive")
    return dict(seeds=seeds, c21=c21, S=S)


def stats_from_c(c21):
    """dict(xm, xs, ym, ys, c0) from the (V, 21, n, n, n) float32 stiffness of the training volumes: xm, xs and c0 as `datasets.train_stats`, and ym = 0 and ys = 1."""
    xm, xs, c0 = datasets.stiffness_stats(torch.as_tensor(c21).detach().cpu())
    return dict(xm=xm, xs=xs, ym=torch.zeros(1, 36, 1, 1, 1), ys=torch.ones(1, 36, 1, 1, 1), c0=c0)


def better(v, best, thr):
    """True when v < best - thr |best|, the relative test that is right for a negative criterion. Any finite v beats best = +inf, and a non-finite v beats nothing."""
    v, best = float(v), float(best)
    if not math.isfinite(v):
        return False
    if best == math.inf:
        return True
    return bool(math.isfinite(best) and v < best - thr * abs(best))


def e_guard(V_E, residual, lowest_residual):
    """(fire, cause) of the guard of energy-only: it fires with the cause "energy" if V_E is not finite or is above 0, and with the cause "residual" if the residual is not finite or is above
    3 times the lowest residual of the validations so far. A steady negative V_E never fires."""
    V_E, residual, lowest = float(V_E), float(residual), float(lowest_residual)
    if not math.isfinite(V_E) or V_E > 0.0:
        return True, "energy"
    if not math.isfinite(residual) or residual > GUARD_FACTOR * lowest:
        return True, "residual"
    return False, ""


def load_perm(oct_u, g):
    """The (6,) long permutation of the six loads under the cube operation g: S of the acted-on volume is S[..., load_perm(oct_u, g)]. `oct_u` is `Octahedral(head="ustar")`."""
    M21 = oct_u.ops[g][2].double()
    i, j = np.triu_indices(6)
    diag = [k for k in range(21) if i[k] == j[k]]
    perm = []
    for k in diag:
        hit = (M21[k].abs() > 1e-9).nonzero().flatten().tolist()
        if len(hit) != 1 or hit[0] not in diag:
            raise ValueError(f"row {k} of M21 of operation {g} is not a signed permutation of the diagonal channels")
        perm.append(diag.index(hit[0]))
    return torch.tensor(perm)
