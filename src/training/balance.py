"""Gradient-norm balancing of the weight of L_E against D, the MSE of the standardized A.

At a measurement lam_hat = ||grad D|| / ||grad L_E|| over the parameters of the network. The weight lambda is the moving average of lam_hat (Wang et al. 2023), limited by a cap when one is
given, and a linear warm-up scales it from 0 to its value over the first steps. The functions are pure. The trainer
`src/training/kstep.py` calls `grad_norm`, `gradnorm_update` and `warmup` for the loss labels-energy-adaptive (D + w(t) lambda L_E) and `warmup` for the loss
labels-energy-fixed.
"""

import torch


def grad_norm(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.linalg.vector_norm(torch.cat([t.flatten() for t in g if t is not None]))


def gradnorm_update(lam, mse, r2, params, alpha=0.9, cap=None):
    """The moving-average weight after one measurement; the first measurement is taken as is."""
    lam_hat = (grad_norm(mse, params) / grad_norm(r2, params).clamp_min(1e-30)).item()
    lam = lam_hat if lam is None else alpha * lam + (1 - alpha) * lam_hat
    return min(lam, cap) if cap is not None else lam


def warmup(lam, step, steps):
    return lam * (min(1.0, step / steps) if steps else 1.0)
