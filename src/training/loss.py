"""The terms of the training loss.

D is the mean over the steps of the MSE of the standardized A against the ground truth, L_E the energy loss of `energy.py`. The loss is D, L_E, or D + w(t) lambda L_E with the
weight lambda of the gradient-norm rule (`balance.py`) or fixed, and w(t) the linear warm-up. With `final_weight` alpha the K steps weigh (1 - alpha) / K, and the last one (1 - alpha) / K + alpha.
"""
import torch.nn.functional as Fn

from src.training import energy


def step_weights(K, final_weight):
    """The weights of the steps k = 1 to K: (1 - final_weight) / K, and for the step K also final_weight; they sum to 1."""
    w = [(1.0 - final_weight) / K] * K
    w[-1] += final_weight
    return w


def data_term(A_steps, target, ym, ys, weights=None):
    """D: the MSE of the standardized stress of each step against the standardized ground truth `target`, averaged over the steps (or weighted)."""
    if weights is None:
        return sum(Fn.mse_loss((p - ym) / ys, target) for p in A_steps) / len(A_steps)
    return sum(w * Fn.mse_loss((p - ym) / ys, target) for w, p in zip(weights, A_steps, strict=True))


def energy_term(out, S, weights=None):
    """L_E of a forward with `residual=True`; S is (B, 6), the scale of the energy."""
    Pi = energy.step_energies(out, out["b"])
    if weights is None:
        return energy.loss_E(Pi, S)
    return sum(w * energy.loss_E(p[None], S) for w, p in zip(weights, Pi, strict=True))
