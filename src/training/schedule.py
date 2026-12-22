"""The learning-rate schedule and the stop rule of the trainer.

The rate in the optimizer is base x min(1, (t - t0) / warmup_steps) at the training step t. The plateau rule and the rewinds act on the base, never below `MIN_LR`.
"""
import math

MIN_LR = 1e-5
FAILED_BEST_STEP = 8000
FAILED_CLIP_FRACTION = 0.5


def applied_lr(base, t, t0, warmup):
    """The rate at the training step t = 1, 2, ...: base x min(1, (t - t0) / warmup); the base without a warm-up (warmup 0)."""
    return base * min(1.0, (t - t0) / warmup) if warmup else base


class Plateau:
    """The rule of `torch.optim.lr_scheduler.ReduceLROnPlateau` (mode min, factor 0.5, cooldown 0, min_lr 1e-5, eps 1e-8) acting on a base rate that is not the rate in the optimizer.
    `better(v, best)` is the rule of gain."""

    def __init__(self, better, patience, factor=0.5, min_lr=MIN_LR, eps=1e-8):
        self.better, self.patience, self.factor, self.min_lr, self.eps = better, patience, factor, min_lr, eps
        self.best, self.bad = math.inf, 0

    def step(self, v, base):
        if self.better(v, self.best):
            self.best, self.bad = v, 0
        else:
            self.bad += 1
        if self.bad > self.patience:
            new = max(base * self.factor, self.min_lr)
            if base - new > self.eps:
                base = new
            self.bad = 0
        return base

    def state_dict(self):
        return dict(best=self.best, bad=self.bad)

    def load_state_dict(self, d):
        self.best, self.bad = d["best"], d["bad"]


def stop_reason(cfg, s):
    """None, "patience" or "failed-stop" at a validation. The run stops when `s.bad` reaches `cfg.patience` at or after the minimum stop step: `min_stop_step`, or `failed_min_stop_step`
    while the best state is at step 8,000 or earlier and more than half of the steps so far were clipped (a stalled run). A stop below `min_stop_step` is "failed-stop"."""
    if cfg.patience is None:
        return None
    stalled = cfg.failed_min_stop_step and s.best_step <= FAILED_BEST_STEP and s.clipped > FAILED_CLIP_FRACTION * s.step
    if s.bad >= cfg.patience and s.step >= (cfg.failed_min_stop_step if stalled else cfg.min_stop_step):
        return "failed-stop" if s.step < cfg.min_stop_step else "patience"
    return None
