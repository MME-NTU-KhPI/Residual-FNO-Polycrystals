"""The files of a run folder and the full state that a continuation needs.

`state.pt` holds the generators, the current and the best weights with their optimizer and plateau states, the step-0 weights, the counts, the rate, the weight of the gradient-norm rule, the trace and the
last validation windows of the losses. It is written through a temporary file and `os.replace`, so an interrupted write leaves the older state. `best.pt` is the checkpoint of the run.
"""
import copy
import os
from pathlib import Path

import numpy as np
import torch

from src.training import config as run_config
from src.training.schedule import MIN_LR

VERSION = 2



def get_rng(dev):
    """The three generators: NumPy, torch on the CPU, and torch on CUDA (None when the run is on the CPU)."""
    cuda = [t.clone() for t in torch.cuda.get_rng_state_all()] if dev.type == "cuda" else None
    return dict(numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=cuda)


def set_rng(rng, dev):
    """Sets the generators from `get_rng`. The CUDA state of the first saved device goes to the device of this run; a state saved on the CPU leaves the CUDA generator as it is."""
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if dev.type == "cuda" and rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"][min(dev.index or 0, len(rng["cuda"]) - 1)], dev)


def rewind(arm, opt, plateau, s):
    """Returns the model, the optimizer and the plateau rule to the best state and halves the base rate (the lower of the saved and the current one, to 1e-5 at least).
    A rewind to the step-0 state (the optimizer state is empty) restarts the warm-up of the rate from this step. Returns the base rate."""
    arm.load_state_dict(s.best_state)
    opt.load_state_dict(copy.deepcopy(s.best_opt))
    plateau.load_state_dict(copy.deepcopy(s.best_plateau))
    s.base = max(min(s.best_base, s.base) * 0.5, MIN_LR)
    if s.best_step == 0:
        s.t0 = s.step
    return s.base


def save_state(path, cfg, arm, opt, plateau, s, dev, secs):
    """Writes the state of the run at the step `s.step`."""
    state = dict(
        version=VERSION, step=s.step, config={k: v for k, v in vars(cfg).items() if k not in run_config.NOT_COMPARED}, rng=get_rng(dev),
        model=arm.state_dict(), opt=opt.state_dict(), plateau=plateau.state_dict(), base=s.base, t0=s.t0,
        best=dict(value=s.best, step=s.best_step, model=s.best_state, opt=s.best_opt, plateau=s.best_plateau, base=s.best_base, lam=s.best_lam),
        step0=dict(model=s.step0_state, val=s.val_init, residual=s.res_init),
        counts=dict(rewinds=s.rewinds, rewinds_skipped=s.rewinds_skipped, skipped=s.skipped, nonfinite=s.nonfinite, clipped=s.clipped, bad=s.bad),
        lam=s.lam, lowest_residual=s.lowest_res, start_scales=s.start_scales, secs=secs, trace=list(s.trace),
        windows=dict(losses=list(s.losses), mse=list(s.mse_log), energy=list(s.e_log)))
    if s.starts:
        state["starts"] = s.starts.state_dict()
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_state(path, cfg):
    """The state in `path`, after a check that the run and the state agree in every setting that the continuation needs to be the same run."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"resume: {path} does not exist")
    st = torch.load(path, map_location="cpu", weights_only=False)
    if st.get("version") != VERSION:
        raise SystemExit(f"resume: {path} is not a state of this code (version {st.get('version')})")
    for k, saved in st["config"].items():
        if saved != getattr(cfg, k):
            raise SystemExit(f"resume: the setting {k} differs: the state has {saved!r}, this run {getattr(cfg, k)!r}")
    if st["step"] >= cfg.steps:
        raise SystemExit(f"resume: the state is at step {st['step']} and this run has {cfg.steps} steps: nothing to run")
    return st


def restore(st, arm, opt, plateau, s, dev):
    """Puts the state `st` back into the model, the optimizer, the plateau rule and the run record `s`."""
    arm.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    plateau.load_state_dict(st["plateau"])
    set_rng(st["rng"], dev)
    b = st["best"]
    s.step, s.base, s.t0 = st["step"], st["base"], st["t0"]
    s.best, s.best_step, s.best_state = b["value"], b["step"], {k: t.to(dev) for k, t in b["model"].items()}
    s.best_opt, s.best_plateau, s.best_base, s.best_lam = b["opt"], b["plateau"], b["base"], b["lam"]
    s.step0_state = st["step0"]["model"]
    s.val_init, s.res_init = st["step0"]["val"], st["step0"]["residual"]
    for k, v in st["counts"].items():
        setattr(s, k, v)
    s.lam, s.lowest_res, s.start_scales, s.secs_before = st["lam"], st["lowest_residual"], st["start_scales"], st["secs"]
    s.trace = list(st["trace"])
    s.losses, s.mse_log, s.e_log = (list(st["windows"][k]) for k in ("losses", "mse", "energy"))
    if s.starts:
        s.starts.load_state_dict(st["starts"], dev)


def keep_aside(trace):
    """Moves the trace of an interrupted run to the first free `<trace>.interrupted-<n>` and returns that path."""
    n = 1
    while trace.with_name(f"{trace.name}.interrupted-{n}").exists():
        n += 1
    aside = trace.with_name(f"{trace.name}.interrupted-{n}")
    trace.replace(aside)
    return aside
