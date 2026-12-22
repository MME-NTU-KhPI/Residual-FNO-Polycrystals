"""The settings of one training run: the keys of a configuration file, their defaults and their checks.

`resolve(cfg)` takes a dict, fills the defaults, casts every value to the type of its default and raises ValueError for an unknown key or a combination that makes no sense. The run name defaults to
`<material>-<architecture>-<loss>-s<seed>`. The recipe constants that no configuration of the paper changes are module constants of the training package, not keys.
"""
import math
from types import SimpleNamespace

from src import settings
from src.data import datasets
from src.models import kstep as models

LOSSES = ("labels-only", "energy-only", "labels-energy-adaptive", "labels-energy-fixed")
MATERIALS = ("copper", "zener-8")
ARCHITECTURES = tuple(models.TRAIN_K)
DEFAULTS = dict(
    architecture="unet-4-step", loss=None, data_set=datasets.DEFAULT, material="copper", seed=0, steps=None, name=None, device="auto", out="{OUTPUTS}/runs",
    batch=8, peak=1.25e-4, warmup_steps=1000, val_every=100, val_batch=4, max_rewinds=20,
    patience=None, min_stop_step=0, failed_min_stop_step=0,
    lambda_f=None, final_weight=0.0, weight_decay=0.0, dropout=0.0, start_states=False, balance_warmup=1000, balance_every=100,
    fno_width=None, fno_modes=None, state_every=2000, resume=False,
)
CASTS = dict(loss=str, name=str, patience=int, lambda_f=float, steps=int, fno_width=int, fno_modes=int)
FNO_WIDTH, FNO_MODES = 32, 8
NOT_COMPARED = ("steps", "patience", "min_stop_step", "failed_min_stop_step", "state_every", "device", "out", "resume")


def _cast(key, value):
    if value is None:
        return None
    kind = CASTS.get(key, type(DEFAULTS[key]))
    if kind is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{key} is true or false, not {value!r}")
        return value
    try:
        return kind(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key}: {value!r} is not a {kind.__name__}") from None


def _positive(cfg, key):
    if not (math.isfinite(cfg[key]) and cfg[key] > 0):
        raise ValueError(f"{key} must be a positive finite number, got {cfg[key]!r}")


def resolve(cfg):
    """The settings as a namespace; `cfg` is a dict of the keys of `DEFAULTS` (a namespace passes unchanged)."""
    if isinstance(cfg, SimpleNamespace):
        return cfg
    unknown = sorted(set(cfg) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown keys {unknown}; the keys are {sorted(DEFAULTS)}")
    c = {k: _cast(k, cfg[k]) if k in cfg else v for k, v in DEFAULTS.items()}
    if c["loss"] not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}, got {c['loss']!r}")
    if c["architecture"] not in ARCHITECTURES:
        raise ValueError(f"architecture must be one of {ARCHITECTURES}, got {c['architecture']!r}")
    if c["material"] not in MATERIALS:
        raise ValueError(f"material must be one of {MATERIALS}, got {c['material']!r}")
    if c["data_set"] not in datasets.DATA_SETS:
        raise ValueError(f"data_set must be one of {tuple(datasets.DATA_SETS)}, got {c['data_set']!r}")
    if c["steps"] is None or c["steps"] < 1:
        raise ValueError("steps is the last training step, 1 or more")
    for key in ("peak", "batch", "val_every", "val_batch"):
        _positive(c, key)
    if not (0 <= c["dropout"] < 1 and 0 <= c["final_weight"] < 1 and c["weight_decay"] >= 0):
        raise ValueError("dropout and final_weight lie in [0, 1) and weight_decay is not negative")
    if c["min_stop_step"] and c["patience"] is None:
        raise ValueError("min_stop_step needs patience")
    if c["failed_min_stop_step"] and not (c["patience"] is not None and 0 < c["failed_min_stop_step"] < c["min_stop_step"]):
        raise ValueError("failed_min_stop_step needs patience and a min_stop_step above it")
    fixed = c["loss"] == "labels-energy-fixed"
    if fixed != (c["lambda_f"] is not None):
        raise ValueError("lambda_f is set for labels-energy-fixed and for no other loss")
    if c["start_states"] and not fixed:
        raise ValueError("start_states is for labels-energy-fixed only")
    fourier = c["architecture"] in models.FNO_ARMS
    if c["architecture"] == models.FNO_1_PASS and (c["loss"] != "labels-only" or c["dropout"]):
        raise ValueError(f"{models.FNO_1_PASS} is trained with labels-only and takes no dropout")
    if fourier:
        c["fno_width"] = FNO_WIDTH if c["fno_width"] is None else c["fno_width"]
        c["fno_modes"] = FNO_MODES if c["fno_modes"] is None else c["fno_modes"]
    elif c["fno_width"] is not None or c["fno_modes"] is not None:
        raise ValueError(f"fno_width and fno_modes are for the architectures {models.FNO_ARMS} only")
    c["out"] = settings.expand(c["out"])
    if c["name"] is None:
        c["name"] = f"{c['material']}-{c['architecture']}-{c['loss']}-s{c['seed']}"
    return SimpleNamespace(**c)
