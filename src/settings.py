"""Folders of the data, the weights and the run outputs, and the YAML configuration files.

The folders are `data/`, `checkpoints/` and `outputs/` of the repository. The variables RFNO_DATA, RFNO_CHECKPOINTS and RFNO_OUTPUTS name other folders.
A string of a configuration may hold {ROOT}, {DATA}, {CHECKPOINTS} or {OUTPUTS}; each is replaced by its folder.
"""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("RFNO_DATA", ROOT / "data"))
CHECKPOINTS = Path(os.environ.get("RFNO_CHECKPOINTS", ROOT / "checkpoints"))
OUTPUTS = Path(os.environ.get("RFNO_OUTPUTS", ROOT / "outputs"))
PLACEHOLDERS = ("ROOT", "DATA", "CHECKPOINTS", "OUTPUTS")


def expand(value):
    """The string `value`, or each string of a list, with the placeholders replaced by their folders."""
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, str):
        for name in PLACEHOLDERS:
            value = value.replace("{" + name + "}", str(globals()[name]))
    return value


def load_config(path, overrides=()):
    """The YAML file `path` as a dict, after the overrides "key=value" (value read as YAML; null or nothing removes the key), with the placeholders expanded."""
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: a configuration maps keys to values")
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"{item!r} is not key=value")
        value = yaml.safe_load(value)
        if value is None:
            cfg.pop(key, None)
        else:
            cfg[key] = value
    return {k: expand(v) for k, v in cfg.items()}
