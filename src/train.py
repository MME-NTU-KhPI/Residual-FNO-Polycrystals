"""Train a model from a YAML configuration:

    uv run train --config configs/train/<name>.yaml [--set key=value ...] [--dry-run]

Every key of the file is a setting of the run (`src/training/config.py` lists them with their defaults). `--set key=value` changes or adds a key after the file is read (the value is read as YAML;
`null` removes the key). `--dry-run` prints the resolved settings and stops. The run name is the name of the file without `.yaml`, followed by `-s<seed>`; the run writes the folder
`<out>/<name>/` (`docs/TRAINING.md`). A string with {ROOT}, {DATA}, {CHECKPOINTS} or {OUTPUTS} is replaced by that folder of `src/settings.py`.
The exit code is 3 when the run stops as diverged and 4 when its best state is its step-0 state.
"""
import argparse
import sys
from pathlib import Path

import yaml

from src import settings
from src.training import config as run_config
from src.training import kstep


def main(argv=None):
    ap = argparse.ArgumentParser(prog="train", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="configs/train/<name>.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="change or add one key of the configuration (repeatable)")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved settings and stop")
    a = ap.parse_args(argv)
    try:
        cfg = settings.load_config(a.config, a.set)
        cfg.setdefault("name", f"{Path(a.config).stem}-s{cfg.get('seed', run_config.DEFAULTS['seed'])}")
        resolved = run_config.resolve(cfg)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    if a.dry_run:
        print(yaml.safe_dump(vars(resolved), sort_keys=False), end="")
        return 0
    return kstep.main(resolved)


if __name__ == "__main__":
    sys.exit(main())
