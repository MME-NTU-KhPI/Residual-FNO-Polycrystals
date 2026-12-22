"""The score of a checkpoint: the pooled relative error of A against the ground truth in float64 on the CPU.

    CUDA_VISIBLE_DEVICES="" uv run score --checkpoint checkpoints/<name>.pt --data-set matviz3d --material copper --sets val test --K 1 2 4 8 --out outputs/score.json

The model is rebuilt from the checkpoint, cast to float64 and run on the exact float64 stiffness of each volume, so the element residual and the stress layer are in float64 too. For every set
and K the file holds the pooled error sqrt(sum |A_K - A_true|^2 / sum |A_true|^2) over the volumes, the error of each volume, and the relative force residual |b - K w_K| / |b| of each volume
and load case. A one-pass model is read at K = 1 only. "train", "val" and "test" are the seed lists of the data set (`src/data/datasets.py`). `--first SEED --count N` scores the seeds SEED to
SEED + N - 1 as one more set, named `seeds-<SEED>-<N>`; without `--sets` that range alone is scored.
`--volumes DIR` reads that range from a folder of volume files in place of a data set. The result file must not exist. The exit code is 1 when a value in it is not finite.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

from src.data import datasets
from src.data.microstructure import upper_triangle
from src.inference.kstep import load_arm
from src.models import kstep as models
from src.solvers.fem import element_torch


def score(arm, seeds, Ks, root, dtype=torch.float64):
    """{K: dict(pooled, per_volume {seed: error}, force_residual {seed: [6]})} on the volumes `seeds` of the folder `root`."""
    Ks = sorted(set(int(k) for k in Ks))
    kstep = isinstance(arm, models.KStep)
    pooled = {k: datasets.Pooled() for k in Ks}
    per = {k: {} for k in Ks}
    force = {k: {} for k in Ks}
    for s in seeds:
        C6, A = datasets.read_volume(s, root)
        c21 = torch.from_numpy(upper_triangle(C6)).to(dtype).permute(3, 0, 1, 2)[None]
        with torch.no_grad():
            out = arm.forward(c21, Ks[-1], A_at=Ks, residual=kstep)
        for i, k in enumerate(out["ks"]):
            per[k][int(s)] = pooled[k].add(element_torch.a36_to_nnn66(out["A"][i])[0].numpy(), A)
            if kstep:
                force[k][int(s)] = [float(v) for v in out["rr"][k - 1][0].sqrt()]
    res = {}
    for k in Ks:
        res[k] = dict(pooled=pooled[k].value, per_volume=per[k])
        if kstep:
            res[k]["force_residual"] = force[k]
    return res


def non_finite(result):
    """The places in a result of `score` that hold a value which is not finite: ("pooled", K), ("per_volume", K) or ("force_residual", K)."""
    found = []
    for k, v in result.items():
        if not math.isfinite(v["pooled"]):
            found.append(("pooled", k))
        if not all(math.isfinite(x) for x in v["per_volume"].values()):
            found.append(("per_volume", k))
        if not all(math.isfinite(x) for row in v.get("force_residual", {}).values() for x in row):
            found.append(("force_residual", k))
    return found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="the checkpoint to score")
    ap.add_argument("--data-set", default=datasets.DEFAULT, choices=list(datasets.DATA_SETS), help="the volumes data/<data set>/<material> and the seed lists of --sets")
    ap.add_argument("--material", default="copper", choices=["copper", "zener-8"])
    ap.add_argument("--sets", nargs="+", default=None, choices=["train", "val", "test"], help="the seed lists to score (default: val and test, or none when --first is given)")
    ap.add_argument("--first", type=int, default=None, help="the first seed of another range of seeds; goes with --count")
    ap.add_argument("--count", type=int, default=None, help="the number of seeds of that range")
    ap.add_argument("--volumes", type=Path, default=None, help="a folder of files sve_<seed>.hdf5 in place of a data set; needs --first and --count")
    ap.add_argument("--K", nargs="+", type=int, default=[1, 2, 4, 8], help="the numbers of steps to score (a one-pass model is scored at 1 only)")
    ap.add_argument("--out", required=True, help="the result file (JSON)")
    a = ap.parse_args(argv)
    if (a.first is None) != (a.count is None):
        ap.error("--first and --count go together")
    if a.volumes is not None and (a.first is None or a.sets is not None):
        ap.error("--volumes needs --first and --count, and takes no --sets")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: a result file is never overwritten")
    chosen = a.sets if a.sets is not None else ([] if a.first is not None else ["val", "test"])
    lists = datasets.data_set_lists(a.data_set)
    wanted = {name: lists[name] for name in chosen}
    if a.first is not None:
        wanted[f"seeds-{a.first}-{a.count}"] = list(range(a.first, a.first + a.count))
    arm, ck = load_arm(a.checkpoint)
    root = a.volumes or datasets.folder(a.data_set, a.material)
    Ks = [1] if getattr(arm, "train_K", 1) == 1 else a.K
    t0 = time.time()
    doc = dict(checkpoint=str(a.checkpoint), data_set=None if a.volumes else a.data_set, volumes=str(root), material=a.material, architecture=ck["arm"], seed=ck.get("seed"), best_step=ck.get("best_step"), Ks=Ks,
               dtype="float64", sets={})
    for name, seeds in wanted.items():
        doc["sets"][name] = dict(seeds=[seeds[0], seeds[-1]], result=score(arm, seeds, Ks, root))
        print(name, {k: round(v["pooled"], 6) for k, v in doc["sets"][name]["result"].items()}, flush=True)
    doc["seconds"] = time.time() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    bad = [(name, what, k) for name, s in doc["sets"].items() for what, k in non_finite(s["result"])]
    for name, what, k in bad:
        print(f"non-finite {what} at K = {k} in the set {name} of {out}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
