"""Shared fixtures: a small data set of Voronoi volumes with their ground truth, and a short training configuration."""
import numpy as np
import pytest
import torch

from src import settings
from src.data import datasets
from src.models import kstep as models
from src.training import config as run_config
from src.training import kstep
from tools.data_generation import voronoi_volumes

N = 8
GRAINS = 12
SPLIT = (10, 2, 2)


@pytest.fixture(scope="session")
def tiny_root(tmp_path_factory):
    """data/<tiny>/copper/sve_1.hdf5 to sve_14.hdf5: 8 x 8 x 8 voxels, 12 grains, the ground truth of the element solver."""
    from tools.data_generation import files
    root = tmp_path_factory.mktemp("data")
    for seed in range(1, sum(SPLIT) + 1):
        files.write_volume(root / "tiny" / "copper" / f"sve_{seed}.hdf5", *voronoi_volumes.make_volume(seed, N, GRAINS, "copper"))
    return root


@pytest.fixture
def tiny(tiny_root, monkeypatch):
    """The data set "tiny" (seeds 1 to 14, split 10, 2, 2) under `settings.DATA`; returns its folder."""
    monkeypatch.setattr(settings, "DATA", tiny_root)
    monkeypatch.setitem(datasets.DATA_SETS, "tiny", datasets.DataSet(1, SPLIT))
    return tiny_root / "tiny" / "copper"


def config(tmp_path, **kw):
    """A training run of 8 steps on the tiny data set, on the CPU, with validation every 4 steps."""
    cfg = dict(architecture="unet-4-step", loss="labels-energy-fixed", data_set="tiny", lambda_f=3.0, steps=8, val_every=4, val_batch=2, warmup_steps=4, balance_warmup=4,
               balance_every=2, batch=4, device="cpu", out=str(tmp_path), name="run", state_every=0)
    cfg.update(kw)
    if cfg["loss"] != "labels-energy-fixed" and "lambda_f" not in kw:
        del cfg["lambda_f"]
    return cfg


def make_arm(tmp_path, folder, **kw):
    """The untrained model of a configuration on the tiny data set: (arm, stats)."""
    cfg = run_config.resolve(config(tmp_path, **kw))
    C, A = datasets.load_arrays(range(1, SPLIT[0] + 1), folder)
    stats = datasets.train_stats(C, A)
    kstep.add_architecture_stats(cfg, stats, lambda: torch.from_numpy(np.ascontiguousarray(C.transpose(0, 4, 1, 2, 3))))
    return models.build_arm(cfg.architecture, stats, cfg.dropout), stats


def volume(seed, root):
    """(c21, A66) of one volume of `root`: the stiffness as (1, 21, n, n, n) float64 and the ground truth (n, n, n, 6, 6)."""
    C6, A = datasets.read_volume(seed, root)
    c21 = torch.from_numpy(np.ascontiguousarray(C6[..., np.triu_indices(6)[0], np.triu_indices(6)[1]].transpose(3, 0, 1, 2)))[None]
    return c21, A


@pytest.fixture(scope="session")
def trained(tiny_root, tmp_path_factory):
    """The checkpoint of a run of 4 steps on the tiny data set, with random weights in the last layer (the layer starts at zero, and a short run hardly moves it)."""
    out = tmp_path_factory.mktemp("runs")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "DATA", tiny_root)
        mp.setitem(datasets.DATA_SETS, "tiny", datasets.DataSet(1, SPLIT))
        kstep.train(config(out, steps=4))
    ck = torch.load(out / "run" / "best.pt")
    ck["state"]["net.out.weight"] = 0.05 * torch.randn(ck["state"]["net.out.weight"].shape, generator=torch.Generator().manual_seed(0))
    torch.save(ck, out / "run" / "random.pt")
    return out / "run" / "random.pt"
