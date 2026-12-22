"""The training: the settings, the losses, the schedule and the stop rule, the files of a run, a continuation, the start states and the fixed weight."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from conftest import SPLIT, config
from src import settings
from src.data import datasets
from src.models import kstep as models
from src.training import balance, config as run_config, energy, kstep, lambda_f, schedule
from src.training import start_states as starts
from tools.data_generation import solver_states

CONFIGS = sorted((Path(__file__).parents[1] / "configs" / "train").glob("*.yaml"))


def run(tmp_path, **kw):
    return kstep.train(config(tmp_path, **kw))


def trace(tmp_path, name="run"):
    return [json.loads(line) for line in (tmp_path / name / "trace.jsonl").read_text().splitlines()]


def test_a_setting_that_makes_no_sense_is_refused(tmp_path, tiny):
    for bad in (dict(colour="red"), dict(loss="labels-energy-fixed", lambda_f=None), dict(loss="labels-only", lambda_f=2.0), dict(loss="labels-only", start_states=True),
                dict(min_stop_step=10), dict(patience=5, min_stop_step=10, failed_min_stop_step=20), dict(architecture="fno-1-pass"), dict(fno_width=8), dict(dropout=1.0), dict(steps=0)):
        with pytest.raises(ValueError):
            run_config.resolve(config(tmp_path, **bad))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_every_configuration_resolves_and_builds_its_model(path, tmp_path, tiny):
    raw = settings.load_config(path)
    cfg = run_config.resolve({**raw, "name": f"{path.stem}-s{raw['seed']}"})
    C, A = datasets.load_arrays(range(1, SPLIT[0] + 1), tiny)
    stats = datasets.train_stats(C, A)
    kstep.add_architecture_stats(cfg, stats, lambda: torch.from_numpy(np.ascontiguousarray(C.transpose(0, 4, 1, 2, 3))))
    arm = models.build_arm(cfg.architecture, stats, cfg.dropout)
    assert arm.train_K == models.TRAIN_K[cfg.architecture] and cfg.name.endswith(f"-s{cfg.seed}")
    assert (cfg.loss == "labels-energy-fixed") == (cfg.lambda_f is not None) and (cfg.architecture in models.FNO_ARMS) == (cfg.fno_width is not None)


def test_the_balance_rule_known_answers():
    p = torch.tensor([1.0, 2.0], requires_grad=True)
    d, e = (p ** 2).sum(), 0.5 * (p ** 2).sum()
    assert balance.gradnorm_update(None, d, e, [p]) == pytest.approx(2.0)
    assert balance.gradnorm_update(4.0, d, e, [p], alpha=0.9) == pytest.approx(0.9 * 4.0 + 0.1 * 2.0)
    assert balance.gradnorm_update(None, 100 * d, e, [p], cap=100.0) == 100.0
    assert [balance.warmup(2.0, s, 1000) for s in (0, 500, 1000, 5000)] == [0.0, 1.0, 2.0, 2.0] and balance.warmup(2.0, 0, 0) == 2.0


def test_the_energy_loss_helpers():
    assert energy.better(-2.0, -1.0, 1e-5) and not energy.better(-1.0, -1.0, 1e-5) and energy.better(1.0, float("inf"), 1e-5) and not energy.better(float("nan"), 1.0, 1e-5)
    assert energy.e_guard(-1.0, 0.9, 1.0) == (False, "") and energy.e_guard(0.1, 0.9, 1.0) == (True, "energy") and energy.e_guard(-1.0, 3.5, 1.0) == (True, "residual")
    assert energy.e_guard(float("nan"), 0.9, 1.0)[0] and energy.e_guard(-1.0, float("nan"), 1.0)[0]
    C = torch.eye(6, dtype=torch.double).expand(2, 4, 4, 4, 6, 6)
    assert torch.allclose(energy.scale_S(C), torch.zeros(2, 6, dtype=torch.double))


def test_the_rate_schedule_and_the_plateau_rule():
    assert schedule.applied_lr(1e-4, 500, 0, 1000) == pytest.approx(5e-5) and schedule.applied_lr(1e-4, 3000, 0, 1000) == 1e-4 and schedule.applied_lr(1e-4, 7, 0, 0) == 1e-4
    plateau, base = schedule.Plateau(lambda v, best: v < best * (1 - 1e-4), patience=2), 1e-4
    for v in (1.0, 1.0, 1.0):
        base = plateau.step(v, base)
    assert base == 1e-4
    base = plateau.step(1.0, base)
    assert base == 5e-5
    for _ in range(40):
        base = plateau.step(1.0, base)
    assert base == schedule.MIN_LR


def test_the_stop_rule_reasons(tmp_path, tiny):
    cfg = run_config.resolve(config(tmp_path, patience=100, min_stop_step=300, failed_min_stop_step=120, steps=1000))
    s = lambda **kw: type("S", (), dict(dict(bad=100, step=300, best_step=50, clipped=0), **kw))  # noqa: E731
    assert schedule.stop_reason(cfg, s()) == "patience"
    assert schedule.stop_reason(cfg, s(bad=99)) is None
    assert schedule.stop_reason(cfg, type("S", (), dict(bad=100, step=200, best_step=50, clipped=0))) is None
    assert schedule.stop_reason(cfg, type("S", (), dict(bad=100, step=200, best_step=50, clipped=150))) == "failed-stop"
    assert schedule.stop_reason(cfg, type("S", (), dict(bad=100, step=200, best_step=9000, clipped=150))) is None


@pytest.mark.parametrize("loss", run_config.LOSSES)
def test_a_run_of_each_loss_writes_its_folder_and_a_checkpoint_that_loads(tmp_path, tiny, loss):
    s = run(tmp_path, loss=loss)
    folder = tmp_path / "run"
    assert sorted(p.name for p in folder.iterdir()) == ["best.pt", "config.yaml", "state.pt", "summary.json", "trace.jsonl"]
    assert [r["step"] for r in trace(tmp_path)] == [4, 8] and s["steps"] == 8 and np.isfinite(s["val_init"])
    assert set(s["errors"]["val"]) == {"1", "2", "4", "8"} and (("test" in s["errors"]) == (loss != "energy-only"))
    from src.inference.kstep import load_arm
    arm, ck = load_arm(folder / "best.pt")
    assert ck["arm"] == "unet-4-step" and ck["loss"] == loss and arm.train_K == 4
    assert yaml.safe_load((folder / "config.yaml").read_text())["loss"] == loss
    assert json.loads((folder / "summary.json").read_text())["best_step"] == s["best_step"]


def test_a_second_run_in_the_same_folder_is_refused(tmp_path, tiny):
    run(tmp_path, steps=4)
    with pytest.raises(SystemExit):
        run(tmp_path, steps=4)


@pytest.mark.parametrize("extra", [dict(), dict(architecture="fno-4-step", fno_width=8, fno_modes=2, loss="labels-energy-adaptive")], ids=["unet", "fno-adaptive"])
def test_a_continuation_gives_the_run_that_was_not_stopped(tmp_path, tiny, extra):
    run(tmp_path / "whole", **extra)
    run(tmp_path / "split", steps=4, state_every=4, **extra)
    s = run(tmp_path / "split", resume=True, **extra)
    assert s["resumed_from_step"] == 4 and trace(tmp_path / "split") == trace(tmp_path / "whole")
    a, b = (torch.load(p / "run" / "best.pt")["final_state"] for p in (tmp_path / "whole", tmp_path / "split"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert (tmp_path / "split" / "run" / "trace.jsonl.interrupted-1").exists()


def test_a_continuation_refuses_a_changed_setting(tmp_path, tiny):
    run(tmp_path, steps=4)
    with pytest.raises(SystemExit):
        run(tmp_path, resume=True, peak=2e-4)
    with pytest.raises(SystemExit):
        run(tmp_path, resume=True, steps=4)


def scripted(values):
    calls = [0]

    def evaluate(*args, **kw):
        calls[0] += 1
        return values[min(calls[0] - 1, len(values) - 1)]
    return evaluate


def test_a_validation_above_three_times_the_best_rewinds_and_the_patience_stops_the_run(tmp_path, tiny):
    s = kstep.train(config(tmp_path, steps=40, val_every=2, patience=6, max_rewinds=1), evaluate_fn=scripted([1.0, 0.9, 0.8, 5.0, 0.7, 5.0, 0.7]))
    rows = trace(tmp_path)
    assert [r["event"] for r in rows if "event" in r] == ["rewind"] and s["rewinds"] == 1 and s["stop_reason"] == "patience"
    rewind = next(r for r in rows if "event" in r)
    assert rewind["cause"] == "validation" and rewind["best"] == 0.8 and rewind["lr"] == pytest.approx(0.625e-4)


def test_a_gradient_that_is_not_finite_skips_the_step_and_a_run_of_skips_stops_it(tmp_path, tiny, monkeypatch):
    real = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: (real(*a, **k), torch.tensor(float("nan")))[1])
    monkeypatch.setattr(kstep, "SKIP_REWIND", 5)
    s = kstep.train(config(tmp_path, steps=40, max_rewinds=1), evaluate_fn=scripted([1.0]))
    assert s["stop_reason"] == "diverged" and s["rewinds_skipped"] == 1 and s["nonfinite"] == s["steps"] and kstep.exit_code(s) == 3


def test_the_stop_below_the_minimum_step_is_a_failed_stop(tmp_path, tiny, monkeypatch):
    monkeypatch.setattr(kstep, "CLIP", 1e-9)
    s = kstep.train(config(tmp_path, steps=60, val_every=2, patience=4, min_stop_step=40, failed_min_stop_step=10), evaluate_fn=scripted([1.0]))
    assert s["stop_reason"] == "failed-stop" and s["steps"] == 10 and kstep.exit_code(s) == 4


def test_the_energy_only_run_reads_no_ground_truth(tmp_path, tiny, monkeypatch):
    monkeypatch.setattr(datasets, "load_arrays", lambda *a, **k: pytest.fail("the ground truth was read"))
    s = run(tmp_path, loss="energy-only")
    assert s["errors"]["val"]["4"] < 0 or np.isfinite(s["errors"]["val"]["4"])


def test_start_states_draw_the_three_kinds_and_a_continuation_keeps_them(tmp_path, tiny, monkeypatch):
    kinds, j, n = starts.draw_starts(starts.start_generator(0), 4000)
    assert np.allclose([(kinds == k).mean() for k in range(3)], [0.5, 0.25, 0.25], atol=0.03) and 1 <= j <= 12 and n.min() == 1 and n.max() == 5
    bad = starts.needs_fallback(torch.stack([torch.zeros(18, 2, 2, 2), torch.full((18, 2, 2, 2), float("nan"))]), torch.tensor([0.5, 0.5], dtype=torch.double))
    assert bad.tolist() == [False, True]
    monkeypatch.setattr(starts, "FROM_STEP", 2)
    store = starts.SolverStore(torch.stack([torch.from_numpy(solver_states.iterates(energy.read_c6(s, tiny))) for s in range(1, SPLIT[0] + 1)]))
    cfg = dict(start_states=True)
    kstep.train(config(tmp_path / "whole", **cfg), states=store)
    kstep.train(config(tmp_path / "split", steps=4, state_every=4, **cfg), states=store)
    s = kstep.train(config(tmp_path / "split", resume=True, **cfg), states=store)
    assert trace(tmp_path / "split") == trace(tmp_path / "whole") and sum(s["start_counts"].values()) > 0
    assert any("starts" in r for r in trace(tmp_path / "whole"))


def test_the_solver_states_are_checked_against_their_manifest(tmp_path, tiny):
    solver_states.make_states(tmp_path / "st", [1, 2], tiny, info=dict(data_set="tiny", material="copper"))
    store = starts.SolverStore.load(tmp_path / "st", [1, 2], "cpu", expect=dict(data_set="tiny", material="copper"))
    assert store.states.shape == (2, 5, 18, 8, 8, 8) and store.take([1, 0], [2, 5]).shape == (2, 18, 8, 8, 8)
    for kwargs in (dict(seeds=[1, 3]), dict(seeds=[1, 2], expect=dict(material="zener-8"))):
        with pytest.raises(SystemExit):
            starts.SolverStore.load(tmp_path / "st", kwargs["seeds"], "cpu", expect=kwargs.get("expect"))
    with pytest.raises(SystemExit):
        solver_states.make_states(tmp_path / "st", [1], tiny)


def write_trace(path, best, lam=lambda s: 2.0 + s / 1e4, skip=()):
    rows = [dict(step=s, event="rewind") if s in skip else dict(step=s, val=0.1, lam=lam(s)) for s in range(100, 4001, 100)]
    path.mkdir(exist_ok=True)
    (path / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (path / "summary.json").write_text(json.dumps(dict(best_step=best)))
    return path


def test_the_fixed_weight_is_the_mean_of_the_adaptive_weight_before_the_best_state(tmp_path, capsys):
    run_dir = write_trace(tmp_path / "a", 3000)
    assert lambda_f.main(["--run", str(run_dir)]) == 0
    steps = list(range(1500, 3001, 100))
    assert f"lambda_f {np.mean([2.0 + s / 1e4 for s in steps])!r}" in capsys.readouterr().out
    assert lambda_f.main(["--run", str(write_trace(tmp_path / "b", 3000, skip=(2300,)))]) == 0
    assert lambda_f.main(["--run", str(write_trace(tmp_path / "c", 1200))]) == 1
    assert lambda_f.main(["--run", str(write_trace(tmp_path / "d", 3050))]) == 1
    assert lambda_f.main(["--run", str(write_trace(tmp_path / "e", 3000, lam=lambda s: float("nan")))]) == 1
    assert lambda_f.main(["--run", str(tmp_path / "none")]) == 2
