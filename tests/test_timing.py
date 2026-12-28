"""The batched solver in torch and the time measurement of Table 6, on synthetic volumes and a small random model, on the CPU."""
import json

import h5py
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from src.data import microstructure as ms
from src.models import fno_core
from src.models import kstep as models
from src.solvers.fem import fft_solver as fs
from src.solvers.fem.fft_solver_torch import FftSolver
from tools.benchmark import timing

C4_CU = ms.cubic_stiffness()
UPPER = np.triu_indices(6)


def crystals(n, seed):
    R = Rotation.random(n ** 3, random_state=seed).as_matrix()
    return ms.to_mandel4(np.einsum('mpi,mqj,mrk,msl,ijkl->mpqrs', R, R, R, R, C4_CU)).reshape(n, n, n, 6, 6)


def c21_of(C):
    return torch.from_numpy(np.ascontiguousarray(C[..., UPPER[0], UPPER[1]].transpose(0, 4, 1, 2, 3)))


def small_arm(seed=0):
    torch.manual_seed(seed)
    stats = dict(xm=torch.zeros(1, 21, 1, 1, 1), xs=torch.full((1, 21, 1, 1, 1), 1e11), ym=torch.zeros(1, 36, 1, 1, 1), ys=torch.full((1, 36, 1, 1, 1), 1e11), c0=1.5e11,
                 fno=dict(width=6, modes=[2, 2, 2], layers=2, hidden=8), fno_core=fno_core.form(6))
    arm = models.build_arm("fno-4-step", stats)
    last = arm.net.out[-1]
    last.weight.data.copy_(torch.randn_like(last.weight) * 1e-3)
    return arm.eval(), stats


def test_solver_in_float64_reaches_the_solution_of_the_numpy_solver():
    C = crystals(4, 1)
    ref = fs.solve(C)
    A = FftSolver(torch.float64).solve(c21_of(C[None]), 20).A[0].permute(1, 2, 3, 0).reshape(4, 4, 4, 6, 6).numpy()
    assert np.linalg.norm(A - ref.A) / np.linalg.norm(ref.A) < 1e-9


def test_solver_error_falls_with_the_iterations_and_a_volume_does_not_depend_on_its_batch():
    C = np.stack([crystals(4, 1), crystals(4, 2)])
    c21 = c21_of(C)
    ref = np.stack([fs.solve(c).A for c in C])
    solver = FftSolver(torch.float64)
    errors = []
    for k in (1, 2, 4, 8):
        A = solver.solve(c21, k).A.permute(0, 2, 3, 4, 1).reshape(2, 4, 4, 4, 6, 6).numpy()
        errors.append(np.linalg.norm(A - ref) / np.linalg.norm(ref))
    assert errors == sorted(errors, reverse=True) and errors[-1] < 1e-3
    alone = solver.solve(c21[1:], 4).A
    assert torch.allclose(alone[0], solver.solve(c21, 4).A[1], rtol=1e-10, atol=0)


def test_solver_refuses_a_wrong_input():
    solver = FftSolver(torch.float32)
    with pytest.raises(ValueError, match="k must be"):
        solver.solve(torch.zeros(1, 21, 4, 4, 4), 0)
    with pytest.raises(ValueError, match="c21 must be"):
        solver.solve(torch.zeros(1, 20, 4, 4, 4), 1)
    with pytest.raises(ValueError, match="dtype"):
        FftSolver(torch.float16)


def test_the_passes_hold_each_cell_once_and_the_second_pass_runs_each_block_backwards():
    first, second = timing.pass_order(1), timing.pass_order(2)
    assert len(first) == len(second) == 24 and sorted(first) == sorted(second) and len(set(first)) == 24
    block = [("model", 1), ("solver", 1), ("model", 2), ("solver", 2), ("solver", 3), ("model", 4), ("solver", 4), ("solver", 5), ("model", 8), ("solver", 6), ("solver", 7), ("solver", 8)]
    assert first == [(f, *c) for f in ("off", "on") for c in block]
    assert second == [(f, *c) for f in ("off", "on") for c in block[::-1]]


def test_the_fewest_iterations_with_an_error_at_or_below_the_model_error():
    solver = [0.1, 0.05, 0.01, 0.001, 1e-4, 1e-5, 1e-6, 1e-7]
    assert timing.first_reaching(0.02, solver) == 3
    assert timing.first_reaching(0.01, solver) == 3
    assert timing.first_reaching(0.5, solver) == 1
    assert timing.first_reaching(1e-8, solver) is None


def test_slope_of_a_line():
    assert timing.slope([1, 2, 4, 8], [3, 5, 9, 17]) == pytest.approx(2.0)


def test_the_time_of_a_call_is_the_median_of_the_timed_calls_after_the_untimed_ones():
    log = []
    ticks = iter([0, 1, 10, 13, 20, 22, 30, 36, 40, 41])

    def clock():
        return next(ticks)

    route_calls = []
    result = timing.time_route(lambda: route_calls.append(1), lambda: log.append("sync"), calls=5, warmup=3, clock=clock)
    assert len(route_calls) == 8
    assert result == 2
    assert log.count("sync") == 1 + 2 * 5


def test_the_table_takes_the_solver_at_the_iteration_that_reaches_the_error_of_the_model():
    errors = {"off": {"model-1": 0.03, "model-2": 0.007, "model-4": 0.0009, "model-8": 0.0003}, "on": {"model-1": 0.031, "model-2": 0.007, "model-4": 0.0009, "model-8": 0.0003}}
    solver = [0.1, 0.02, 0.005, 0.0008, 0.0002, 5e-5, 1e-5, 1e-6]
    for flags in errors:
        errors[flags].update({f"solver-{k}": e for k, e in enumerate(solver, 1)})
    times = {flags: {f"solver-{k}": 0.001 * (1 + 0.5 * k) * (1 if flags == "off" else 1.01) for k in range(1, 9)} for flags in errors}
    times["off"].update({"model-1": 0.005, "model-2": 0.010, "model-4": 0.020, "model-8": 0.040})
    times["on"].update({"model-1": 0.003, "model-2": 0.006, "model-4": 0.012, "model-8": 0.024})
    rows = timing.make_table(times, errors)
    assert [r["K"] for r in rows] == [1, 2, 4, 8]
    assert [r["iterations"] for r in rows] == [2, 3, 4, 5]
    assert rows[0]["error_percent"] == pytest.approx(3.0)
    assert rows[0]["model_ms"] == pytest.approx(5.0) and rows[0]["solver_ms"] == pytest.approx(2.0)
    assert rows[0]["ratio"] == pytest.approx(2.5) and rows[0]["ratio_tf32"] == pytest.approx(3.0 / (2.0 * 1.01))
    assert rows[3]["solver_ms"] == pytest.approx(3.5)


def test_the_table_has_no_solver_columns_when_no_iteration_reaches_the_error():
    errors = {flags: {**{f"model-{K}": 1e-9 for K in (1, 2, 4, 8)}, **{f"solver-{k}": 0.1 for k in range(1, 9)}} for flags in ("off", "on")}
    times = {flags: {**{f"model-{K}": 0.01 for K in (1, 2, 4, 8)}, **{f"solver-{k}": 0.001 * k for k in range(1, 9)}} for flags in ("off", "on")}
    rows = timing.make_table(times, errors)
    assert all(r["iterations"] is None and r["solver_ms"] is None and r["ratio"] is None for r in rows)


@pytest.mark.parametrize("K", [1, 2, 3])
def test_the_route_of_the_model_equals_its_prediction_bit_for_bit(K):
    arm, _ = small_arm()
    c21 = c21_of(np.stack([crystals(8, 3), crystals(8, 4)])).float()
    with torch.inference_mode():
        out = timing.model_route(arm, c21, K)()
        ref = arm.predict(c21, (K,))[K]
    assert torch.equal(out, ref) and out.shape == (2, 36, 8, 8, 8)


def test_the_pooled_error_is_the_root_of_the_summed_squares():
    truth = np.random.default_rng(0).standard_normal((2, 4, 4, 4, 6, 6))
    A = torch.from_numpy(np.ascontiguousarray((truth * 1.1).reshape(2, 4, 4, 4, 36).transpose(0, 4, 1, 2, 3)))
    assert timing.pooled_error(A, truth) == pytest.approx(0.1)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    folder = tmp_path_factory.mktemp("volumes")
    for seed in (7, 8):
        C = crystals(8, seed)
        with h5py.File(folder / f"sve_{seed}.hdf5", "w") as f:
            f["voxels"] = np.arange(512, dtype=np.int32).reshape(8, 8, 8)
            f["C_grain"] = C.reshape(512, 6, 6)
            f["A"] = fs.solve(C).A
    arm, stats = small_arm()
    torch.save(dict(arm="fno-4-step", stats=stats, state=arm.state_dict()), folder / "model.pt")
    return folder


def test_the_tool_runs_from_the_files_to_the_table_on_the_cpu(tiny, tmp_path, capsys):
    out = tmp_path / "new" / "timing.json"  # the tool creates the folder
    code = timing.main(["--device", "cpu", "--volumes", str(tiny), "--first", "7", "--count", "2", "--checkpoint", str(tiny / "model.pt"), "--calls", "2", "--out", str(out)])
    assert code == 0
    doc = json.loads(out.read_text())
    assert doc["device"] == "cpu" and doc["torch"] == torch.__version__ and doc["count"] == 2 and len(doc["passes"]) == 2
    first, second = doc["passes"]
    assert first["order"] == [timing.cell_name(*c) for c in timing.pass_order(1)] and second["order"] == [timing.cell_name(*c) for c in timing.pass_order(2)]
    assert all(t > 0 for p in doc["passes"] for t in p["median_s"].values()) and set(first["median_s"]) == set(second["median_s"])
    solver_errors = [doc["errors"]["off"][f"solver-{k}"] for k in range(1, 9)]
    assert solver_errors == sorted(solver_errors, reverse=True) and solver_errors[-1] < 1e-3
    assert [r["K"] for r in doc["table"]] == [1, 2, 4, 8] and set(doc["slopes_ms"]) == {"model", "model_tf32", "solver"}
    shown = capsys.readouterr().out
    assert "Iterations" in shown and shown.count("\n") >= 6
