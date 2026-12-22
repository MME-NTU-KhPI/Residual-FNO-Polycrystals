"""Time per volume of the final model and of the FFT-based solver on one device, and the error of both (Table 7 of the paper).

    uv run timing --volumes data/matviz3d/copper --checkpoint checkpoints/copper-fno-4-step-labels-energy-fixed-s0.pt --out outputs/timing.json

One call takes all the volumes (the 40 volumes of seeds 50160 to 50199 by default, six load cases each) and returns the stress tensor A; the time is given per volume. The model runs
K = 1, 2, 4 and 8 correction steps, the solver k = 1 to 8 iterations, each with the TensorFloat-32 mode of cuDNN off and on. Two passes time every cell, the second pass in the reverse order,
and the time of a cell is the mean of the two medians of 10 timed calls after 3 untimed calls. A GPU run uses one CPU thread. The pooled relative error of each route is taken against the ground truth in the volume files,
and the table gives for each K the fewest solver iterations with an error at or below that of the model, and the two times.
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from src.inference.kstep import load_arm
from src.models import kstep as models
from src.solvers.fem.fft_solver_torch import FftSolver, c21_to_c6, triu_index

KS = (1, 2, 4, 8)
ITERATIONS = tuple(range(1, 9))
SOLVER_AFTER = {1: (1,), 2: (2, 3), 4: (4, 5), 8: (6, 7, 8)}
TF32 = {"off": False, "on": True}
CALLS, WARMUP_CALLS, WARMUP_SECONDS = 10, 3, 60


def cell_name(flags, kind, n):
    return f"{flags}/{kind}-{n}"


def pass_order(number):
    """The cells of pass 1 or 2 as (TensorFloat-32 'off' or 'on', 'model' or 'solver', K or k): the model and the solver interleaved, the TensorFloat-32 block 'off' before 'on'; pass 2 runs each block backwards."""
    block = []
    for K in KS:
        block.append(("model", K))
        block += [("solver", k) for k in SOLVER_AFTER[K]]
    block = block if number == 1 else block[::-1]
    return [(flags, kind, n) for flags in TF32 for kind, n in block]


def set_flags(tf32):
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")


def read_volumes(folder, first, count):
    """(c21, truth): the stiffness (count, 21, n, n, n) in float32 and the ground truth A (count, n, n, n, 6, 6) in float64 of the files sve_<seed>.hdf5 for seeds first to first + count - 1."""
    i, j = np.triu_indices(6)
    c21, truth = [], []
    for seed in range(first, first + count):
        with h5py.File(Path(folder) / f"sve_{seed}.hdf5", "r") as f:
            C6 = f["C_grain"][...][f["voxels"][...]]
            truth.append(f["A"][...].astype(np.float64))
        c21.append(np.ascontiguousarray(C6[..., i, j].transpose(3, 0, 1, 2)))
    return torch.from_numpy(np.stack(c21)).to(torch.float32).contiguous(), np.stack(truth)


def model_route(arm, c21, K):
    """A function that makes K correction steps of `arm` on the volumes c21 and returns A (B, 36, n, n, n): the operations of `arm.predict(c21, (K,))` without the fields that a prediction does not keep.
    The set-up (stiffness matrix, element matrices, right-hand side) is inside the call."""
    el, n = arm.element(c21), c21.shape[-1]

    def route():
        C6 = c21_to_c6(c21)
        b = el.rhs(C6)
        ke = el.ke(C6) if K >= 2 else None
        xin = (c21 - arm.xm) / arm.xs
        floor = models.LOAD_FLOOR * models.load_rms(b / arm.c0)
        w = torch.zeros_like(b)
        r = b
        for k in range(1, K + 1):
            w = w + arm.update(xin, w, r / arm.c0, floor)
            u = el.gather(w)
            if k == K:
                return el.stress_u(C6, u, n)
            r = el.residual_u(ke, b, u, n)
    return route


def solver_route(solver, c21, k):
    """A function that makes k iterations of the solver on the volumes c21 and returns A (B, 36, n, n, n), with the set-up inside the call."""
    return lambda: solver.solve(c21, k).A


def pooled_error(A, truth):
    """sqrt(sum |A - truth|^2 / sum |truth|^2) in float64, for A (B, 36, n, n, n), channel 6 i + l, and the ground truth (B, n, n, n, 6, 6)."""
    B, n = A.shape[0], A.shape[2]
    P = A.detach().cpu().double().numpy().transpose(0, 2, 3, 4, 1).reshape(B, n, n, n, 6, 6)
    return math.sqrt(float(((P - truth) ** 2).sum()) / float((truth ** 2).sum()))


def time_route(route, sync, calls=CALLS, warmup=WARMUP_CALLS, clock=time.perf_counter):
    """The median in seconds of `calls` timed calls after `warmup` untimed calls; `sync` waits for the device and runs before and after each timed call."""
    for _ in range(warmup):
        route()
    sync()
    seconds = []
    for _ in range(calls):
        sync()
        start = clock()
        route()
        sync()
        seconds.append(clock() - start)
    return statistics.median(seconds)


def first_reaching(error, solver_errors):
    """The fewest iterations k from 1 whose solver error is at or below `error` (equality counts), or None; `solver_errors` lists k = 1 to 8."""
    return next((k for k, e in enumerate(solver_errors, 1) if e <= error), None)


def slope(xs, ys):
    """The least-squares slope of ys against xs."""
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def make_table(times, errors):
    """The rows of Table 7 from the time per volume in seconds and the pooled error of each cell, both as {flags: {'model-K' or 'solver-k': value}}."""
    def reaching(flags, K):
        solver = [errors[flags][f"solver-{k}"] for k in ITERATIONS]
        return first_reaching(errors[flags][f"model-{K}"], solver)

    rows = []
    for K in KS:
        k, k_on = reaching("off", K), reaching("on", K)
        model, model_on = times["off"][f"model-{K}"], times["on"][f"model-{K}"]
        solver = times["off"][f"solver-{k}"] if k else None
        rows.append(dict(K=K, error_percent=100 * errors["off"][f"model-{K}"], model_ms=1000 * model, iterations=k, solver_ms=None if solver is None else 1000 * solver,
                         ratio=None if solver is None else model / solver, model_tf32_ms=1000 * model_on,
                         ratio_tf32=model_on / times["on"][f"solver-{k_on}"] if k_on else None))
    return rows


def make_slopes(times):
    """The least-squares slopes in ms per volume: the model against K with the mode off and on, and the solver against the iteration k."""
    def ms(flags, kind, ns):
        return slope(ns, [1000 * times[flags][f"{kind}-{n}"] for n in ns])
    return dict(model=ms("off", "model", KS), model_tf32=ms("on", "model", KS), solver=ms("off", "solver", ITERATIONS))


def show(rows, slopes):
    def f(x, width):
        return f"{'-':>{width}}" if x is None else f"{x:>#{width}.4g}"
    print(f"{'K':>3} {'Error, %':>10} {'ms/volume':>10} {'Iterations':>10} {'ms/volume':>10} {'Model/solver':>12} {'TF32 ms':>10} {'Over solver':>11}")
    for r in rows:
        print(f"{r['K']:>3} {f(r['error_percent'], 10)} {f(r['model_ms'], 10)} {'-' if r['iterations'] is None else r['iterations']:>10} {f(r['solver_ms'], 10)} {f(r['ratio'], 12)} {f(r['model_tf32_ms'], 10)} {f(r['ratio_tf32'], 11)}")
    print(f"slopes in ms per volume: {slopes['model']:#.3g} for each correction step ({slopes['model_tf32']:#.3g} with the TensorFloat-32 mode on), {slopes['solver']:#.3g} for each solver iteration")


def run_pass(number, routes, device, sync, calls):
    """The median time in seconds of every cell of pass `number`, in the order of the pass; a GPU is first warmed up for WARMUP_SECONDS."""
    if device.type == "cuda":
        set_flags(False)
        end = time.perf_counter() + WARMUP_SECONDS
        while time.perf_counter() < end:
            routes["model", 4]()
            routes["solver", 4]()
        sync()
    median_s = {}
    for flags, kind, n in pass_order(number):
        set_flags(TF32[flags])
        if device.type == "cuda":
            torch.cuda.empty_cache()
        name = cell_name(flags, kind, n)
        median_s[name] = time_route(routes[kind, n], sync, calls)
        print(f"pass {number}: {name} {1000 * median_s[name]:.2f} ms per call", flush=True)
    return {"order": [cell_name(*c) for c in pass_order(number)], "median_s": median_s}


def route_errors(routes, truth):
    """{flags: {'model-K' or 'solver-k': pooled error}}: each route once on all the volumes, with the flags of its cell."""
    errors = {}
    for flags in TF32:
        set_flags(TF32[flags])
        errors[flags] = {f"{kind}-{n}": pooled_error(route(), truth) for (kind, n), route in routes.items()}
    return errors


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volumes", required=True, help="folder with the files sve_<seed>.hdf5 (datasets voxels, C_grain and A)")
    ap.add_argument("--checkpoint", required=True, help="weight file of the model")
    ap.add_argument("--out", required=True, help="JSON file for the times, the errors and the table")
    ap.add_argument("--first", type=int, default=50160, help="seed of the first volume (default 50160)")
    ap.add_argument("--count", type=int, default=40, help="number of volumes in one call (default 40)")
    ap.add_argument("--calls", type=int, default=CALLS, help="timed calls of each cell (default 10)")
    ap.add_argument("--device", default="cuda", help="cuda, cuda:0 or cpu (default cuda)")
    a = ap.parse_args(argv)
    if a.calls < 1 or a.count < 1:
        ap.error("--calls and --count must be at least 1")
    return a


def main(argv=None):
    a = parse(argv)
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"the device {a.device} is not available")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    if device.type == "cuda":
        torch.set_num_threads(1)
    with torch.inference_mode():
        c21, truth = read_volumes(a.volumes, a.first, a.count)
        c21 = c21.to(device)
        arm = load_arm(a.checkpoint, torch.float32)[0].to(device)
        solver = FftSolver(torch.float32, device)
        solver.grid(c21.shape[-1])
        triu_index(c21)
        routes = {("model", K): model_route(arm, c21, K) for K in KS}
        routes.update({("solver", k): solver_route(solver, c21, k) for k in ITERATIONS})
        passes = [run_pass(number, routes, device, sync, a.calls) for number in (1, 2)]
        errors = route_errors(routes, truth)
    set_flags(False)
    first, second = (p["median_s"] for p in passes)
    times = {flags: {f"{kind}-{n}": (first[cell_name(flags, kind, n)] + second[cell_name(flags, kind, n)]) / 2 / a.count for (kind, n) in routes} for flags in TF32}
    rows, slopes = make_table(times, errors), make_slopes(times)
    doc = dict(device=a.device, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None, torch=torch.__version__, cuda=torch.version.cuda, threads=torch.get_num_threads(),
               checkpoint=str(a.checkpoint), first=a.first, count=a.count, calls=a.calls, warmup_calls=WARMUP_CALLS, passes=passes, per_volume_s=times, errors=errors, table=rows, slopes_ms=slopes)
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    show(rows, slopes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
