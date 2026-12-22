"""The trainer: one run of an architecture of `src/models/kstep.py` under one of the four losses.

    uv run train --config configs/train/<name>.yaml

The losses (`loss` in the configuration), under the same recipe:
  labels-only              D, the mean over the steps k = 1 to K of the MSE of the standardized A against the ground truth;
  energy-only              L_E, the energy loss of `energy.py`; no ground truth is read and no stress layer is computed;
  labels-energy-adaptive   D + w(t) lambda L_E, with lambda from `balance.py` (gradient-norm balancing);
  labels-energy-fixed      D + w(t) lambda_F L_E with the fixed `lambda_f` (`lambda_f.py` computes it from an adaptive run), w(t) the warm-up of `balance.py`.

The recipe: AdamW, gradient clip 1.0, batch 8, validation every 100 steps and at step 0, one cube symmetry and one periodic shift per batch, and the rate of `schedule.py`. The guard rewinds to the
best state and halves the base rate when a validation is above 3 times the best (energy-only: `energy.e_guard`) or not finite, and when 50 skipped (non-finite) steps come in a row. After
`max_rewinds` rewinds the validation guard no longer fires, and 50 skipped steps in a row stop the run as "diverged". `patience`, `min_stop_step` and `failed_min_stop_step` set the stop of
`schedule.stop_reason`; `steps` is the last step.

A run writes the folder `<out>/<name>/`: `config.yaml`, `trace.jsonl`, `summary.json`, `best.pt` (the checkpoint) and `state.pt` (every `state_every` steps and at the last step). With
`resume: true` the run continues from `state.pt` of its folder, and `steps` may be larger than before. The exit code is 3 when the run stops as "diverged" and 4 when its best state is its step-0 state.
"""
import copy
import json
import math
import platform
import time
import types
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data import datasets
from src.data.symmetries import Octahedral
from src.models import fno, fno_core, kstep as models
from src.training import balance, checkpoint, config as run_config, energy, loss as losses, schedule
from src.training import start_states as starts

CLIP = 1.0
SCHED_PATIENCE = 20
GUARD = 3.0
SKIP_REWIND = 50
BALANCE_CAP = 100.0
BALANCE_ALPHA = 0.9
FINAL_K = (1, 2, 4, 8)


def load_data(cfg):
    """(lists, C, A, S) of the data set of `cfg`. C and A are the float32 arrays of `datasets.load_arrays`, and S the (n_train, 6) scales of `energy.load_c` that the energy term reads
    (None for labels-only). For energy-only C is the dict of `energy.load_c` for the training and validation volumes and A, S are None: no ground truth is read."""
    lists = datasets.data_set_lists(cfg.data_set)
    root = datasets.folder(cfg.data_set, cfg.material)
    if cfg.loss == "energy-only":
        return lists, energy.load_c(lists["train"] + lists["val"], root), None, None
    C, A = datasets.load_arrays(lists["train"] + lists["val"] + lists["test"], root)
    return lists, C, A, None if cfg.loss == "labels-only" else energy.load_c(lists["train"], root)["S"]


@torch.no_grad()
def evaluate(arm, X, Y, ids, K, batch):
    """Pooled error of A at step K over the volumes `ids`, float32 forward and float64 sums, on the device of the data."""
    arm.eval()
    num = den = 0.0
    for i in range(0, len(ids), batch):
        j = ids[i:i + batch]
        p = arm(X[j], K=K, A_at={K})["A"][-1]
        num += float(((p - Y[j]).double() ** 2).sum())
        den += float((Y[j].double() ** 2).sum())
    arm.train()
    return float(np.sqrt(num / den))


def push(log, x, n):
    """Appends x to the list `log` and keeps the last n items: the window of the trace row."""
    log.append(x)
    del log[:-n]


def exit_code(summary):
    """3 for a run that stopped as "diverged", 4 for a run whose kept state is its step-0 state, else 0."""
    if summary["stop_reason"] == "diverged":
        return 3
    return 4 if summary["best_step"] == 0 else 0


def add_architecture_stats(cfg, stats, c21):
    """Adds to the statistics of the training volumes what the architecture needs: the constants `force_scale` of the architectures without the residual input (from `c21()`, the stiffness
    (V, 21, n, n, n) of the training volumes), and the size of a Fourier network and the form of its core."""
    if cfg.architecture in (models.NO_RESIDUAL, models.FNO_NO_RESIDUAL):
        stats["force_scale"] = models.force_scale(c21(), stats["c0"])
    if cfg.architecture in models.FNO_ARMS:
        stats["fno"] = dict(width=cfg.fno_width, modes=[cfg.fno_modes] * 3, layers=fno.LAYERS, hidden=fno.HIDDEN)
    if cfg.architecture in models.FNO_STEP_ARMS:
        stats["fno_core"] = fno_core.form(cfg.fno_width)


def clone_state(arm):
    return {k: t.detach().clone() for k, t in arm.state_dict().items()}


def train(config, data=None, evaluate_fn=None, states=None):
    """Runs one training run and returns its summary dict. `config` is a dict of the keys of `config.DEFAULTS`. `data` is what `load_data` returns, `evaluate_fn` replaces `evaluate`
    (`energy.val_E` for energy-only) and `states` is the `start_states.SolverStore` of the training volumes (default: the folder `start_states.default_directory`); the tests use them."""
    cfg = run_config.resolve(config)
    with_labels, with_energy = cfg.loss != "energy-only", cfg.loss != "labels-only"
    evaluate_fn = evaluate_fn or (evaluate if with_labels else energy.val_E)
    dev = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else "cpu" if cfg.device == "auto" else cfg.device)
    t_start = time.time()
    run_dir = Path(cfg.out) / cfg.name
    trace, state_path, ckpt = run_dir / "trace.jsonl", run_dir / "state.pt", run_dir / "best.pt"
    resumed = checkpoint.load_state(state_path, cfg) if cfg.resume else None
    if resumed is None and (trace.exists() or (run_dir / "summary.json").exists()):
        raise SystemExit(f"{run_dir} holds a run: choose another name, or set resume: true to continue it")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({k: v for k, v in vars(cfg).items() if v is not None}, sort_keys=False))
    lists, C, A, S_in = data if data is not None else load_data(cfg)
    n_tr, n_va = len(lists["train"]), len(lists["val"])
    n_loaded = len(C) if with_labels else int(C["c21"].shape[0])
    tr, va = np.arange(n_tr), np.arange(n_tr, n_tr + n_va)
    te = np.arange(n_tr + n_va, n_loaded)
    c21_train = (lambda: torch.from_numpy(np.ascontiguousarray(C[tr].transpose(0, 4, 1, 2, 3)))) if with_labels else (lambda: C["c21"][:n_tr])
    stats = datasets.train_stats(C[tr], A[tr]) if with_labels else energy.stats_from_c(c21_train())
    add_architecture_stats(cfg, stats, c21_train)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    t_device = time.time()
    arm = models.build_arm(cfg.architecture, stats, cfg.dropout).to(dev)
    K = arm.train_K
    wk = losses.step_weights(K, cfg.final_weight) if cfg.final_weight else None
    if with_labels:
        X = torch.from_numpy(np.ascontiguousarray(C.transpose(0, 4, 1, 2, 3))).to(dev)
        Y = torch.from_numpy(np.ascontiguousarray(A.transpose(0, 4, 1, 2, 3))).to(dev)
        S_all = None if S_in is None else torch.as_tensor(S_in, dtype=torch.float64).to(dev)
    else:
        X, Y, S_all = C["c21"].to(dev), None, torch.as_tensor(C["S"], dtype=torch.float64).to(dev)
    if with_energy and with_labels and S_all is None:
        raise SystemExit(f"{cfg.loss} needs the scales S of the training volumes: data is (lists, C, A, S)")
    n = X.shape[-1]
    sstate = None
    if cfg.start_states:
        store = states if states is not None else starts.SolverStore.load(starts.default_directory(cfg.data_set, cfg.material), lists["train"], dev,
                                                                             expect=dict(data_set=cfg.data_set, material=cfg.material))
        if store.grid != n or store.states.shape[0] != n_tr:
            raise SystemExit(f"the solver states are for {store.states.shape[0]} volumes on a grid of {store.grid}^3, the training volumes are {n_tr} on a grid of {n}^3")
        sstate = starts.StartStates(cfg.seed, store.to(dev))
    oct_a = Octahedral(dev=dev, head="a36")
    if with_energy:
        oct_u = Octahedral(dev=dev, head="ustar")
        perms = [energy.load_perm(oct_u, g).to(dev) for g in range(len(oct_u.ops))]
    vdata = None if with_labels else dict(c21=X[va], S=S_all[va])
    pars = [p for p in arm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(pars, lr=cfg.peak, weight_decay=cfg.weight_decay)
    if with_labels:
        plateau = schedule.Plateau(lambda v, best: v < best * (1 - 1e-4), SCHED_PATIENCE)
        ym, ys = arm.ym, arm.ys
    else:
        plateau = schedule.Plateau(lambda v, best: energy.better(v, best, energy.THR_PLATEAU), SCHED_PATIENCE)

    def improved(v, best):
        return v < best - 1e-5 if with_labels else energy.better(v, best, energy.THR_BEST)

    def validate():
        if with_labels:
            return evaluate_fn(arm, X, Y, va, K, cfg.val_batch), None
        res = evaluate_fn(arm, vdata, K, batch=cfg.val_batch)
        return float(res["V_E"]), float(res["residual"])

    s = types.SimpleNamespace(
        step=0, base=cfg.peak, t0=0, best=math.inf, best_step=0, best_state=None, best_opt=None, best_plateau=None, best_base=cfg.peak, best_lam=None,
        bad=0, rewinds=0, rewinds_skipped=0, nonfinite=0, skipped=0, clipped=0, lam=None, lowest_res=math.inf, start_scales=None, secs_before=0.0,
        val_init=None, res_init=None, step0_state=None, trace=[], starts=sstate, losses=[], mse_log=[], e_log=[], step_s=[])
    if resumed is not None:
        checkpoint.restore(resumed, arm, opt, plateau, s, dev)
        if trace.exists():
            print(f"      the trace of the interrupted run is kept as {checkpoint.keep_aside(trace)}", flush=True)
        trace.write_text("".join(line + "\n" for line in s.trace))
        print(f"      step {s.step:6d}: resumed from {state_path}", flush=True)
    else:
        s.best_state = clone_state(arm)
        s.step0_state = {k: t.cpu() for k, t in s.best_state.items()}
        s.best_opt, s.best_plateau = copy.deepcopy(opt.state_dict()), plateau.state_dict()
        s.val_init, s.res_init = validate()
        s.best = s.val_init if np.isfinite(s.val_init) else math.inf
        s.lowest_res = s.res_init if s.res_init is not None and np.isfinite(s.res_init) else math.inf
        print(f"      step      0: val {s.val_init:.4g} (the initial weights, the first best state)", flush=True)

    def emit(line):
        text = json.dumps(line)
        s.trace.append(text)
        with open(trace, "a") as fh:
            fh.write(text + "\n")

    stop_reason, stop = None, False
    t_train = time.time()
    next_save = (s.step // cfg.state_every + 1) * cfg.state_every if cfg.state_every else None
    while s.step < cfg.steps and not stop:
        if next_save is not None and s.step >= next_save:
            checkpoint.save_state(state_path, cfg, arm, opt, plateau, s, dev, s.secs_before + time.time() - t_train)
            next_save = (s.step // cfg.state_every + 1) * cfg.state_every
            print(f"      step {s.step:6d}: state saved to {state_path}", flush=True)
        b = np.random.choice(tr, size=min(cfg.batch, len(tr)), replace=False)
        g = int(np.random.randint(48))
        sh = np.random.randint(0, n, size=3)
        t_step = time.perf_counter()
        xb, yb = oct_a.apply(X[b], Y[b] if with_labels else None, g)
        xb = starts.shifted(xb, sh)
        if with_labels:
            yb = starts.shifted(yb, sh)
        w0 = sstate.start_for(arm, xb, b, g, sh, oct_u, s.step) if sstate else None
        opt.zero_grad(set_to_none=True)
        weight = None
        if with_energy:
            S_b = S_all[torch.as_tensor(b, device=dev)][:, perms[g]]
            out = arm(xb, K=K, w0=w0, residual=True, A_at=None if with_labels else ())
            LE = losses.energy_term(out, S_b, wk)
        if with_labels:
            if not with_energy:
                out = arm(xb, K=K)
            mse = losses.data_term(out["A"], (yb - ym) / ys, ym, ys, wk)
            loss = mse
            if cfg.loss == "labels-energy-adaptive":
                if s.step % cfg.balance_every == 0 or s.lam is None:
                    first = s.start_scales is None
                    if first:
                        gd, ge = balance.grad_norm(mse, pars), balance.grad_norm(LE, pars)
                        ratio = float(gd / ge.clamp_min(1e-30))
                    s.lam = balance.gradnorm_update(s.lam, mse, LE, pars, BALANCE_ALPHA, BALANCE_CAP)
                    if first:
                        s.start_scales = dict(D=float(mse), Pn=float(LE), grad_D=float(gd), grad_Pn=float(ge), ratio=ratio, lam_first=float(s.lam))
                weight = balance.warmup(s.lam, s.step, cfg.balance_warmup)
            elif cfg.loss == "labels-energy-fixed":
                weight = balance.warmup(cfg.lambda_f, s.step, cfg.balance_warmup)
            if weight is not None:
                loss = mse + weight * LE
            push(s.mse_log, float(mse.detach()), cfg.val_every)
        else:
            loss = LE
        if with_energy:
            push(s.e_log, float(LE.detach()), cfg.val_every)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(pars, CLIP)
        if torch.isfinite(gn):
            opt.param_groups[0]["lr"] = schedule.applied_lr(s.base, s.step + 1, s.t0, cfg.warmup_steps)
            opt.step()
            s.clipped += int(gn > CLIP)
            s.skipped = 0
        else:
            s.nonfinite += 1
            s.skipped += 1
        s.step_s.append(time.perf_counter() - t_step)
        push(s.losses, float(loss.detach()), cfg.val_every)
        s.step += 1
        if s.skipped >= SKIP_REWIND:
            if s.rewinds >= cfg.max_rewinds:
                stop, stop_reason = True, "diverged"
                emit(dict(step=s.step, event="stop", reason=stop_reason, skipped=s.skipped, rewinds=s.rewinds, best=s.best, best_step=s.best_step))
                print(f"      step {s.step:6d}: {s.skipped} skipped steps in a row and the {s.rewinds} rewinds are used up; the run stops as diverged", flush=True)
                continue
            lr = checkpoint.rewind(arm, opt, plateau, s)
            s.lam, s.bad = s.best_lam, 0
            s.rewinds += 1
            s.rewinds_skipped += 1
            emit(dict(step=s.step, event="rewind", cause="skipped", skipped=s.skipped, best=s.best, best_step=s.best_step, lr=lr, t0=s.t0))
            print(f"      step {s.step:6d}: {s.skipped} skipped steps in a row; rewound to best (step {s.best_step}), base rate now {lr:.2e} ({s.rewinds}/{cfg.max_rewinds})", flush=True)
            s.skipped = 0
            continue
        if s.step % cfg.val_every == 0:
            v, res = validate()
            fire, cause = False, ""
            if s.rewinds < cfg.max_rewinds:
                if with_labels:
                    fire, cause = (not np.isfinite(v) or v > GUARD * s.best), "validation"
                else:
                    fire, cause = energy.e_guard(v, res, s.lowest_res)
            extra = {} if res is None else dict(residual=res, lowest_residual=s.lowest_res)
            if fire:
                lr = checkpoint.rewind(arm, opt, plateau, s)
                s.lam = s.best_lam
                s.rewinds += 1
                emit(dict(step=s.step, event="rewind", cause=cause, val=v, best=s.best, best_step=s.best_step, lr=lr, t0=s.t0, **extra))
                print(f"      step {s.step:6d}: val {v:.4g} ({cause}) against best {s.best:.4g}; rewound to best, base rate now {lr:.2e} ({s.rewinds}/{cfg.max_rewinds})", flush=True)
                s.bad, s.skipped = 0, 0
                continue
            if res is not None and np.isfinite(res):
                s.lowest_res = min(s.lowest_res, res)
            s.base = plateau.step(v, s.base)
            if improved(v, s.best):
                s.best, s.bad, s.best_step = v, 0, s.step
                s.best_state = clone_state(arm)
                s.best_opt, s.best_plateau, s.best_base, s.best_lam = copy.deepcopy(opt.state_dict()), plateau.state_dict(), s.base, s.lam
            else:
                s.bad += cfg.val_every
            emit(dict(step=s.step, val=v, best=s.best, lr=s.base, loss=float(np.mean(s.losses)), mse=float(np.mean(s.mse_log)) if s.mse_log else None,
                      lam=None if s.lam is None else float(s.lam), **extra, **({"energy": float(np.mean(s.e_log))} if s.e_log else {}), **(sstate.trace_values() if sstate else {})))
            if s.step % 500 == 0:
                print(f"      step {s.step:6d}/{cfg.steps}  val {v:.4f}  best {s.best:.4f}  base rate {s.base:.2e}  "
                      f"{(s.secs_before + time.time() - t_train) / 60:.1f} min elapsed, {s.step_s[-1] * 1000:.0f} ms per step", flush=True)
            stop_reason = schedule.stop_reason(cfg, s)
            stop = stop_reason is not None
    secs = s.secs_before + time.time() - t_train
    if s.step == cfg.steps and stop_reason is None:
        checkpoint.save_state(state_path, cfg, arm, opt, plateau, s, dev, secs)
        print(f"      step {s.step:6d}: state saved to {state_path}", flush=True)
    final_state = clone_state(arm)
    arm.load_state_dict(s.best_state)
    Kt = (1,) if cfg.architecture == models.FNO_1_PASS else FINAL_K
    errors = None
    if with_labels:
        errors = {name: {str(k): evaluate_fn(arm, X, Y, ids, k, cfg.val_batch) for k in Kt} for name, ids in (("val", va), ("test", te)) if len(ids)}
    else:
        errors = {"val": {str(k): float(evaluate_fn(arm, vdata, k, batch=cfg.val_batch)["V_E"]) for k in Kt}}
    if cfg.architecture in models.FNO_ARMS:
        cin, cout = (21, 36) if cfg.architecture == models.FNO_1_PASS else (57, 18)
        macs, macs_fft = fno.fno_macs(**stats["fno"], cin=cin, cout=cout, n=n)
        if cfg.architecture in models.FNO_STEP_ARMS:
            macs = models.core_macs(models.build_arm(cfg.architecture, stats).net, stats, n)
    else:
        macs = models.count_macs(models.build_arm(cfg.architecture, stats).net, (1, 57, n, n, n))
    sm = np.array(s.step_s)
    timed = sm[10:] if len(sm) > 20 else sm
    summary = dict(
        name=cfg.name, loss=cfg.loss, architecture=cfg.architecture, data_set=cfg.data_set, material=cfg.material, seed=cfg.seed, steps=s.step, params=models.count_params(arm),
        macs_per_pass=macs, train_K=K, secs=secs, best_step=s.best_step, stop_reason=stop_reason, rewinds=s.rewinds, rewinds_skipped=s.rewinds_skipped, nonfinite=s.nonfinite, clipped=s.clipped,
        base_rate=s.base, val_init=s.val_init, errors=errors, lambda_f=cfg.lambda_f, lambda_g_last=None if s.lam is None or cfg.loss != "labels-energy-adaptive" else float(s.lam),
        start_scales=s.start_scales, seeds=dict(train=[lists["train"][0], lists["train"][-1]], val=[lists["val"][0], lists["val"][-1]], test=[lists["test"][0], lists["test"][-1]] if len(te) else None),
        step_seconds=dict(median=float(np.median(timed)), mean=float(timed.mean())), load_seconds=t_device - t_start, device=str(dev),
        resumed_from_step=None if resumed is None else resumed["step"],
        versions=dict(torch=torch.__version__, python=platform.python_version(), numpy=np.__version__))
    if cfg.architecture in models.FNO_ARMS:
        summary.update(fno=stats["fno"], macs_fft_estimate=macs_fft)
    if sstate:
        summary.update(sstate.summary())
    torch.save(dict(state=s.best_state, final_state=final_state, arm=cfg.architecture, loss=cfg.loss, seed=cfg.seed, best_step=s.best_step, stats=stats, train_K=K,
                    config=vars(cfg), versions=summary["versions"]), ckpt)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(config):
    s = train(config)
    print(f"{s['name']}: {s['steps']} steps in {s['secs']:.1f} s, step {1000 * s['step_seconds']['median']:.1f} ms (median), {s['errors']['val']}")
    return exit_code(s)
