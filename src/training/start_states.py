"""The start states of the training (Table 7, row 7): the training on the states of the iteration.

With `start_states: true`, from the training step `FROM_STEP` + 1 on, each volume of a batch starts its K learned steps, with the gradient, from the uniform strain (probability 1/2), from the
network's own state after j learned steps (1/4; one j for each batch, uniform on 1 to 12; no gradient) or from the iterate of the finite-element solver after n iterations (1/4; one n for each
volume, uniform on 1 to 5). The loss is the one of the run without start states. No gradient flows into a start state (truncated backpropagation).

  draw_starts(gen, batch)       the kinds (0 uniform, 1 own, 2 solver), j and the n of each volume, from a NumPy generator
  start_generator(seed)         the separate generator, `np.random.default_rng([seed, 26])`: the draws leave the generators of the trainer (batch, symmetry, shift, network) alone, so that a run
                                of a seed draws the same batches, symmetries and shifts as the run without start states of that seed
  own_states(arm, x, j)         the states after j learned steps of the volumes x and their pooled relative force residual rho, in evaluation mode and without a graph
  needs_fallback(w, rho)        True where a state is not finite or its rho is not finite or above 1: that volume starts from the uniform strain
  SolverStore                   the solver iterates n = 1 to 5 of the training volumes on the device, written by `tools/data_generation/solver_states.py`
  node_action(oct_u, w, g)      the cube symmetry g on a field of the nodes, 18 channels: the flip of the voxel action and, for a flipped axis, the roll of one node
  make_start(...)               the start state of one batch: (w0 or None when every volume starts from the uniform strain, the counts of the kinds, the number of fallbacks)
  StartStates                   the draws of one run, their counts and their part of the saved state
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src import settings
from src.solvers.fem import element_torch

FROM_STEP = 1000
J_MAX, N_MAX = 12, 5
GENERATOR_TAG = 26
UNIFORM, OWN, SOLVER = 0, 1, 2
KINDS = ("uniform", "own", "solver")
MANIFEST = "manifest.json"
ARRAYS = [f"n{k}" for k in range(1, N_MAX + 1)]
FOLDER = "solver-states"


def start_generator(seed):
    """The NumPy generator of the start draws of a run of this seed: a separate stream from the pair (seed, 26)."""
    return np.random.default_rng([int(seed), GENERATOR_TAG])


def draw_starts(gen, batch):
    """(kinds (batch,), j, n (batch,)): the kind of each volume (UNIFORM with 1/2, OWN with 1/4, SOLVER with 1/4), the depth j of the own states of the batch (uniform on 1 to J_MAX) and the iteration n
    of the solver state of each volume (uniform on 1 to N_MAX). Three draws, in this order, whatever the kinds are."""
    code = gen.integers(0, 4, size=batch)
    kinds = np.where(code < 2, UNIFORM, np.where(code == 2, OWN, SOLVER))
    j = int(gen.integers(1, J_MAX + 1))
    n = gen.integers(1, N_MAX + 1, size=batch)
    return kinds, j, n


def shifted(x, sh):
    """x (B, C, n, n, n) rolled by `sh` voxels along the three spatial axes (a node field rolls like a voxel field)."""
    return torch.roll(x, tuple(int(s) for s in sh), (2, 3, 4))


def node_action(oct_u, w, g):
    """The cube symmetry g on a field of the nodes w (B, 18, n, n, n), `oct_u` = `Octahedral(head="ustar")`. A voxel field flips as i -> n - 1 - i and a field on the lowest-corner nodes as i -> n - i (mod n), so the
    flipped axes are also rolled by one node; the permutation of the axes needs no shift."""
    inv, flips, _, MY = oct_u.ops[g]
    ax = [2 + k for k in flips]
    perm = [0, 1] + [2 + k for k in inv]
    if ax:
        w = torch.roll(torch.flip(w, ax), (1,) * len(ax), ax)
    w = w.permute(perm).contiguous()
    return torch.einsum("ij,bjxyz->bixyz", MY.to(w.dtype), w)


@torch.no_grad()
def own_states(arm, x, j):
    """(w, rho): the states w (B, 18, n, n, n) of the volumes x (B, 21, n, n, n) after j learned steps of the network from the uniform strain, and rho (B,) float64, the relative force residual
    |b - K w| / |b| over the nodes, the three components and the six load cases of the volume together. The forward runs in evaluation mode (the dropout does nothing, no generator is used), under no_grad."""
    was = arm.training
    arm.eval()
    try:
        out = arm(x, K=j, residual=True, A_at=[])
        b = arm.element(x).rhs(element_torch.c21_to_c6(x))
    finally:
        arm.train(was)
    bn = (b.reshape(b.shape[0], 3, 6, -1) ** 2).sum((1, 3)).double()
    rho = ((out["rr"][-1].double() * bn).sum(1) / bn.sum(1)).sqrt()
    return out["w"][-1], rho


def needs_fallback(w, rho):
    """(B,) bool: True where the state is not finite or rho is not finite or lies above 1 (a state farther from balance than the uniform strain): that volume starts from the uniform strain."""
    finite = torch.isfinite(w).reshape(w.shape[0], -1).all(1)
    return ~(finite & torch.isfinite(rho) & (rho <= 1.0))


def default_directory(data_set, material):
    """The folder of the solver states of a data set and a material."""
    return settings.OUTPUTS / FOLDER / data_set / material


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class SolverStore:
    """The solver iterates n = 1 to N_MAX of the training volumes, `states` (V, N_MAX, 18, n, n, n) float32 on one device, in the order of the training seed list."""

    def __init__(self, states):
        if states.dim() != 6 or states.shape[1] != N_MAX or states.shape[2] != 18 or not states.shape[3] == states.shape[4] == states.shape[5]:
            raise ValueError(f"the solver states have the shape {tuple(states.shape)}, not (volumes, {N_MAX}, 18, n, n, n)")
        self.states = states

    @property
    def grid(self):
        return self.states.shape[-1]

    def to(self, device):
        return SolverStore(self.states.to(device))

    def take(self, idx, n):
        """(m, 18, n, n, n): the iterate n[i] (1 to N_MAX) of the training volume idx[i], for the integer arrays idx and n."""
        dev = self.states.device
        return self.states[torch.as_tensor(np.asarray(idx), device=dev), torch.as_tensor(np.asarray(n) - 1, device=dev)]

    @classmethod
    def load(cls, directory, seeds, device, expect=None):
        """The store of the folder `directory` for the training seeds `seeds`, checked against its manifest: the seed list, the names of the arrays, the md5 of every state file and the entries of
        the dict `expect` (the data set and the material of the run) that the manifest has to hold. SystemExit with a message that names the fault."""
        directory = Path(directory)
        try:
            manifest = json.loads((directory / MANIFEST).read_text())
        except (OSError, ValueError):
            raise SystemExit(f"the manifest {directory / MANIFEST} of the solver states cannot be read: make the states with tools/data_generation/solver_states.py") from None
        seeds = [int(s) for s in seeds]
        if manifest.get("seeds") != seeds:
            raise SystemExit(f"the seeds of the manifest {directory / MANIFEST} are not the training seeds {seeds[0]} to {seeds[-1]} ({len(seeds)} volumes)")
        if manifest.get("arrays") != ARRAYS:
            raise SystemExit(f"the arrays of the manifest {directory / MANIFEST} are not {ARRAYS}")
        for key, want in (expect or {}).items():
            if manifest.get(key) != want:
                raise SystemExit(f"the solver states of {directory} are for the {key} {manifest.get(key)!r}, this run has {want!r}")
        states = None
        for i, seed in enumerate(seeds):
            path = directory / f"state_{seed}.npz"
            if file_md5(path) != manifest["md5"].get(str(seed)):
                raise SystemExit(f"the md5 of {path} is not the md5 of the manifest")
            with np.load(path) as z:
                rows = np.stack([z[name] for name in ARRAYS])
            if states is None:
                states = torch.empty((len(seeds),) + rows.shape, dtype=torch.float32)
            states[i] = torch.from_numpy(rows)
        if not bool(torch.isfinite(states).all()):
            raise SystemExit(f"a solver state under {directory} is not finite")
        return cls(states.to(device))


def make_start(arm, xb, b, g, sh, oct_u, store, gen):
    """The start state of one batch of the augmented volumes xb (B, 21, n, n, n) that are the training volumes `b` acted on by the cube symmetry g and shifted by `sh`: (w0, counts, fallbacks).
    w0 is (B, 18, n, n, n), zero for a volume that starts from the uniform strain, or None when every volume does; counts holds the volumes drawn for each kind (an own state that fell back counts as own);
    fallbacks is the number of own states that fell back to the uniform strain."""
    kinds, j, n = draw_starts(gen, len(b))
    counts = [int((kinds == k).sum()) for k in range(3)]
    w0 = torch.zeros((xb.shape[0], 18) + tuple(xb.shape[2:]), dtype=xb.dtype, device=xb.device)
    used, fallbacks = False, 0
    own = np.flatnonzero(kinds == OWN)
    if own.size:
        w, rho = own_states(arm, xb[torch.as_tensor(own, device=xb.device)], j)
        bad = needs_fallback(w, rho)
        fallbacks = int(bad.sum())
        keep = torch.nonzero(~bad).flatten()
        if keep.numel():
            w0[torch.as_tensor(own, device=xb.device)[keep]] = w[keep].to(w0.dtype)
            used = True
    solver = np.flatnonzero(kinds == SOLVER)
    if solver.size:
        w0[torch.as_tensor(solver, device=xb.device)] = shifted(node_action(oct_u, store.take(np.asarray(b)[solver], n[solver]).to(w0.dtype), g), sh)
        used = True
    return (w0 if used else None), counts, fallbacks


class StartStates:
    """The start states of one run: the generator of the draws, the store of the solver states and the counts of the kinds."""

    def __init__(self, seed, store):
        self.gen = start_generator(seed)
        self.store = store
        self.totals, self.fallbacks = [0, 0, 0], 0
        self.window, self.window_fallbacks = [0, 0, 0], 0

    def start_for(self, arm, xb, b, g, sh, oct_u, step):
        """The start state of the batch of the training step number `step` + 1 (None: every volume starts from the uniform strain)."""
        if step < FROM_STEP:
            return None
        w0, counts, fallbacks = make_start(arm, xb, b, g, sh, oct_u, self.store, self.gen)
        for i, c in enumerate(counts):
            self.totals[i] += c
            self.window[i] += c
        self.fallbacks += fallbacks
        self.window_fallbacks += fallbacks
        return w0

    def trace_values(self):
        """The counts of the start kinds and of the fallbacks since the last trace row."""
        extra = dict(starts=list(self.window), fallbacks=self.window_fallbacks)
        self.window, self.window_fallbacks = [0, 0, 0], 0
        return extra

    def summary(self):
        return dict(start_counts=dict(zip(KINDS, self.totals)), start_fallbacks=self.fallbacks)

    def state_dict(self):
        return dict(gen=self.gen.bit_generator.state, totals=list(self.totals), fallbacks=self.fallbacks, window=list(self.window), window_fallbacks=self.window_fallbacks)

    def load_state_dict(self, d, dev):
        self.gen.bit_generator.state = d["gen"]
        self.totals, self.fallbacks = list(d["totals"]), d["fallbacks"]
        self.window, self.window_fallbacks = list(d["window"]), d["window_fallbacks"]
