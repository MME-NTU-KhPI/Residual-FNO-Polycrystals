"""Yield points of the final model and of the FFT-based solver on new volumes (Section 5.5 and Table 8 of the paper).

    uv run yield_points --volumes data/application/copper --first 50400 --count 100 \
        --checkpoint checkpoints/copper-fno-4-step-labels-energy-fixed-s0.pt --out outputs/yield_points

Each volume file sve_<seed>.hdf5 holds the grain of every voxel, the orientation of every grain and the tensor A of the solver (datasets voxels, quat, C_grain and A). The tensor of the model
comes from the weight file (four correction steps in float64) or from files pred_<seed>.npz with the dataset A (--predictions FOLDER). For each of 120 load directions Sigma, a method turns
Sigma into the macroscopic strain E = <A>^-1 Sigma, the stress of each voxel is A E, and the resolved shear stress is taken on the 12 slip systems of the own grain of the voxel. The yield factor
is eta = 1 / (largest resolved shear stress over the voxels), the critical voxel is the first voxel of the largest, and the yield point is the stress at that voxel times eta.

The output folder gets yield_points.npz (eta, critical voxel and yield point of both methods) and table_8.json (the rows of Table 8). The rows of the kernel density model need the package
MatViz3D-Yield (https://github.com/MME-NTU-KhPI/MatViz3D-Yield); without it the other rows are printed and the package is named as missing.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

from src.data.corpus import quat_to_matrix

PERM = (0, 1, 2, 4, 5, 3)
FCC_12 = (((1, 1, 1), (0, -1, 1)), ((1, 1, 1), (1, 0, -1)), ((1, 1, 1), (-1, 1, 0)), ((-1, 1, 1), (0, -1, 1)), ((-1, 1, 1), (1, 0, 1)), ((-1, 1, 1), (1, 1, 0)),
          ((1, -1, 1), (0, 1, 1)), ((1, -1, 1), (1, 0, -1)), ((1, -1, 1), (1, 1, 0)), ((1, 1, -1), (0, -1, -1)), ((1, 1, -1), (1, 0, 1)), ((1, 1, -1), (-1, 1, 0)))
FACE_OFFSETS = ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
N_LOADS, LOAD_SEED, QUERY_SEED, SPLIT_SEED, N_QUERY = 120, 28, 2802, 2803, 200
HALVINGS = {"own": 5, "neighbors": 20}
RADII = {"own": ((1.4, 0.002, 551), (2.55, 0.05, 30)), "neighbors": ((1.4, 0.002, 301), (2.05, 0.05, 40))}
EPS_TAU, CHUNK = 1e-9, 2048


def slip_systems():
    """(planes, directions): the unit normals and the unit slip directions, both (12, 3), of the 12 systems {111}<110> in crystal axes."""
    planes = np.array([p for p, _ in FCC_12], dtype=np.float64)
    directions = np.array([d for _, d in FCC_12], dtype=np.float64)
    planes /= np.linalg.norm(planes, axis=1, keepdims=True)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return planes, directions


def schmid_tensors(quat):
    """(G, 12, 6): the Schmid tensors of the 12 systems of each grain in the global frame, for the grain orientations quat (G, 4). Components xx, yy, zz, yz, xz, xy with sqrt 2 on the shear,
    so that the dot product of a stress in this order (Mandel) with a tensor is the resolved shear stress."""
    planes, directions = slip_systems()
    rotations = np.transpose(np.stack([quat_to_matrix(q) for q in quat]), (0, 2, 1))
    n = np.einsum("gji,mj->gmi", rotations, planes)
    m = np.einsum("gji,mj->gmi", rotations, directions)
    inverse_sqrt2 = 1.0 / np.sqrt(2.0)
    tensors = np.empty(n.shape[:-1] + (6,))
    tensors[..., 0] = n[..., 0] * m[..., 0]
    tensors[..., 1] = n[..., 1] * m[..., 1]
    tensors[..., 2] = n[..., 2] * m[..., 2]
    tensors[..., 3] = (n[..., 1] * m[..., 2] + n[..., 2] * m[..., 1]) * inverse_sqrt2
    tensors[..., 4] = (n[..., 0] * m[..., 2] + n[..., 2] * m[..., 0]) * inverse_sqrt2
    tensors[..., 5] = (n[..., 0] * m[..., 1] + n[..., 1] * m[..., 0]) * inverse_sqrt2
    return tensors


def deviatoric_basis():
    """(5, 6): the orthonormal basis of the deviatoric Mandel vectors (xx, yy, zz, xy, yz, xz) of the paper."""
    e = np.zeros((5, 6))
    e[0, :2] = [1, -1]
    e[0] /= np.sqrt(2.0)
    e[1, :3] = [1, 1, -2]
    e[1] /= np.sqrt(6.0)
    e[2, 3] = e[3, 4] = e[4, 5] = 1
    return e


def random_directions(count=N_LOADS, seed=LOAD_SEED):
    """(count, 6) unit deviatoric directions Sigma in Mandel order, drawn uniformly on the unit sphere of the deviatoric stresses with a fixed seed."""
    z = np.random.default_rng(seed).standard_normal((count, 5))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return z @ deviatoric_basis()


def pi_plane_directions(count=N_LOADS, step=3.0):
    """(count, 6) unit directions Sigma = diag(s1, s2, s3) without shear parts at the angles 0, step, ... degrees in the pi-plane, measured from the axis (s1 - s2) / sqrt 2 towards the axis (2 s3 - s1 - s2) / sqrt 6."""
    theta = np.radians(step * np.arange(count))
    x, y = np.cos(theta), np.sin(theta)
    s3 = y * np.sqrt(2.0 / 3.0)
    out = np.zeros((count, 6))
    out[:, 0], out[:, 1], out[:, 2] = (-s3 + x * np.sqrt(2.0)) / 2.0, (-s3 - x * np.sqrt(2.0)) / 2.0, s3
    return out


def stress_field(A, loads):
    """(<A>, sigma): the mean of A (n, n, n, 6, 6) and the stress (n^3, 6, L) of every voxel for the loads (L, 6), sigma = A E with E = <A>^-1 Sigma, in the order xx, yy, zz, yz, xz, xy."""
    Af = np.asarray(A, dtype=np.float64).reshape(-1, 6, 6)
    if not np.isfinite(Af).all():
        raise ValueError("the tensor A is not finite")
    ceff = Af.mean(0)
    return ceff, (Af[:, list(PERM), :].reshape(-1, 6) @ np.linalg.solve(ceff, np.asarray(loads, dtype=np.float64).T)).reshape(-1, 6, len(loads))


def candidate_grains(voxels, rule):
    """(n^3, c) grain indices whose slip systems are tried at each voxel: the own grain (c = 1), or the own grain and the grains of the six face neighbors clipped at the faces of the cell (c = 7)."""
    if rule == "own":
        return voxels.reshape(-1, 1).astype(np.int64)
    shape = np.array(voxels.shape)
    index = np.stack(np.meshgrid(*(np.arange(s) for s in shape), indexing="ij"), -1).reshape(-1, 3)
    return np.stack([voxels[tuple(np.clip(index + o, 0, shape - 1).T)] for o in FACE_OFFSETS], 1).astype(np.int64)


def peak_shear(sigma, T, grains):
    """(n^3, L): the largest resolved shear stress at each voxel and load over the slip systems of the candidate grains (n^3, c); T is (G, 12, 6)."""
    best = np.zeros((len(grains), sigma.shape[2]))
    for c in range(grains.shape[1]):
        tau = np.empty_like(best)
        for s in range(0, len(grains), CHUNK):
            sl = slice(s, s + CHUNK)
            tau[sl] = np.abs(np.matmul(T[grains[sl, c]], sigma[sl])).max(axis=1)
        best = np.where(tau > best, tau, best)
    return best


def yield_points(A, loads, T, voxels, rule="own"):
    """(eta, voxel, point): for each load of `loads` the yield factor eta = 1 / (largest resolved shear stress), the flat index of the critical voxel (the first of the largest) and the yield point (L, 6)
    in the order xx, yy, zz, yz, xz, xy; the critical resolved shear stress is 1."""
    _, sigma = stress_field(A, loads)
    tau = peak_shear(sigma, T, candidate_grains(voxels, rule))
    cols = np.arange(tau.shape[1])
    voxel = np.argmax(tau, axis=0)
    peak = tau[voxel, cols]
    if not (np.isfinite(peak).all() and (peak > EPS_TAU).all()):
        raise ValueError("a load gives no resolved shear stress above zero")
    eta = 1.0 / peak
    return eta, voxel, sigma[voxel, :, cols] * eta[:, None]


def radius(point):
    """The norm of the deviatoric part of yield points (..., 6) in the order xx, yy, zz, yz, xz, xy."""
    p = np.array(point, dtype=np.float64)
    p[..., :3] -= p[..., :3].mean(-1, keepdims=True)
    return np.linalg.norm(p, axis=-1)


def sums(P, R):
    """(sum |P - R|^2, sum |R|^2) in float64 of a predicted tensor P and the tensor R of the solver."""
    P, R = np.asarray(P, dtype=np.float64), np.asarray(R, dtype=np.float64)
    return float(((P - R) ** 2).sum()), float((R ** 2).sum())


def comparison_rows(eta_sol, eta_net, voxel_sol, voxel_net, point_sol, point_net, num, den):
    """The rows of Table 8 that need no density model. The yield factors and voxels are (V, L), the points (V, L, 6), num and den the lists of `sums` of the volumes."""
    d = 100 * np.abs(eta_net / eta_sol - 1)
    signed = 100 * (eta_net / eta_sol - 1)
    scatter = 100 * np.median(np.std(eta_sol, axis=0, ddof=1) / np.mean(eta_sol, axis=0))
    r_sol, r_net = radius(point_sol), radius(point_net)

    def largest(q):
        return float(100 * np.abs(np.percentile(r_net, q, axis=0) / np.percentile(r_sol, q, axis=0) - 1).max())
    return {"pooled_error_percent": 100 * math.sqrt(sum(num) / sum(den)), "median_abs_d_percent": float(np.median(d)), "p95_abs_d_percent": float(np.percentile(d, 95)),
            "max_abs_d_percent": float(d.max()), "median_d_percent": float(np.median(signed)), "scatter_eta_percent": float(scatter),
            "max_median_radius_difference_percent": largest(50), "max_tail_radius_difference_percent": max(largest(5), largest(95)),
            "same_voxel": int((voxel_sol == voxel_net).sum()), "points": int(eta_sol.size)}


def halvings(volumes, count):
    """The first `count` random splits of the positions 0 to volumes - 1 into two sorted halves A and B, from default_rng(2803): the permutations of one stream, the first half as A and the rest as B."""
    rng = np.random.default_rng(SPLIT_SEED)
    out = []
    for _ in range(count):
        perm = rng.permutation(volumes)
        out.append({"A": sorted(int(v) for v in perm[:volumes // 2]), "B": sorted(int(v) for v in perm[volumes // 2:])})
    return out


def query_states(rule):
    """(N, 6) stress states in the order xx, yy, zz, yz, xz, xy: 200 random deviatoric directions times the radii of the rule, in units of the critical resolved shear stress."""
    directions = random_directions(N_QUERY, QUERY_SEED)[:, list(PERM)]
    (a0, da, na), (b0, db, nb) = RADII[rule]
    radii = np.concatenate([np.round(a0 + da * np.arange(na), 3), np.round(b0 + db * np.arange(nb), 3)])
    return (directions[:, None, :] * radii[None, :, None]).reshape(-1, 6)


def density_rows(point_sol, point_net, rule):
    """The rows of Table 8 of the kernel density model of MatViz3D-Yield: Q_h of each halving of the volumes (V, L, 6 are the yield points of both methods), or None when the package is missing."""
    try:
        from mvyield.model.bundle import YieldPointSet
        from mvyield.model.registry import load_estimator
        from mvyield.pipeline.build_model import build_model
        from mvyield.settings import ModelConfig
    except ImportError:
        return None
    config = ModelConfig(methods=("kde_slice",), primary="kde_slice", convention="mandel_xy_last", deviatoric=True, normalise=False,
                         kde_slice=dict(mode="polar", kappa=20.0, tau_floor=1 / 75, top_k=4096, batch_size=400, censor=False, min_eff_n=15.0, p_low=0.75))
    queries = query_states(rule)

    def probability(points, index):
        sigma = points[index].reshape(-1, 6)
        bundle = build_model(YieldPointSet(sigma, np.repeat(index, points.shape[1]).astype(np.int32)), config, calibrate=False)
        estimator = load_estimator("kde_slice", bundle.transform.forward(bundle.points.sigma6), bundle.params["kde_slice"])
        return np.asarray(estimator.evaluate(bundle.transform.forward(queries)).probability, dtype=np.float64)

    def difference(P1, P2):
        return float(np.abs(P1 - P2).max())

    q = []
    for h in halvings(len(point_sol), HALVINGS[rule]):
        sol = {w: probability(point_sol, np.array(h[w])) for w in h}
        net = {w: probability(point_net, np.array(h[w])) for w in h}
        d_ref, d_net = difference(sol["A"], sol["B"]), max(difference(net[w], sol[w]) for w in h)
        q.append(d_net / d_ref)
    return {"halvings": len(q), "Q": q, "median_Q": float(np.median(q)), "range_Q": [min(q), max(q)], "at_most_1": int(sum(x <= 1 for x in q))}


def read_volume(folder, seed):
    with h5py.File(Path(folder) / f"sve_{seed}.hdf5", "r") as f:
        return {k: f[k][...] for k in ("voxels", "quat", "C_grain", "A")}


def model_tensors(a):
    """A function seed, volume -> the tensor A (n, n, n, 6, 6) of the model: read from pred_<seed>.npz or predicted with the weight file."""
    if a.predictions:
        def read(seed, volume):
            with np.load(Path(a.predictions) / f"pred_{seed}.npz") as z:
                return z["A"].astype(np.float64)
        return read
    from src.inference.kstep import load_arm, predict
    arm = load_arm(a.checkpoint)[0]
    return lambda seed, volume: predict(arm, volume["C_grain"][volume["voxels"]], a.steps)


def label(name, value):
    return f"{name:<94}{value}"


ROWS = (("Pooled relative error of the model, %", "pooled_error_percent"), ("Median of |d|, %", "median_abs_d_percent"), ("95th percentile of |d|, %", "p95_abs_d_percent"),
        ("Largest |d|, %", "max_abs_d_percent"), ("Median of d, %", "median_d_percent"), ("Scatter of eta between the volumes, %", "scatter_eta_percent"),
        ("Largest difference of the median radius in a load direction, %", "max_median_radius_difference_percent"),
        ("Largest difference of the 5th or the 95th percentile of the radius in a load direction, %", "max_tail_radius_difference_percent"))


def show(rows, density):
    for name, key in ROWS:
        print(label(name, f"{rows[key]:#.4g}"))
    print(label(f"Yield points in the same voxel, of {rows['points']:,}", f"{rows['same_voxel']:,}"))
    if density is None:
        print("The rows of Q_h are missing: the package MatViz3D-Yield (mvyield) is not installed.")
        return
    print(label("Median of Q_h, kernel density model", f"{density['median_Q']:#.4g}"))
    print(label("Range of Q_h", f"{density['range_Q'][0]:#.4g} to {density['range_Q'][1]:#.4g}"))
    print(label(f"Halvings with Q_h <= 1, of {density['halvings']}", density["at_most_1"]))


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volumes", required=True, help="folder with the files sve_<seed>.hdf5 (datasets voxels, quat, C_grain and A)")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="weight file of the model")
    source.add_argument("--predictions", help="folder with the files pred_<seed>.npz (dataset A) of the model")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--first", type=int, default=50400, help="seed of the first volume (default 50400)")
    ap.add_argument("--count", type=int, default=100, help="number of volumes (default 100)")
    ap.add_argument("--steps", type=int, default=4, help="correction steps of the model with --checkpoint (default 4)")
    ap.add_argument("--directions", choices=("random", "pi-plane"), default="random", help="120 random directions (Table 8) or 120 directions at 3 degrees in the pi-plane; Q_h only for the random ones")
    ap.add_argument("--rule", choices=("own", "neighbors"), default="own", help="slip systems of the own grain (Table 8) or also of the six face neighbors")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    loads = random_directions() if a.directions == "random" else pi_plane_directions()
    seeds = list(range(a.first, a.first + a.count))
    predict_tensor = model_tensors(a)
    names = [f"{key}_{method}" for key in ("eta", "voxel", "point") for method in ("sol", "net")]
    results = {name: [] for name in names}
    num, den = [], []
    for seed in seeds:
        volume = read_volume(a.volumes, seed)
        A_net = predict_tensor(seed, volume)
        T = schmid_tensors(volume["quat"])
        for method, A in (("sol", volume["A"].astype(np.float64)), ("net", A_net)):
            for key, value in zip(("eta", "voxel", "point"), yield_points(A, loads, T, volume["voxels"], a.rule)):
                results[f"{key}_{method}"].append(value)
        n, d = sums(A_net, volume["A"])
        num.append(n)
        den.append(d)
        print(f"seed {seed}: median eta {np.median(results['eta_sol'][-1]):.4f} (solver) {np.median(results['eta_net'][-1]):.4f} (model)", flush=True)
    results = {key: np.stack(value) for key, value in results.items()}
    rows = comparison_rows(*(results[name] for name in names), num, den)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "yield_points.npz", seeds=np.array(seeds), directions=loads, **results)
    density = density_rows(results["point_sol"], results["point_net"], a.rule) if a.directions == "random" else None
    (out / "table_8.json").write_text(json.dumps(dict(rule=a.rule, directions=a.directions, first=a.first, count=a.count, rows=rows, density=density), indent=1) + "\n")
    show(rows, density)
    return 0


if __name__ == "__main__":
    sys.exit(main())
