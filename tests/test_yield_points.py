"""The yield points of the application (Table 9): slip systems, a single crystal with a known Schmid factor, the scaling by the yield factor, the rows of the comparison and the tool end to end, on synthetic volumes."""
import json
import sys

import h5py
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.data import microstructure as ms
from src.data.corpus import quat_to_matrix
from src.solvers.fem import fft_solver as fs
from tools.application import yield_points as yp

C4_CU = ms.cubic_stiffness()
SQ2 = np.sqrt(2.0)


def crystal(g):
    """The Mandel stiffness of copper in a crystal that the matrix g turns into the global frame (as `C_grain` is built)."""
    return ms.to_mandel4(np.einsum('pi,qj,rk,sl,ijkl->pqrs', g, g, g, g, C4_CU))


def random_quats(count, seed):
    q = Rotation.random(count, random_state=seed).as_quat()
    return q[:, [3, 0, 1, 2]]


def tensor(v):
    """The symmetric 3 x 3 tensor of a Mandel vector in the order xx, yy, zz, yz, xz, xy."""
    return np.array([[v[0], v[5] / SQ2, v[4] / SQ2], [v[5] / SQ2, v[1], v[3] / SQ2], [v[4] / SQ2, v[3] / SQ2, v[2]]])


def our_to_tensor(v):
    """The symmetric 3 x 3 tensor of a Mandel vector in the order xx, yy, zz, xy, yz, xz."""
    return tensor(np.asarray(v)[list(yp.PERM)])


def brute_force_peak(sigma_tensor, g):
    """The largest |n . sigma . m| over the 12 systems of a crystal turned by g, with the systems of the table written as plain vectors."""
    planes, directions = yp.slip_systems()
    return max(abs((g @ n) @ sigma_tensor @ (g @ m)) for n, m in zip(planes, directions))


def polycrystal(n, seed):
    """(quat, voxels, A): every voxel of an n^3 volume is its own grain, and A is the solution of the solver."""
    quat = random_quats(n ** 3, seed)
    C_grain = np.stack([crystal(quat_to_matrix(q)) for q in quat])
    voxels = np.arange(n ** 3, dtype=np.int32).reshape(n, n, n)
    return quat, voxels, fs.solve(C_grain[voxels]).A


def test_the_slip_systems_are_twelve_unit_and_orthogonal_pairs_on_four_planes():
    planes, directions = yp.slip_systems()
    assert planes.shape == directions.shape == (12, 3)
    assert np.allclose(np.linalg.norm(planes, axis=1), 1) and np.allclose(np.linalg.norm(directions, axis=1), 1)
    assert np.abs((planes * directions).sum(1)).max() < 1e-15
    keys = {tuple(np.round(p * np.sign(p[np.flatnonzero(p)[0]]), 9)) for p in planes}
    assert len(keys) == 4 and all(np.isclose(abs(planes @ p), 1).sum() == 3 for p in planes)
    T = yp.schmid_tensors(np.array([[1.0, 0, 0, 0]]))[0]
    for i in range(12):
        for j in range(i + 1, 12):
            assert not np.allclose(T[i], T[j]) and not np.allclose(T[i], -T[j])


def test_the_schmid_tensor_of_a_system_has_the_norm_of_the_symmetric_part_of_a_dyad_of_orthogonal_unit_vectors():
    T = yp.schmid_tensors(random_quats(3, 0))
    assert np.allclose(np.linalg.norm(T, axis=-1), 1 / SQ2) and np.abs(T[..., :3].sum(-1)).max() < 1e-15


@pytest.mark.parametrize("axis, factor", [((0, 0, 1), 1 / np.sqrt(6)), ((1, 1, 1), np.sqrt(6) / 9), ((0, 1, 1), 1 / np.sqrt(6))])
def test_a_single_crystal_loaded_along_a_known_axis_has_its_known_schmid_factor(axis, factor):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    sigma = tensor(np.array([axis[0] ** 2, axis[1] ** 2, axis[2] ** 2, SQ2 * axis[1] * axis[2], SQ2 * axis[0] * axis[2], SQ2 * axis[0] * axis[1]]))
    assert brute_force_peak(sigma, np.eye(3)) == pytest.approx(factor, abs=1e-12)
    sigma_mandel = np.array([axis[0] ** 2, axis[1] ** 2, axis[2] ** 2, SQ2 * axis[1] * axis[2], SQ2 * axis[0] * axis[2], SQ2 * axis[0] * axis[1]])
    T = yp.schmid_tensors(np.array([[1.0, 0, 0, 0]]))[0]
    assert np.abs(T @ sigma_mandel).max() == pytest.approx(factor, abs=1e-12)


def test_a_single_crystal_gives_the_yield_factor_of_its_schmid_factor_at_its_first_voxel():
    quat = random_quats(1, 5)
    g = quat_to_matrix(quat[0])
    n = 4
    A = np.broadcast_to(crystal(g), (n, n, n, 6, 6)).copy()
    loads = yp.random_directions(6, seed=3)
    eta, voxel, point = yp.yield_points(A, loads, yp.schmid_tensors(quat), np.zeros((n, n, n), dtype=np.int32))
    expected = np.array([1 / brute_force_peak(our_to_tensor(s), g) for s in loads])
    assert np.allclose(eta, expected, rtol=1e-12) and (voxel == 0).all()
    assert np.allclose(point, loads[:, list(yp.PERM)] * eta[:, None], rtol=1e-11, atol=1e-13)


def test_the_yield_point_scales_by_the_yield_factor_and_does_not_depend_on_the_length_of_the_load():
    quat, voxels, A = polycrystal(4, 11)
    T = yp.schmid_tensors(quat)
    loads = yp.random_directions(5, seed=2)
    eta, voxel, point = yp.yield_points(A, loads, T, voxels)
    eta2, voxel2, point2 = yp.yield_points(A, 2 * loads, T, voxels)
    assert np.allclose(eta2, eta / 2, rtol=1e-12) and (voxel2 == voxel).all() and np.allclose(point2, point, rtol=1e-11)
    _, sigma = yp.stress_field(A, loads)
    for j in range(len(loads)):
        scaled = [[abs((quat_to_matrix(quat[v]) @ n) @ tensor(eta[j] * sigma[v, :, j]) @ (quat_to_matrix(quat[v]) @ m)) for n, m in zip(*yp.slip_systems())] for v in range(64)]
        peak = np.max(scaled)
        assert peak == pytest.approx(1.0, abs=1e-11) and int(np.argmax(np.max(scaled, axis=1))) == voxel[j]
    assert np.allclose(point, sigma[voxel, :, np.arange(5)] * eta[:, None])


def test_the_neighbor_rule_never_gives_a_higher_yield_factor_than_the_own_grain_and_has_seven_candidates():
    quat, voxels, A = polycrystal(4, 12)
    T = yp.schmid_tensors(quat)
    loads = yp.random_directions(4, seed=1)
    own = yp.yield_points(A, loads, T, voxels, "own")[0]
    neighbors = yp.yield_points(A, loads, T, voxels, "neighbors")[0]
    assert (neighbors <= own + 1e-15).all() and (neighbors < own).any()
    grains = yp.candidate_grains(voxels, "neighbors")
    assert grains.shape == (64, 7) and (grains[:, 0] == voxels.reshape(-1)).all() and yp.candidate_grains(voxels, "own").shape == (64, 1)
    corner = grains[0]
    assert corner[0] == corner[2] == corner[4] == corner[6] == voxels[0, 0, 0] and corner[1] == voxels[1, 0, 0] and corner[3] == voxels[0, 1, 0] and corner[5] == voxels[0, 0, 1]


def test_the_random_directions_are_unit_deviatoric_and_repeat_from_their_seed():
    s = yp.random_directions()
    assert s.shape == (120, 6) and np.allclose(np.linalg.norm(s, axis=1), 1) and np.abs(s[:, :3].sum(1)).max() < 1e-15
    assert np.array_equal(s, yp.random_directions(120, 28)) and not np.array_equal(s, yp.random_directions(120, 29))
    assert np.allclose(s[0], [-0.58222506, 0.66030691, -0.07808185, -0.16816902, -0.38163559, 0.21209771], atol=1e-8)


def test_the_directions_in_the_pi_plane_are_unit_without_shear_and_at_equal_angles():
    s = yp.pi_plane_directions()
    assert s.shape == (120, 6) and np.allclose(np.linalg.norm(s, axis=1), 1) and np.abs(s[:, :3].sum(1)).max() < 1e-15 and not s[:, 3:].any()
    angle = np.degrees(np.arctan2((2 * s[:, 2] - s[:, 0] - s[:, 1]) / np.sqrt(6), (s[:, 0] - s[:, 1]) / SQ2)) % 360
    assert np.allclose(angle, 3 * np.arange(120))


def test_the_halvings_split_the_volumes_into_two_sorted_halves_from_one_stream():
    h = yp.halvings(100, 5)
    assert len(h) == 5 and all(len(x["A"]) == len(x["B"]) == 50 and sorted(x["A"] + x["B"]) == list(range(100)) and x["A"] == sorted(x["A"]) for x in h)
    assert h[:3] == yp.halvings(100, 3) and h[0] != h[1]
    assert h[0]["A"][:5] == [0, 1, 3, 6, 7]


def test_the_query_states_are_two_hundred_directions_times_the_radii_of_the_rule():
    q = yp.query_states("own")
    assert q.shape == (200 * 581, 6) and yp.query_states("neighbors").shape == (200 * 341, 6)
    radius = np.linalg.norm(q.reshape(200, 581, 6), axis=-1)
    assert np.allclose(radius[0, [0, 1, 550, 551, 580]], [1.4, 1.402, 2.5, 2.55, 4.0])


def test_equal_tensors_give_no_difference():
    rng = np.random.default_rng(0)
    eta = 1 + rng.random((6, 20))
    voxel = rng.integers(0, 1000, (6, 20))
    point = rng.standard_normal((6, 20, 6))
    rows = yp.comparison_rows(eta, eta, voxel, voxel, point, point, [0.0, 0.0], [1.0, 2.0])
    assert rows["pooled_error_percent"] == 0 and rows["median_abs_d_percent"] == rows["p95_abs_d_percent"] == rows["max_abs_d_percent"] == rows["median_d_percent"] == 0
    assert rows["max_median_radius_difference_percent"] == rows["max_tail_radius_difference_percent"] == 0
    assert rows["same_voxel"] == rows["points"] == 120 and rows["scatter_eta_percent"] > 0


def test_the_rows_of_a_known_difference():
    eta_sol = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    eta_net = eta_sol * np.array([[1.1, 0.9], [1.1, 0.9], [1.0, 1.0]])
    point = np.ones((3, 2, 6))
    rows = yp.comparison_rows(eta_sol, eta_net, np.zeros((3, 2), int), np.array([[0, 1], [0, 0], [0, 0]]), point, point * 1.01, [3.0, 1.0], [100.0, 300.0])
    assert rows["pooled_error_percent"] == pytest.approx(10.0) and rows["median_abs_d_percent"] == pytest.approx(10.0) and rows["max_abs_d_percent"] == pytest.approx(10.0)
    assert rows["median_d_percent"] == pytest.approx(0.0, abs=1e-12) and rows["same_voxel"] == 5 and rows["points"] == 6
    assert rows["scatter_eta_percent"] == pytest.approx(0.0, abs=1e-12)
    assert rows["max_median_radius_difference_percent"] == pytest.approx(1.0)


@pytest.fixture
def no_package(monkeypatch):
    for name in [m for m in sys.modules if m.startswith("mvyield")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "mvyield", None)


def test_without_the_package_the_density_rows_are_missing(no_package):
    assert yp.density_rows(np.ones((4, 3, 6)), np.ones((4, 3, 6)), "own") is None


def test_with_the_package_the_model_that_equals_the_solver_has_no_density_ratio_and_a_scaled_one_has_a_large_one(monkeypatch):
    pytest.importorskip("mvyield")
    rng = np.random.default_rng(0)
    directions = yp.random_directions(120)[:, list(yp.PERM)]
    sol = directions[None] * (1.4 + 0.5 * rng.random((10, 120, 1)))
    states = yp.query_states("own")[::97]
    monkeypatch.setattr(yp, "query_states", lambda rule: states)
    monkeypatch.setitem(yp.HALVINGS, "own", 2)
    same = yp.density_rows(sol, sol.copy(), "own")
    assert same["Q"] == [0.0, 0.0] and same["at_most_1"] == 2 and same["halvings"] == 2
    far = yp.density_rows(sol, sol * 1.5, "own")
    assert min(far["Q"]) > 1 and far["at_most_1"] == 0


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    folder = tmp_path_factory.mktemp("volumes")
    for seed in (3, 4, 5):
        quat, voxels, A = polycrystal(4, seed)
        C_grain = np.stack([crystal(quat_to_matrix(q)) for q in quat])
        with h5py.File(folder / f"sve_{seed}.hdf5", "w") as f:
            f["voxels"], f["quat"], f["C_grain"], f["A"] = voxels, quat, C_grain, A
        np.savez(folder / f"pred_{seed}.npz", A=A * (1 + 1e-3 * np.random.default_rng(seed).standard_normal(A.shape)))
    return folder


def test_the_tool_writes_the_rows_and_the_arrays_and_names_the_missing_package(tiny, tmp_path, no_package, capsys):
    assert yp.main(["--volumes", str(tiny), "--predictions", str(tiny), "--first", "3", "--count", "3", "--out", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "table_9.json").read_text())
    rows = doc["rows"]
    assert doc["density"] is None and doc["rule"] == "own" and rows["points"] == 360 and 0 < rows["pooled_error_percent"] < 1 and 0 < rows["p95_abs_d_percent"] < 1
    z = np.load(tmp_path / "yield_points.npz")
    assert z["eta_sol"].shape == z["eta_net"].shape == z["voxel_sol"].shape == (3, 120) and z["point_net"].shape == (3, 120, 6) and list(z["seeds"]) == [3, 4, 5]
    shown = capsys.readouterr().out
    assert "Pooled relative error of the model" in shown and "mvyield" in shown


def test_the_pi_plane_directions_and_the_neighbor_rule_run_through_the_tool(tiny, tmp_path):
    assert yp.main(["--volumes", str(tiny), "--predictions", str(tiny), "--first", "3", "--count", "2", "--directions", "pi-plane", "--rule", "neighbors", "--out", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "table_9.json").read_text())
    assert doc["directions"] == "pi-plane" and doc["rule"] == "neighbors" and doc["density"] is None
    assert np.allclose(np.load(tmp_path / "yield_points.npz")["directions"], yp.pi_plane_directions())
