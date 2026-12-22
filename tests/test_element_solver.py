"""The SOLID185 element, the torch operator and the Fourier solver: rigid motions, the patch test, the exact solutions of the homogeneous and the laminate volume."""
import numpy as np
import pytest
import torch

from src.data import microstructure as ms
from src.solvers.fem import element_torch, fft_solver, solid185
from tools.data_generation import files

C0 = ms.to_mandel4(np.einsum("pi,qj,rk,sl,ijkl->pqrs", *[ms.orientation_matrix([0.4, 0.7, 1.1])] * 4, ms.cubic_stiffness()))
OFFSETS = solid185.NODE_OFFSETS.astype(float)


@pytest.mark.parametrize("variant", solid185.VARIANTS)
def test_the_element_is_symmetric_with_six_rigid_body_modes(variant):
    k = solid185.element_stiffness(C0, variant)
    assert np.allclose(k, k.T, rtol=1e-12, atol=1e-3)
    eig = np.linalg.eigvalsh(k)
    assert np.sum(np.abs(eig) < 1e-9 * eig.max()) == 6 and eig.min() > -1e-9 * eig.max()


@pytest.mark.parametrize("variant", solid185.VARIANTS)
def test_a_rigid_translation_and_a_small_rotation_give_no_force(variant):
    k = solid185.element_stiffness(C0, variant)
    shift = np.tile([0.3, -0.2, 0.5], 8)
    omega = np.array([0.2, -0.1, 0.3])
    rotation = np.cross(omega, OFFSETS - 0.5).ravel()
    assert np.abs(k @ shift).max() < 1e-9 * np.abs(k).max()
    assert np.abs(k @ rotation).max() < 1e-9 * np.abs(k).max()


@pytest.mark.parametrize("variant", solid185.VARIANTS)
def test_patch_test_an_affine_field_has_the_energy_of_its_strain(variant):
    E = np.array([0.8, -0.3, 0.5, 0.2, -0.4, 0.1]) * 1e-3
    tensor = np.array([[E[0], E[3] / 2 ** .5, E[5] / 2 ** .5], [E[3] / 2 ** .5, E[1], E[4] / 2 ** .5], [E[5] / 2 ** .5, E[4] / 2 ** .5, E[2]]])
    u = (OFFSETS @ tensor.T).ravel()
    energy = u @ solid185.element_stiffness(C0, variant) @ u
    assert energy == pytest.approx(E @ C0 @ E, rel=1e-12)


def test_the_bbar_element_differs_from_the_plain_one_on_a_bending_field():
    u = np.zeros((8, 3))
    u[:, 0] = (OFFSETS[:, 0] - .5) * (OFFSETS[:, 1] - .5)
    u = u.ravel()
    plain, bbar = (u @ solid185.element_stiffness(C0, v) @ u for v in solid185.VARIANTS)
    assert plain != pytest.approx(bbar, rel=1e-6)


def test_the_torch_operator_applies_the_same_matrix_as_the_numpy_solver():
    rng = np.random.default_rng(1)
    C = np.broadcast_to(C0, (4, 4, 4, 6, 6)) * (1 + 0.3 * rng.random((4, 4, 4, 1, 1)))
    w = rng.standard_normal((6, 4, 4, 4, 3))
    ref = fft_solver.apply_operator(w, C, "bbar")
    el = element_torch.Element(torch.float64)
    ke = el.ke(torch.from_numpy(C)[None])
    out = el.apply(ke, torch.from_numpy(files_layout(w))[None])[0].numpy()
    assert np.allclose(out, files_layout(ref), rtol=1e-10, atol=1e-10 * np.abs(ref).max())


def files_layout(w):
    """The solver layout (6, n, n, n, 3) as the network layout (18, n, n, n), channel 6 c + l = component c of load case l."""
    return np.ascontiguousarray(w.transpose(4, 0, 1, 2, 3)).reshape(18, *w.shape[1:4])


@pytest.mark.parametrize("variant", solid185.VARIANTS)
def test_a_homogeneous_crystal_gives_A_equal_C_at_once(variant):
    sol = fft_solver.solve(np.broadcast_to(C0, (4, 4, 4, 6, 6)).copy(), variant)
    assert np.allclose(sol.A, C0, rtol=1e-12, atol=1e-3) and sol.iterations.max() == 0 and sol.converged


def isotropic(E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[range(6), range(6)] += np.r_[[2 * mu] * 3, [2 * mu] * 3]
    return C


@pytest.mark.parametrize("axis", [0, 1])
def test_a_laminate_matches_the_analytic_localization(axis):
    n, C1, C2 = 8, isotropic(100e9, 0.2), isotropic(300e9, 0.3)
    C = np.where((np.indices((n, n, n))[axis] >= n // 2)[..., None, None], C2, C1)
    sol = fft_solver.solve(C, "bbar", tol=1e-12)
    N = {0: [0, 3, 5], 1: [1, 3, 4]}[axis]
    T = [i for i in range(6) if i not in N]
    for load in range(6):
        E = np.eye(6)[load]
        rows = np.zeros((6, 6))
        rows[:3, :3], rows[:3, 3:] = C1[np.ix_(N, N)], -C2[np.ix_(N, N)]
        rows[3:, :3], rows[3:, 3:] = np.eye(3), np.eye(3)
        rhs = np.r_[-(C1[np.ix_(N, T)] - C2[np.ix_(N, T)]) @ E[T], 2 * E[N]]
        eps = np.linalg.solve(rows, rhs)
        for i, Ci in enumerate((C1, C2)):
            strain = np.zeros(6)
            strain[N], strain[T] = eps[3 * i:3 * i + 3], E[T]
            index = [slice(None)] * 3
            index[axis] = slice(0, n // 2) if i == 0 else slice(n // 2, n)
            assert np.allclose(sol.A[tuple(index)][..., :, load], Ci @ strain, rtol=1e-8, atol=1e-6 * 1e9), (load, i)


def test_the_solution_leaves_no_force_residual_in_the_torch_operator():
    vol = np.broadcast_to(C0, (8, 8, 8, 6, 6)) * (1 + 0.5 * np.random.default_rng(2).random((8, 8, 8, 1, 1)))
    sol = fft_solver.solve(vol, "bbar", tol=1e-11)
    el = element_torch.Element(torch.float64)
    C6 = torch.from_numpy(np.ascontiguousarray(vol))[None]
    ke, b = el.ke(C6), el.rhs(C6)
    r = el.residual(ke, b, torch.from_numpy(files_layout(sol.w))[None])
    assert float(r.norm() / b.norm()) < 1e-9 and sol.converged and sol.residual.max() < 1e-10
    assert files.attributes(1, 8, 12, "copper", "x")["material"] == "Cu"
