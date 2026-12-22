"""The data: the cube symmetries and the periodic shifts leave the ground truth equivariant, the standardization, the data sets."""
import numpy as np
import pytest
import torch

from conftest import SPLIT, volume
from src.data import datasets
from src.data.symmetries import Octahedral
from src.solvers.fem import element_torch, fft_solver


@pytest.mark.parametrize("g", [1, 7, 20, 33, 47])
def test_the_solution_of_a_transformed_volume_is_the_transformed_solution(tiny, g):
    c21, A66 = volume(11, tiny)
    a36 = element_torch.nnn66_to_a36(torch.from_numpy(A66)[None])
    oct_a = Octahedral(dev="cpu", head="a36")
    x, y = oct_a.apply(c21, a36, g)
    x, y = torch.roll(x, (3, 1, 5), (2, 3, 4)), torch.roll(y, (3, 1, 5), (2, 3, 4))
    C6 = element_torch.c21_to_c6(x)[0].numpy()
    A = fft_solver.solve(C6, "bbar", tol=1e-11).A
    assert np.allclose(A, element_torch.a36_to_nnn66(y)[0].numpy(), rtol=1e-6, atol=1e-6 * np.abs(A).max())


def test_the_data_sets_split_the_seeds_in_order():
    lists = datasets.data_set_lists("matviz3d")
    assert (lists["train"][0], lists["train"][-1], lists["val"][0], lists["val"][-1], lists["test"][0], lists["test"][-1]) == (50000, 50139, 50140, 50159, 50160, 50199)
    lists = datasets.data_set_lists("voronoi")
    assert (lists["train"][0], lists["val"][-1], lists["test"][0], lists["test"][-1]) == (1000, 1159, 1160, 1199)
    assert datasets.data_set_lists("matviz3d-final-test")["test"] == list(range(50280, 50320)) and datasets.data_set_lists("voronoi-second-test")["test"][0] == 1280
    assert str(datasets.folder("matviz3d", "zener-8")).endswith("data/matviz3d/zener-8") and datasets.DEFAULT == "matviz3d"


def test_the_standardization_has_zero_mean_and_unit_scale_on_the_orbits(tiny):
    C, A = datasets.load_arrays(range(1, SPLIT[0] + 1), tiny)
    stats = datasets.train_stats(C, A)
    assert stats["xm"].shape == (1, 21, 1, 1, 1) and stats["ym"].shape == (1, 36, 1, 1, 1) and stats["c0"] > 1e10
    x = (torch.from_numpy(C.transpose(0, 4, 1, 2, 3)) - stats["xm"]) / stats["xs"]
    assert abs(float(x.mean())) < 0.1 and 0.5 < float(x.std()) < 1.5


def test_the_pooled_error_is_the_root_of_the_summed_squares():
    p = datasets.Pooled()
    assert p.add(np.array([1.0, 2.0]), np.array([1.5, 2.0])) == pytest.approx(0.2)
    p.add(np.array([3.0]), np.array([3.0]))
    assert p.value == pytest.approx(np.sqrt(0.25 / (1.5 ** 2 + 4.0 + 9.0)))
