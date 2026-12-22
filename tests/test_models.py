"""The architectures: the update scales with the residual, an untrained model gives A = C, a model runs at any number of steps, and every network and variant has its shapes and its weights."""
import pytest
import torch
import torch.nn as nn

from conftest import make_arm, volume
from src.models import kstep as models
from src.solvers.fem import element_torch

FOURIER = dict(fno_width=8, fno_modes=2)


def randomize(arm, seed=0):
    """Gives the last layer of the network (which starts at zero) random weights."""
    torch.manual_seed(seed)
    last = arm.net.out if isinstance(arm.net.out, nn.Conv3d) else arm.net.out[-1]
    nn.init.normal_(last.weight, std=0.05)
    return arm


@pytest.fixture
def arm(tmp_path, tiny):
    return randomize(make_arm(tmp_path, tiny, architecture="unet-2-step")[0]).double()


def test_the_update_is_proportional_to_the_size_of_the_residual(arm, tiny):
    c21, _ = volume(11, tiny)
    xin = (c21 - arm.xm.double()) / arm.xs.double()
    torch.manual_seed(1)
    w, r = torch.randn(1, 18, 8, 8, 8, dtype=torch.double), torch.randn(1, 18, 8, 8, 8, dtype=torch.double)
    u1, u10 = arm.update(xin, w, r), arm.update(xin, w, 10 * r)
    assert torch.allclose(10 * u1, u10, rtol=1e-9, atol=1e-12) and u1.abs().max() > 0


def test_a_zero_residual_gives_no_update(arm, tiny):
    c21, _ = volume(11, tiny)
    xin = (c21 - arm.xm.double()) / arm.xs.double()
    assert arm.update(xin, torch.randn(1, 18, 8, 8, 8, dtype=torch.double), torch.zeros(1, 18, 8, 8, 8, dtype=torch.double)).abs().max() == 0


def test_an_untrained_model_gives_A_equal_C_at_every_step(tmp_path, tiny):
    arm = make_arm(tmp_path, tiny, architecture="unet-4-step")[0].double()
    c21, _ = volume(11, tiny)
    out = arm.predict(c21, [1, 3])
    C = element_torch.nnn66_to_a36(element_torch.c21_to_c6(c21))
    assert all(torch.allclose(out[k], C, rtol=1e-12) for k in (1, 3))


def test_more_steps_at_use_extend_the_run_of_fewer_steps(arm, tiny):
    c21, _ = volume(11, tiny)
    short, long = arm(c21, K=2), arm(c21, K=5)
    assert len(long["w"]) == 5 and len(long["A"]) == 5 and long["ks"] == [1, 2, 3, 4, 5]
    assert all(torch.equal(a, b) for a, b in zip(short["w"], long["w"][:2]))
    assert set(arm.predict(c21, 3)) == {3} and arm.predict(c21, [1, 4]).keys() == {1, 4}


def test_the_correction_has_no_mean(arm, tiny):
    c21, _ = volume(11, tiny)
    out = arm(c21, K=2)
    assert out["w"][1].mean((2, 3, 4)).abs().max() < 1e-12 * out["w"][1].abs().max()


def test_the_energy_of_a_step_is_half_w_K_w_minus_b_w(arm, tiny):
    from src.training import energy
    c21, _ = volume(11, tiny)
    out = arm(c21, K=3, residual=True, A_at=[])
    el = arm.element(c21)
    C6 = element_torch.c21_to_c6(c21)
    ke, b = el.ke(C6), el.rhs(C6)
    Pi = energy.step_energies(out, out["b"])
    for k, w in enumerate(out["w"]):
        direct = 0.5 * (w * el.apply(ke, w)).reshape(1, 3, 6, -1).sum((1, 3)) - (b * w).reshape(1, 3, 6, -1).sum((1, 3))
        assert torch.allclose(Pi[k], direct, rtol=1e-9, atol=1e-6 * float(direct.abs().max()))


ARCHITECTURES = [(a, FOURIER if a in models.FNO_ARMS else {}) for a in models.TRAIN_K]


@pytest.mark.parametrize("architecture,extra", ARCHITECTURES)
def test_every_architecture_runs_at_its_own_K_and_has_its_shapes(tmp_path, tiny, architecture, extra):
    arm = make_arm(tmp_path, tiny, architecture=architecture, loss="labels-only" if architecture == "fno-1-pass" else "labels-energy-fixed", **extra)[0]
    c21, A = volume(11, tiny)
    out = arm(c21.float(), K=arm.train_K)
    assert out["A"][-1].shape == (1, 36, 8, 8, 8) and models.TRAIN_K[architecture] == arm.train_K
    assert len(out["w"]) == (0 if architecture == "fno-1-pass" else arm.train_K)
    assert torch.isfinite(out["A"][-1]).all()
    if architecture == "fno-1-pass":
        with pytest.raises(ValueError):
            arm(c21.float(), K=2)


def test_the_two_variants_without_the_residual_input_differ_in_the_scale_of_the_step(tmp_path, tiny):
    c21, _ = volume(11, tiny)
    size_only = randomize(make_arm(tmp_path, tiny, architecture="unet-4-step-residual-size-only")[0]).double()
    constants = randomize(make_arm(tmp_path, tiny, architecture="unet-4-step-no-residual")[0]).double()
    assert isinstance(size_only, models.KStepResidualSizeOnly) and isinstance(constants, models.KStepNoResidual)
    assert torch.isfinite(constants.force_scale).all() and constants.force_scale.shape == (6,)
    assert size_only(c21, K=2)["w"][1].abs().max() > 0 and constants(c21, K=2)["w"][1].abs().max() > 0


def test_the_weight_counts_of_the_two_networks(tmp_path, tiny):
    assert models.count_params(make_arm(tmp_path, tiny, architecture="unet-4-step")[0]) == 1_460_658
    assert models.count_params(make_arm(tmp_path, tiny, architecture="fno-4-step", fno_width=32, fno_modes=8)[0]) == 16_957_010


def test_the_one_pass_operator_takes_no_dropout(tmp_path, tiny):
    _, stats = make_arm(tmp_path, tiny, architecture="fno-1-pass", loss="labels-only", **FOURIER)
    with pytest.raises(ValueError):
        models.build_arm("fno-1-pass", stats, 0.1)
