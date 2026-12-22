"""The commands: infer, score, references, the volume tools of the data sets."""
import json

import h5py
import numpy as np
import pytest
import yaml

from conftest import make_arm
from src import infer
from src.data import corpus, microstructure as ms
from src.evaluation import kstep_score, references
from src.inference import kstep as inference
from tools.data_generation import files, matviz3d_volume, voronoi_volumes


def test_infer_writes_the_prediction_of_the_checkpoint(tmp_path, tiny, trained):
    cfg = tmp_path / "infer.yaml"
    cfg.write_text(yaml.safe_dump(dict(checkpoint=str(trained), K=2, dtype="float64", device="cpu")))
    assert infer.main(["--config", str(cfg), "--input", str(tiny / "sve_11.hdf5"), "--output", str(tmp_path / "out")]) == 0
    A = np.load(tmp_path / "out" / "pred_11.npz")["A"]
    arm, _ = inference.load_arm(trained)
    C66, A_true, _ = inference.read_volume(tiny / "sve_11.hdf5")
    assert A.shape == (8, 8, 8, 6, 6) and A.dtype == np.float64 and np.array_equal(A, inference.predict(arm, C66, 2))
    assert A_true.shape == A.shape and np.isfinite(A).all()
    infer.main(["--config", str(cfg), "--input", str(tiny / "sve_11.hdf5"), "--output", str(tmp_path / "out"), "--set", "K=1"])
    assert not np.array_equal(np.load(tmp_path / "out" / "pred_11.npz")["A"], A)


def test_infer_reads_an_npz_volume_and_refuses_a_missing_option(tmp_path, tiny, trained):
    C66, _, voxels = inference.read_volume(tiny / "sve_11.hdf5")
    np.savez(tmp_path / "volume.npz", C66=C66)
    arm, _ = inference.load_arm(trained)
    a = inference.run(dict(checkpoint=str(trained), K=1, dtype="float64"), str(tmp_path / "volume.npz"))[0]
    assert np.array_equal(a, inference.predict(arm, C66, 1))
    for options in (dict(checkpoint=str(trained), K=1), dict(checkpoint=str(trained), K=0, dtype="float64"), dict(checkpoint=str(trained), K=1, dtype="float64", step=3)):
        with pytest.raises(SystemExit):
            inference.run(options, str(tmp_path / "volume.npz"))


def test_the_score_of_an_untrained_model_is_the_error_of_the_guess_A_equal_C(tmp_path, tiny):
    arm = make_arm(tmp_path, tiny, architecture="unet-2-step")[0].double().eval()
    scored = kstep_score.score(arm, [11, 12], [1, 2], tiny)
    ref = references.run(tiny, 11, 2, ks=[1, 2])
    assert scored[1]["pooled"] == pytest.approx(ref["pooled"]["guess"], rel=1e-12) == scored[2]["pooled"]
    assert set(scored[1]["force_residual"]) == {11, 12} and len(scored[1]["force_residual"][11]) == 6


def test_the_score_command_writes_the_file_and_never_overwrites_it(tmp_path, tiny, trained, capsys):
    out = tmp_path / "score.json"
    assert kstep_score.main(["--checkpoint", str(trained), "--data-set", "tiny", "--sets", "val", "test", "--K", "1", "4", "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    assert set(doc["sets"]) == {"val", "test"} and doc["sets"]["val"]["seeds"] == [11, 12] and set(doc["sets"]["test"]["result"]) == {"1", "4"}
    with pytest.raises(SystemExit):
        kstep_score.main(["--checkpoint", str(trained), "--data-set", "tiny", "--out", str(out)])
    assert kstep_score.main(["--checkpoint", str(trained), "--data-set", "tiny", "--first", "13", "--count", "1", "--K", "1", "--out", str(tmp_path / "range.json")]) == 0
    folder = ["--volumes", str(tiny), "--K", "1", "--out", str(tmp_path / "folder.json")]
    assert kstep_score.main(["--checkpoint", str(trained), "--first", "13", "--count", "1", *folder]) == 0
    a, b = (json.loads((tmp_path / f).read_text()) for f in ("range.json", "folder.json"))
    assert a["sets"] == b["sets"] and a["data_set"] == "tiny" and b["data_set"] is None and b["volumes"] == str(tiny)
    with pytest.raises(SystemExit):
        kstep_score.main(["--checkpoint", str(trained), *folder])  # a folder needs --first and --count


def test_the_truncated_solver_approaches_the_ground_truth(tmp_path, tiny):
    ref = references.run(tiny, 11, 2, ks=[1, 4, 8])
    cg = ref["pooled"]["cg"]
    assert ref["pooled"]["guess"] > cg["1"] > cg["4"] > cg["8"] and cg["8"] < 1e-3
    out = tmp_path / "ref.json"
    assert references.main(["--data-set", "tiny", "--first", "11", "--count", "2", "--ks", "1", "--out", str(out)]) == 0
    assert references.main(["--data-set", "tiny", "--first", "11", "--count", "2", "--out", str(out)]) == 2
    assert references.main(["--data-set", "tiny", "--first", "90", "--count", "2", "--out", str(tmp_path / "x.json")]) == 2


def test_a_voronoi_volume_follows_from_its_seed_and_the_material_changes_only_the_stiffness():
    a, attrs = voronoi_volumes.make_volume(7, 8, 10, "copper")
    b, _ = voronoi_volumes.make_volume(7, 8, 10, "copper")
    z, _ = voronoi_volumes.make_volume(7, 8, 10, "zener-8")
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert np.array_equal(a["voxels"], z["voxels"]) and np.array_equal(a["quat"], z["quat"]) and not np.array_equal(a["C_grain"], z["C_grain"]) and not np.array_equal(a["A"], z["A"])
    assert attrs["material"] == "Cu" and attrs["converged"] and attrs["n"] == 8 and np.allclose(np.linalg.norm(a["quat"], axis=1), 1)
    assert a["sigma_avg"].shape == (6, 6) and a["iters"].shape == (6,) and a["A"].dtype == np.float64
    pts = corpus.microstructure(7, 10)[0]
    assert np.array_equal(np.roll(corpus.voxelise(pts, 8), 1, 0), corpus.voxelise((pts + [1 / 8, 0, 0]) % 1, 8))


def test_the_voronoi_command_writes_files_and_skips_the_ones_that_exist(tmp_path, capsys):
    args = ["--material", "copper", "--first", "100", "--count", "2", "--n", "8", "--ngrain", "10", "--out", str(tmp_path)]
    assert voronoi_volumes.main(args) == 0 and "2 files written, 0 existed" in capsys.readouterr().out
    assert voronoi_volumes.main(args) == 0 and "0 files written, 2 existed" in capsys.readouterr().out
    with h5py.File(tmp_path / "sve_100.hdf5") as f:
        assert sorted(f) == ["A", "C_grain", "iters", "quat", "sigma_avg", "voxels"] and f["A"].compression == "gzip"
    with pytest.raises(FileExistsError):
        files.write_volume(tmp_path / "sve_100.hdf5", {}, {})


def test_a_quaternion_and_its_rotation_matrix_agree():
    from scipy.spatial.transform import Rotation
    R = Rotation.random(200, random_state=1).as_matrix()
    q = matviz3d_volume.matrix_to_quat(R)
    assert np.allclose(np.linalg.norm(q, axis=1), 1) and (q[:, 0] >= 0).all()
    assert np.allclose([corpus.quat_to_matrix(x) for x in q], R, atol=1e-12)


def write_stress_file(path, n=8, grains=10, seed=3):
    pts = corpus.microstructure(seed, grains)[0]
    angles = np.random.default_rng(seed).uniform(0, np.pi, (grains + 1, 3)).astype(np.float32)
    with h5py.File(path, "w") as f:
        f["last_set"] = 1
        f["1/voxels"] = corpus.voxelise(pts, n) + 1
        f["1/local_cs"] = angles
    return angles


def test_the_matviz3d_command_converts_the_grains_and_solves_the_ground_truth(tmp_path):
    angles = write_stress_file(tmp_path / "stiffness.hdf5")
    assert matviz3d_volume.main([str(tmp_path / "stiffness.hdf5"), "--seed", "50000", "--out", str(tmp_path / "set"), "--materials", "copper"]) == 0
    with h5py.File(tmp_path / "set" / "copper" / "sve_50000.hdf5") as f:
        arrays, attrs = {k: f[k][...] for k in f}, dict(f.attrs)
    R = np.stack([ms.orientation_matrix(a) for a in angles[1:].astype(np.float64)])
    C0 = ms.cubic_stiffness(*[v * 1e9 for v in corpus.MATERIALS["copper"]])
    expected = ms.to_mandel4(np.einsum("gpi,gqj,grk,gsl,ijkl->gpqrs", R, R, R, R, C0))
    assert np.allclose(arrays["C_grain"], expected, rtol=1e-9, atol=1e-3) and np.array_equal(arrays["bunge_rad"], angles[1:])
    assert arrays["voxels"].min() == 0 and arrays["voxels"].max() == 9 and attrs["seed"] == 50000 and attrs["converged"] and np.isfinite(arrays["A"]).all()
    assert np.allclose(arrays["A"].mean((0, 1, 2)), arrays["sigma_avg"] / 1e-4, rtol=1e-6)


def test_the_matviz3d_command_refuses_ids_that_the_angle_table_lacks(tmp_path):
    write_stress_file(tmp_path / "stiffness.hdf5", grains=10)
    with h5py.File(tmp_path / "stiffness.hdf5", "r+") as f:
        del f["1/local_cs"]
        f["1/local_cs"] = np.zeros((7, 3), dtype=np.float32)
    assert matviz3d_volume.main([str(tmp_path / "stiffness.hdf5"), "--seed", "1", "--out", str(tmp_path / "set")]) == 2
    assert not (tmp_path / "set").exists()


def test_a_stress_load_gives_a_field_with_that_mean_stress(tiny):
    from conftest import volume
    from src.inference.fields import measure, stress_field
    from src.inference.loading import macro_strain
    A = volume(11, tiny)[1]
    sigma = stress_field(A, macro_strain(A, case="uniaxial-stress-x", magnitude=100e6))
    mean = sigma.mean((0, 1, 2))
    assert sigma.shape == (8, 8, 8, 3, 3) and mean[0, 0] == pytest.approx(100e6, rel=1e-9) and np.abs(np.delete(mean.ravel(), 0)).max() < 1e-6 * 100e6
    assert measure(sigma, "vm").shape == (8, 8, 8) and measure(sigma, "xx").mean() == pytest.approx(100e6, rel=1e-9)
