# Inference

A model predicts A(x), the stress-localization tensor of every voxel of a periodic volume. The stress under any macroscopic strain E then follows by one product, sigma(x) = A(x) : E, so one prediction serves every load.

## The weights

The weights go into `checkpoints/` (or the folder in `RFNO_CHECKPOINTS`). They are deposited with the data at [10.5281/zenodo.25564749](https://doi.org/10.5281/zenodo.25564749), in the archive `weights.zip`. A file is named `<material>-<architecture>-<loss>[-<setting>]-s<seed>.pt`:

| file | what it is |
|---|---|
| `copper-fno-4-step-labels-energy-fixed-s0.pt` | the final copper model (Table 4); the checkpoint of `configs/infer/copper.yaml` |
| `zener-8-fno-4-step-labels-energy-fixed-s2.pt` | the final Zener-8 model (Table 4); the checkpoint of `configs/infer/zener-8.yaml` |

The archive holds 56 weight files, those of the training runs whose results the paper gives. The table `weights.tsv` of the deposit names the settings of each run and its place in the paper. Four runs of the U-Net-like network on
the volumes of MatViz3D have no weight file: the three runs of Table 8, row 4 (seeds 0, 1 and 2), and the adaptive run that gave the fixed weight of the energy term for copper. Their files were lost after the results were
computed. [TRAINING.md](TRAINING.md) gives their configurations. The file `copper-unet-4-step-labels-energy-fixed-step-number-s0.pt` belongs to a network with one more input, which this code does not build.

A file holds the weights of the best validation state, the architecture, the standardization statistics of the training volumes and the settings of the training run. A model is specific to its material: the statistics and the
stiffness scale come from the training volumes. The trainer writes `outputs/runs/<name>/best.pt`; copy it to `checkpoints/<name>.pt` to use it here ([TRAINING.md](TRAINING.md)).

## Predict A(x)

    uv run infer --config configs/infer/copper.yaml --input data/matviz3d/copper/sve_50160.hdf5 --output outputs/predictions

| configuration | model | settings |
|---|---|---|
| `configs/infer/copper.yaml` | the final copper model | K = 4 correction steps, float64, CPU |
| `configs/infer/zener-8.yaml` | the final Zener-8 model | K = 4 correction steps, float64, CPU |

The input is a volume file ([DATA.md](DATA.md)) or an `.npz` file that holds `C66`, the Mandel stiffness of every voxel with shape (n, n, n, 6, 6) in Pa, or `voxels` and `C_grain`. The output folder gets `pred_<seed>.npz`
with the key `A`, of shape (n, n, n, 6, 6): `A[x, y, z, i, k]` is the Mandel stress component i, in Pa, for a unit Mandel strain k. The Mandel order is xx, yy, zz, xy, yz, xz, with the factor sqrt 2 on the shear
components. An existing output file is replaced, and the command says so.

Change a setting with `--set`, for example `--set K=8`, `--set device=cuda` or `--set checkpoint=checkpoints/<file>`. `K` and `dtype` have no default. The weights are shared across the steps, so a model trained at four steps runs at any K;
a one-pass model runs at K = 1 only.

## The stress under a load

    import numpy as np
    from src.inference.fields import stress_field, measure
    from src.inference.loading import macro_strain

    A = np.load("outputs/predictions/pred_50160.npz")["A"]
    E = macro_strain(A, case="uniaxial-stress-x", magnitude=100e6)   # a 100 MPa uniaxial stress along x
    sigma = stress_field(A, E)                                          # (n, n, n, 3, 3) in Pa
    von_mises = measure(sigma, "vm")

## Scoring

    CUDA_VISIBLE_DEVICES="" uv run score --checkpoint checkpoints/copper-fno-4-step-labels-energy-fixed-s0.pt --data-set matviz3d-final-test --sets test --K 1 2 4 8 --out outputs/score.json

The score is the pooled relative error of A, sqrt(sum |A_pred - A_true|^2 / sum |A_true|^2) over the voxels, the 36 components and all volumes of the set, with the sums in double precision. The model is rebuilt from the
checkpoint, cast to float64 and run on the exact stiffness of each volume on the CPU. The result file holds, for every set and K, the pooled error, the error of each volume and the relative force residual of each volume and
load case. `--sets` takes `train`, `val` and `test` of the data set that `--data-set` names ([DATA.md](DATA.md)); `--first SEED --count N` scores another range of seeds, and `--material zener-8` selects the other material.
The command never overwrites a result file. It exits with code 1 when a value in the file is not finite.

The paper reports, at K = 4, a pooled error of 0.09129 % for the final copper model and 0.8960 % for the final Zener-8 model on the final test set (Table 4), and 0.09230 % for the copper model on the development test set (Table 7).

## References

    CUDA_VISIBLE_DEVICES="" uv run references --data-set matviz3d-final-test --material copper --first 50280 --count 40 --procs 4 --out outputs/references.json

The reference solutions of Table 4: the pooled error of the uniform-strain guess A = C(x), and of the FFT-based solver stopped after n iterations, for n = 1 to 8 (`--ks` changes them). The error has the definition of the score.
The result file holds the sums of every volume, so that the pooled value of any subset can be formed again.
