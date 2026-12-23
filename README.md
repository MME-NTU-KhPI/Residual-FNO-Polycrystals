# Residual-FNO-Polycrystals

Code of the paper "An iterative neural network driven by the finite-element force residual for the stress-localization tensor of polycrystals" [citation, added at publication].

The network predicts the stress-localization tensor A(x) of a periodic 3D polycrystal from the elastic stiffness of every voxel. One Fourier neural operator with shared weights corrects the displacement field step by step.
At every step it reads the stiffness, the current displacement and the force residual of the SOLID185 element of ANSYS in B-bar form, which is the negative gradient of the discrete potential energy. A fixed stress layer of the same
element turns the displacement into A(x). The stress under any macroscopic strain E then follows as sigma(x) = A(x) : E, so one prediction serves every load. The exact solution is a fixed point of the iteration,
so a network trained with four correction steps can run more steps at use.

The repository holds the networks, the training, the prediction, the scoring, the element and the FFT-based solver, the tools that make the volumes, and the scripts of the time measurement (Section 5.3) and of the yield points (Section 5.5).
The data and the weights of the paper are deposited at [10.5281/zenodo.25564749](https://doi.org/10.5281/zenodo.25564749).

## Quick start

1. Install the environment ([docs/INSTALLATION.md](docs/INSTALLATION.md)).

       uv sync --all-extras

2. Put the weight file of the final copper model in `checkpoints/` ([docs/INFERENCE.md](docs/INFERENCE.md)) and make one volume of copper with 1,638 grains (about 10 s).

       uv run voronoi_volumes --material copper --first 1000 --count 1

3. Predict A(x) with four correction steps.

       uv run infer --config configs/infer/copper.yaml --input data/voronoi/copper/sve_1000.hdf5 --output outputs/predictions

4. Check the code. The tests need no GPU and no data.

       OMP_NUM_THREADS=4 uv run pytest

Train a final model with `uv run train --config configs/train/copper-fno-4-step-labels-energy-fixed.yaml` ([docs/TRAINING.md](docs/TRAINING.md)), and score a model with `uv run score` ([docs/INFERENCE.md](docs/INFERENCE.md)).

## Results of the final models

Pooled relative error of A after K correction steps on the final test set (40 volumes of each material), in percent (Table 4 of the paper). The rows n give the FFT-based solver stopped after n iterations.

| | copper | Zener-8 |
|---|---|---|
| final model, K = 1 | 3.020 | 10.38 |
| final model, K = 2 | 0.7142 | 3.605 |
| final model, K = 4 | 0.09129 | 0.8960 |
| final model, K = 8 | 0.03350 | 0.2756 |
| solver, n = 4 | 0.04112 | 0.5476 |
| solver, n = 8 | 0.0001160 | 0.009995 |

The code runs on a GPU or a CPU. The time per volume of the final copper model and of the solver (Table 7) is measured by [docs/BENCHMARK.md](docs/BENCHMARK.md), and the yield points (Table 9) by [docs/APPLICATION.md](docs/APPLICATION.md).

## The model

| part | content |
|---|---|
| input of one step | 57 channels: 21 for the stiffness, 18 for the displacement, 18 for the force residual |
| network | the Fourier neural operator of `src/models/fno_core.py`: four Fourier layers of width 32 with 8 modes on each axis, between three convolutions on each side; 16,957,010 weights; the same weights at every step |
| update | the network reads the residual scaled to unit size and its output is scaled back by the size of the residual, so a zero residual gives no update |
| output | A after the step, the element-mean B-bar stress of the displacement, for the six unit strains: 36 components per voxel |

The U-Net-like network of the comparison (`unet-*`, 1,460,658 weights) has the same input and output.

## Layout

| folder | content |
|---|---|
| `src/models/`, `src/training/` | the correction-step model and its networks; the trainer, the losses and the rule of the fixed weight |
| `src/inference/`, `src/evaluation/`, `src/infer.py`, `src/train.py` | prediction and stress fields; the score and the reference solutions; the commands `infer` and `train` |
| `src/solvers/`, `src/data/` | the SOLID185 element and the FFT-based solver; the volume files and the symmetries |
| `tools/` | `data_generation/` (volumes and solver states), `benchmark/` (time measurement), `application/` (yield points) |
| `configs/` | `train/`: one file for each training run of the paper; `infer/`: the two final models |
| `docs/` | installation, data, training, inference, names, time measurement, yield points |
| `tests/` | the tests on small synthetic volumes |
| `data/`, `checkpoints/`, `outputs/` | volumes, weights and outputs; git ignores their contents |

## How to cite

Cite the paper: [citation, added at publication]. `CITATION.cff` names the repository and its authors. The data and the weights: [10.5281/zenodo.25564749](https://doi.org/10.5281/zenodo.25564749).

## Licence

MIT, see `LICENSE`.
