# Names

This page maps the names of the code to the words of the paper. A weight file and a training run are named `<material>-<architecture>-<loss>-s<seed>`, for example `copper-fno-4-step-labels-energy-fixed-s0`.

## Materials

| name | paper | what it is |
|---|---|---|
| `copper` | copper | Zener ratio 3.21 |
| `zener-8` | Zener-8 | the c11 and c12 of copper, c44 = 188.0 GPa; Zener ratio 8 |

## Data sets

| name | paper | seeds |
|---|---|---|
| `matviz3d` | the volumes of MatViz3D: training, validation and development test set | 50000 to 50199 |
| `matviz3d-final-test` | the final test set | 50280 to 50319 |
| `voronoi` | the earlier Voronoi volumes | 1000 to 1199 |
| `voronoi-second-test` | the second test set of the earlier Voronoi volumes | 1280 to 1319 |

The keys `train`, `val` and `test` of `--sets` are the training volumes, the validation volumes and the development test set of a data set ([DATA.md](DATA.md)).

## Losses

| name | paper | what trains |
|---|---|---|
| `labels-only` | ground truth only | the error of A against the ground truth |
| `energy-only` | energy only | the discrete potential energy of the displacement; it needs no ground truth |
| `labels-energy-adaptive` | ground truth and energy, adaptive weight | both terms; a gradient-norm rule sets the weight of the energy during training |
| `labels-energy-fixed` | ground truth and energy, fixed weight | both terms at one fixed weight `lambda_f`; the loss of the final models |

## Architectures

| name | paper | correction steps K in training |
|---|---|---|
| `fno-4-step` | the final network: the Fourier neural operator as the network of a correction step | 4 |
| `unet-4-step` | the U-Net-like network | 4 |
| `unet-1-pass`, `unet-2-step`, `unet-8-step` | the U-Net-like network with one pass, two or eight correction steps | 1, 2, 8 |
| `fno-1-pass` | a Fourier neural operator in one pass, from the stiffness to A, with no displacement and no force residual | 1 |
| `unet-4-step-no-residual`, `fno-4-step-no-residual` | the residual channels are zero and the correction is scaled by constants of the training volumes | 4 |
| `unet-4-step-residual-size-only`, `fno-4-step-residual-size-only` | the residual channels are zero and the correction is scaled by the size of the force residual | 4 |

Table 7 of the paper compares these networks. The weights of a step are shared, so a network trained at K steps runs at any K.

## Other names

| name | meaning |
|---|---|
| training run | one training from one seed; its folder is `<out>/<name>/` ([TRAINING.md](TRAINING.md)) |
| uniform-strain guess | the prediction A = C(x), the stiffness of the voxel |
| FFT-based solver stopped after n iterations | the preconditioned conjugate-gradient solver of the element equations, stopped after n iterations from zero displacement (`references`) |
| force residual | the difference of the external force and the element force of the current displacement |
