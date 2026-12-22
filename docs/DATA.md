# Data

A volume is one HDF5 file `data/<data set>/<material>/sve_<seed>.hdf5` (the folder `data/`, or `RFNO_DATA`). The volumes and the weights of the paper are deposited at
[DOI of the data and weights, added at the deposit]. Each data set can also be made again with the tools below.

## Data sets

The data sets of the code are the four names of `DATA_SETS` in `src/data/datasets.py`. The materials are `copper` (c11 = 168.4, c12 = 121.4 and c44 = 75.4 GPa, Zener ratio 3.21) and `zener-8`
(the same c11 and c12, c44 = 188.0 GPa). Each volume has 32 x 32 x 32 voxels and 1,638 grains (Table 2 of the paper). A data set has the split 140, 20 and 40: the first 140 seeds train, the next 20 validate
and the last 40 are the development test set. The seed of a training run sets its initial weights and its batches, not the split.

| name | folder | seeds | what it is |
|---|---|---|---|
| `matviz3d` (default) | `data/matviz3d/<material>/` | 50000 to 50199 | the volumes of MatViz3D of the final models |
| `matviz3d-final-test` | `data/matviz3d-final-test/<material>/` | 50280 to 50319 | the final test set of Table 4: 40 volumes of each material |
| `voronoi` | `data/voronoi/<material>/` | 1000 to 1199 | the earlier Voronoi volumes |
| `voronoi-second-test` | `data/voronoi-second-test/<material>/` | 1280 to 1319 | the second test set of the earlier Voronoi volumes |

The earlier Voronoi volumes (seeds 1000 to 1199, both materials) are already public at [https://doi.org/10.5281/zenodo.23890815](https://doi.org/10.5281/zenodo.23890815), in the folders `data/copper/` and
`data/zener-8/`. Copy them to `data/voronoi/copper/` and `data/voronoi/zener-8/`.

## The other volumes of the paper

| volumes | seeds | made with |
|---|---|---|
| new copper volumes of the application (Table 9) | 50400 to 50499 | MatViz3D, Voronoi, then `matviz3d_volume` |
| cellular automaton of MatViz3D, copper (the text on Table 6) | 51000 to 51009 | MatViz3D, cellular automaton, then `matviz3d_volume` |
| Voronoi volumes with the same nuclei and orientations, copper | 51000 to 51009 | MatViz3D, Voronoi, then `matviz3d_volume --seed-sites` |
| control and larger copper grids (Table 6) | 0 to 39 (32 voxels), 100140 to 100179 (40), 100180 to 100219 (48), 100000 to 100039 (64) | `voronoi_volumes --n <voxels>` |

The tools of [BENCHMARK.md](BENCHMARK.md) and [APPLICATION.md](APPLICATION.md) take a folder, for example `data/application/copper/`. `score --first SEED --count N` reads the folder of a data set, so put the files in
`data/matviz3d/<material>/` (or `data/voronoi/<material>/`) and name that data set. The two sets of seeds 51000 to 51009 share their seeds: give each its own root with `RFNO_DATA`.

## The earlier Voronoi volumes

    uv run voronoi_volumes --material copper --first 1000 --count 200 --procs 4
    uv run voronoi_volumes --material zener-8 --first 1000 --count 200 --procs 4

The seed fixes the seed points and the orientations of the grains, so one seed gives the same grains for both materials. The command writes `data/voronoi/<material>/sve_<seed>.hdf5`, skips a seed whose file exists and solves the
six load cases with the SOLID185 element of ANSYS in B-bar form, by conjugate gradients with a Fourier preconditioner (`src/solvers/fem/fft_solver.py`), to a relative residual of 1e-10. One volume takes about 5 s on one core.
`--n` and `--ngrain` set another grid. The larger grids of Table 6 use `--n 40`, `--n 48` and `--n 64` with n^3 // 20 grains, and `--out` for a folder of their own.

## Volumes of MatViz3D

The code of MatViz3D is at `https://github.com/MME-NTU-KhPI/MatViz3D`, branch `qml-development`.

| volumes | generator | commit of MatViz3D |
|---|---|---|
| `matviz3d`, `matviz3d-final-test`, the application volumes | Voronoi | b04b8764e10382d2dafc020341600bcf76904c22 |
| the cellular automaton and the Voronoi volumes of seeds 51000 to 51009 | cellular automaton, Voronoi | f5f17d0fd80d2d9045159b7921490a0aa1040691 |

One run of MatViz3D makes one volume. The Voronoi generator:

    QT_QPA_PLATFORM=offscreen MatViz3D --nogui --autostart --algorithm Voronoi --size 32 --points 1638 --seed <seed> --periodic --minkowski_p 2 --texture random --material Cu --np 4 --run_stress_calc --solver fft --stress_mode stiffness --output stiffness.hdf5

The cellular automaton:

    QT_QPA_PLATFORM=offscreen MatViz3D --nogui --autostart --algorithm Probability --size 32 --points 1638 --seed <seed> --periodic --prob_preset "Sphere (Circle)" --prob_matrix_mode volume --stefan_number 100 --grain_smooth 0 --texture random --material Cu --np 4 --run_stress_calc --solver fft --stress_mode stiffness --fft_gpu 0 --output stiffness.hdf5

The options `--minkowski_p 2` (the Euclidean distance), `--texture random` (random orientations) and `--periodic` (grains that continue across opposite faces) set the geometry. The stress run is needed only because MatViz3D
writes the orientations of the grains after it; its stress is not used. The volume files then follow from the stress file, for each material at once:

    uv run matviz3d_volume stiffness.hdf5 --seed <seed> --seed-sites crystallization_seeds.csv --out data/matviz3d

`stiffness.hdf5` and `crystallization_seeds.csv` are the files of one run of MatViz3D (`--seed-sites` is optional). `--materials copper` makes one material only. The command reads the grains and the Bunge angles of the run, gives
each grain the stiffness of the material and solves the six load cases as above (at most 2,000 iterations).

## The volume file

| dataset | shape | dtype | content |
|---|---|---|---|
| `voxels` | (n, n, n) | int32 | grain index of every voxel, zero-based, indexes `C_grain`; axes x, y, z |
| `quat` | (G, 4) | float64 | orientation quaternion (w, x, y, z) of every grain |
| `C_grain` | (G, 6, 6) | float64 | stiffness of every grain in Mandel notation, Pa |
| `A` | (n, n, n, 6, 6) | float64 | the ground truth: `A[x, y, z, i, k]` is the stress component i per unit strain k, Pa |
| `sigma_avg` | (6, 6) | float64 | volume mean of `A @ E` with E = 1e-4 I; column k is the mean stress of load k, Pa |
| `iters` | (6,) | int64 | solver iterations of the six load cases |

The Mandel order is xx, yy, zz, xy, yz, xz, so the shear rows and columns carry the factor sqrt 2 and the 6 x 6 rotation of a grain is orthogonal. The attributes name the seed, the material, the constants and the solver tolerance.
The code reads `voxels`, `C_grain` and `A` only.

## Solver states

The start states of Table 8 (row 7) need the iterates of the solver on the training volumes:

    uv run solver_states --data-set matviz3d --material copper --procs 4

This writes `outputs/solver-states/matviz3d/copper/state_<seed>.npz` for the 140 training volumes and `manifest.json`, which the trainer checks ([TRAINING.md](TRAINING.md)).
