# Yield points

`tools/application/yield_points.py` repeats Table 8 and Section 5.5 of the paper: the yield points of the final copper model against those of the FFT-based solver on 100 new copper volumes
(seeds 50400 to 50499, see [DATA.md](DATA.md)) with 120 random load directions.

    uv run yield_points --volumes data/application/copper --checkpoint checkpoints/copper-fno-4-step-labels-energy-fixed-s0.pt --out outputs/yield_points

| option | meaning |
|---|---|
| `--volumes FOLDER` | folder with the files `sve_<seed>.hdf5` (datasets `voxels`, `quat`, `C_grain` and `A`, the last one from the solver) |
| `--first SEED`, `--count N` | the volumes of seeds `SEED` to `SEED + N - 1` (default 50400 and 100) |
| `--checkpoint FILE` | weight file of the model; the tool predicts A after `--steps` correction steps (default 4) in float64 |
| `--predictions FOLDER` | instead of the weight file, the files `pred_<seed>.npz` (dataset `A`) of earlier predictions |
| `--directions` | `random` (default, Table 8) or `pi-plane`, 120 directions at 3 degrees in the pi-plane of the normal stresses |
| `--rule` | `own` (default, Table 8) or `neighbors`, the slip systems of the own grain and of the six face neighbors (a voxel on a face of the cell takes its own grain in place of the missing neighbor), with 20 halvings |
| `--out FOLDER` | output folder |

For each direction, each method turns the direction into the macroscopic strain through its own effective stiffness, the stress of every voxel is resolved on the 12 slip systems of its grain,
and the yield factor, the critical voxel and the yield point follow as in the paper. The slip systems need no package. The output folder gets `yield_points.npz` (yield factors, critical
voxels and yield points of both methods) and `table_8.json` (the rows). The tool prints the rows of Table 8, one volume taking under 1 s on 4 CPU threads.

The rows of the kernel density model (the median and the range of Q_h, and the halvings with Q_h of at most 1) need the package MatViz3D-Yield,
`https://github.com/MME-NTU-KhPI/MatViz3D-Yield`, at the commit 63ed158601bb367301f17cf5faaa223eca5b2954 (Python 3.11 or 3.12). Make its folder `src` visible with `PYTHONPATH=<clone>/src`.
Without it, the tool prints the other rows and names the missing package. The five fits take about 22 minutes on 4 CPU threads, and the 20 fits of the neighbor rule take about four times as long.

## The values of the paper

| row | value |
|---|---|
| pooled relative error of the model, % | 0.09132 |
| median, 95th percentile and largest of \|d\|, % | 0.07141, 0.1556, 0.2849 |
| median of d, % | -0.07084 |
| scatter of the yield factor between the volumes, % | 2.983 |
| largest difference of the median radius, and of the 5th or 95th percentile, in a load direction, % | 0.5866, 2.316 |
| yield points in the same voxel, of 12,000 | 11,866 |
| median of Q_h, range, halvings with Q_h of at most 1, of 5 | 0.1721, 0.1428 to 0.2364, 5 |

## What differs between machines

The computation runs in float64 on the CPU and has no random part: the directions, the halvings and the query states come from fixed seeds. Another machine, another version of numpy or
another BLAS can change the last digits of a yield factor. The rows of the table then agree to the digits shown, and the number of yield points in the same voxel can change by a point where
two voxels have the same largest resolved shear stress to round-off.
