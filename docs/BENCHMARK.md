# Time measurement

`tools/benchmark/timing.py` repeats Table 6 and Section 5.3 of the paper: the time per volume of the final copper model after K = 1, 2, 4 and 8 correction steps, and the time in which the
FFT-based solver reaches the same error, on one GPU.

    uv run timing --volumes data/matviz3d/copper --checkpoint checkpoints/copper-fno-4-step-labels-energy-fixed-s0.pt --out outputs/timing.json

| option | meaning |
|---|---|
| `--volumes FOLDER` | folder with the files `sve_<seed>.hdf5` (datasets `voxels`, `C_grain` and `A`, see [DATA.md](DATA.md)) |
| `--first SEED`, `--count N` | the volumes of seeds `SEED` to `SEED + N - 1`; the default is the 40 volumes of the development test set, seeds 50160 to 50199 |
| `--checkpoint FILE` | weight file of the final copper model |
| `--out FILE` | JSON file for the result |
| `--calls N` | timed calls of each cell (default 10) |
| `--device` | `cuda` (default), `cuda:0` or `cpu`; on the CPU, `--count 2 --calls 3` makes a short check |

One call takes all the volumes with their six load cases and returns the tensor A, and the time is given per volume. The model runs K = 1, 2, 4 and 8 steps, the solver 1 to 8 iterations,
each with the TensorFloat-32 mode of the convolutions off and on (the matrix products stay in single precision). Two passes time every cell, the second in the reverse order, each by the median of 10 timed
calls after 3 untimed calls, and the time of a cell is the mean of the two passes. A GPU is warmed up for 60 s before each pass. The tool also computes the pooled relative error of each route against the
ground truth, takes for each K the fewest solver iterations with an error at or below that of the model, and prints the columns of Table 6 and the slopes of the times.

The run takes about 8 minutes on the GPU of the paper. The JSON file holds the times of both passes, the errors, the table, the slopes, the GPU, the versions of torch and CUDA, and the number of threads.

## The hardware and the versions of the paper

One NVIDIA RTX A5000 GPU (driver 595.91.07), torch 2.3.1+cu118, CUDA 11.8, Python 3.12.3, code not compiled by the compiler of PyTorch. The run started only when no other process used more than 5 % of a CPU core or of the GPU, with one CPU thread pinned to one core; the tool uses one CPU thread on a GPU and does not pin it.

## What differs between machines

| column of Table 6 | other machine |
|---|---|
| error of the model and of the solver, iterations to reach the error | the same to the last digits of the table; the single-precision convolutions of another GPU or another cuDNN can change the last digit |
| time per volume, ratio of model to solver | differs with the GPU, the driver and the clocks; run the tool alone on the GPU |

The paper values are 3.017, 0.7140, 0.09230 and 0.03679 % for K = 1, 2, 4 and 8, reached by 2, 3, 4 and 5 solver iterations, with 6.989, 12.63, 23.40 and 44.93 ms per volume for the model
and 6.289, 7.711, 9.136 and 10.56 ms for the solver.
