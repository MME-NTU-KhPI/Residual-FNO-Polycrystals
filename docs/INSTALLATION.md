# Installation

## Requirements

| what | needed for | version of the runs of the paper |
|---|---|---|
| Linux, Python 3.10 to 3.12 | everything (torch 2.3.1 has no wheel for 3.13) | Python 3.12.3 |
| [uv](https://docs.astral.sh/uv/) | the environment | 0.12.20 |
| NVIDIA GPU with CUDA 11.8 drivers | training and the time measurement (prediction, scoring and the tests run on the CPU) | RTX A5000 24 GB |

## Steps

1. Clone the repository and enter it.

       git clone https://github.com/MME-NTU-KhPI/Residual-FNO-Polycrystals.git
       cd Residual-FNO-Polycrystals

2. Create the environment. This makes `.venv/` with torch 2.3.1+cu118, the test tools and the project in editable mode.

       uv sync --all-extras

   A bare `uv sync` removes the extras again, so always add `--all-extras`. For another CUDA build, change the `pytorch-cu118` index in `pyproject.toml`.

3. Get the data and the trained weights ([DATA.md](DATA.md), [INFERENCE.md](INFERENCE.md)).

4. Check the installation. The tests need no GPU and no data.

       OMP_NUM_THREADS=4 uv run pytest

## Folders

The code reads and writes three folders. Git ignores them. Set the variable to use another place.

| variable | default | content |
|---|---|---|
| `RFNO_DATA` | `data/` | the HDF5 volumes, `data/<data set>/<material>/sve_<seed>.hdf5` |
| `RFNO_CHECKPOINTS` | `checkpoints/` | the weight files |
| `RFNO_OUTPUTS` | `outputs/` | the run folders of the trainer, the predictions and the result files |

## Threads

The CPU commands use the threads that `OMP_NUM_THREADS` names. The runs of the paper used 4.

## Why the versions are pinned

`pyproject.toml` fixes torch 2.3.1, numpy 1.26.4 and scipy 1.13.1, and `uv.lock` fixes the rest. Without the pins, a fresh machine resolves newer numpy and scipy versions than the runs of the paper used.
