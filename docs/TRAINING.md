# Training

One command trains a model. A YAML file in `configs/train/` holds the settings of one training run of the paper.

    uv run train --config configs/train/copper-fno-4-step-labels-energy-fixed.yaml --dry-run    # print the settings, start nothing
    uv run train --config configs/train/copper-fno-4-step-labels-energy-fixed.yaml              # train (a GPU is used when there is one)

The name of a run is the name of the file followed by `-s<seed>`, here `copper-fno-4-step-labels-energy-fixed-s0`. The run writes the folder `outputs/runs/<name>/` and refuses to start when it exists:

| file | content |
|---|---|
| `config.yaml` | the settings of the run |
| `trace.jsonl` | one row for each validation (step, validation error, best, rate) and one for each rewind, with its cause |
| `summary.json` | the steps, the best step, the stop reason, the rewinds, the clipped steps and the seconds |
| `best.pt` | the weight file: the best validation state, the architecture, the standardization statistics and the settings |
| `state.pt` | the full state, written every 2,000 steps and at the end; it lets the run continue |

Copy `best.pt` to `checkpoints/<name>.pt` to use the model ([INFERENCE.md](INFERENCE.md)). The exit code is 3 when the run stops as diverged and 4 when its best state is the state of step 0.

## The settings

`--set key=value` changes or adds one key (`--set seed=1`, `--set device=cpu`, `--set steps=200`); `--set key=null` removes it. `{ROOT}`, `{DATA}`, `{CHECKPOINTS}` and `{OUTPUTS}` in a string stand for the folders of `src/settings.py`.
`src/training/config.py` lists every key with its default and checks them.

| key | meaning (default) |
|---|---|
| `architecture`, `loss`, `data_set`, `material`, `seed` | the network ([NAMES.md](NAMES.md)), the loss, the data set (`matviz3d`), the material (`copper`) and the seed (0) |
| `steps` | the last training step |
| `patience`, `min_stop_step`, `failed_min_stop_step` | the stop rule (below) |
| `lambda_f` | the weight of the energy term, for `labels-energy-fixed` and for no other loss |
| `batch`, `peak`, `weight_decay`, `dropout`, `final_weight` | the batch (8), the peak learning rate (1.25e-4), the weight decay of AdamW (0), the dropout (0) and the weight of the last correction step (0: equal weights) |
| `fno_width`, `fno_modes` | the channels and the modes of the Fourier networks (32 and 8) |
| `start_states` | start the training from later states of the model and of the solver (Table 7, row 7; false) |
| `resume` | continue the run from the `state.pt` of its folder (false) |

## The configurations

One file for each training run of Tables 3, 4 and 7. Its header names the table row. The final models are `copper-fno-4-step-labels-energy-fixed` (seed 0) and `zener-8-fno-4-step-labels-energy-fixed` with `--set seed=2`.

| files | what they train |
|---|---|
| `<material>-fno-4-step-labels-energy-fixed` | the final model (Table 7, rows 1, 4, 6 and 8: the choices) |
| `copper-fno-4-step-labels-energy-fixed-<setting>`: `peak1e-3`, `batch16`, `batch32`, `wd0.01`, `wd0.1`, `dropout0.1`, `final-weight0.5` | the final model with one setting changed (rows 6 and 8) |
| `copper-fno-4-step-no-residual-labels-energy-fixed`, `copper-fno-4-step-residual-size-only-labels-energy-fixed` | the final model without the residual input (row 1) |
| `copper-unet-4-step-labels-energy-fixed-matviz3d`, `copper-unet-4-step-labels-energy-fixed-matviz3d-start-states` | the U-Net-like network on the volumes of MatViz3D (row 4), and with the start states (row 7) |
| `copper-unet-4-step-labels-energy-adaptive-matviz3d`, `zener-8-fno-4-step-labels-energy-adaptive` | the adaptive runs that give `lambda_f` of the final models |
| `<material>-unet-4-step-<loss>`, `copper-unet-{1-pass,2-step,8-step}-...`, `copper-unet-4-step-{no-residual,residual-size-only}-...` | the U-Net-like network on the earlier Voronoi volumes (rows 2, 3 and 5) |
| `<material>-fno-1-pass-labels-only` | the one-pass Fourier neural operator (row 5) |

Section 5.4 of the paper also names one run of the U-Net-like network with the number of the correction step as a further input. This run is in no table, and the repository does not hold its option. Its weight file is in the deposit, but `load_arm` refuses it.

## The seeds of the training runs

The file of a configuration holds the settings of one training run, with the seed 0 (the Zener-8 U-Net-like file has seed 1). Every other training run of the paper differs from the file in the last column and
in `--set seed=N`. A training run that stalled (its best state at step 8,000 or earlier, with more than half of its steps clipped) is reported with the others, and a run of the next seed replaces it in the comparison.

| configuration | seeds of the paper | what differs from the file |
|---|---|---|
| copper, fno-4-step, labels-energy-fixed | 0, 1, 2 | nothing; the final copper model is seed 0 |
| Zener-8, fno-4-step, labels-energy-fixed | 0, 1, 2 | nothing; the final Zener-8 model is seed 2 |
| copper, fno-4-step, labels-energy-fixed, peak 1e-3 | 0, 1, 2 | nothing |
| copper, fno-4-step, labels-energy-fixed, one of the other six settings | 0 | nothing |
| copper, fno-4-step-no-residual and fno-4-step-residual-size-only | 0, 1, 2 | nothing |
| copper, unet-4-step, labels-energy-fixed, MatViz3D, with and without start states | 0, 1, 2 | nothing; write the solver states first ([DATA.md](DATA.md)) |
| copper and Zener-8, fno-4-step or unet-4-step, labels-energy-adaptive | 0 | nothing; 36,000 steps without a stop |
| copper and Zener-8, fno-1-pass, labels-only | 0, 1, 2 | nothing |
| copper, unet-4-step, labels-energy-fixed, earlier Voronoi | 0, 1, 2, 3 | seed 0 is the file, made in two phases (below). Seeds 1 and 2: `--set min_stop_step=36000`. Seed 3: `--set min_stop_step=36000 --set failed_min_stop_step=12000`. Seed 2 stalled |
| copper, unet-4-step, labels-only | 0, 1, 2, 3 | seed 0 is the file. Seeds 1, 2 and 3: `--set min_stop_step=36000 --set failed_min_stop_step=12000`. Seed 2 stalled |
| copper, unet-4-step, energy-only | 0, 1 | seed 0 stalled. Seed 1: `--set seed=1 --set peak=2.5e-4` |
| copper, unet-4-step, labels-energy-adaptive | 0 | two phases, like seed 0 of labels-energy-fixed |
| copper, unet-1-pass, labels-energy-fixed | 0 | nothing |
| copper, unet-1-pass, energy-only | 0, 1 | seed 0 stalled. Seed 1: `--set seed=1 --set peak=2.5e-4` |
| copper, unet-2-step and unet-8-step, labels-energy-fixed | 0 | nothing |
| copper, unet-4-step-no-residual, energy-only | 0 | nothing |
| copper, unet-4-step-no-residual and unet-4-step-residual-size-only, labels-energy-fixed | 0 to 4 | nothing; the stall stop ended seeds 0, 1 and 2 of the first, and 0 and 2 of the second |
| Zener-8, unet-4-step, labels-energy-fixed | 0, 1, 2, 3 | the file is seed 1, continued with a raised limit (below). Seeds 2 and 3: `--set steps=300000`. Seed 0 stalled: `--set failed_min_stop_step=null` |
| Zener-8, unet-4-step, labels-only and labels-energy-adaptive | 0 | nothing |

## The losses and the fixed weight

For a model run at K steps, D is the mean over the steps of the mean squared error of the standardized A against the ground truth, and L_E is the mean over the steps, the volumes and the six load cases of the discrete potential energy
of the displacement, divided by a constant of the volume. D needs the ground truth and L_E does not. The warm-up w(t) rises linearly over the first 1,000 steps.

| loss | what trains |
|---|---|
| `labels-only` | D |
| `energy-only` | L_E |
| `labels-energy-adaptive` | D + w(t) lambda L_E; every 100 steps lambda moves toward the ratio of the gradient norms of D and L_E, with a moving average of factor 0.9 and a cap of 100 |
| `labels-energy-fixed` | D + w(t) lambda_F L_E with one fixed `lambda_f` |

lambda_F is the mean of the adaptive weight over the 1,500 steps before the best state of a labels-energy-adaptive run of 36,000 steps. The final models take it from two runs on the volumes of MatViz3D. Train the run, then read the weight:

    uv run train --config configs/train/copper-unet-4-step-labels-energy-adaptive-matviz3d.yaml
    uv run lambda_f --run outputs/runs/copper-unet-4-step-labels-energy-adaptive-matviz3d-s0

The command prints the value. It refuses, and says why, when the window of 1,500 steps reaches the warm-up or the trace has a gap. The configurations hold the values (Table 3 gives 3.090 and 2.629 for the final models):

| volumes | copper | Zener-8 |
|---|---|---|
| MatViz3D (the final models) | 3.0900434640264676 | 2.629131928246829 |
| earlier Voronoi volumes | 3.0454335833546127 | 2.7489415474331476 |

For Zener-8 the adaptive run is `zener-8-fno-4-step-labels-energy-adaptive`; for the earlier Voronoi volumes it is the first 36,000 steps of `<material>-unet-4-step-labels-energy-adaptive` (phase 1 below, read before a continuation moves the best state).

## The recipe

AdamW, batches of 8 of the 140 training volumes, each batch transformed by one random symmetry of the cube and one random periodic shift. The rate rises linearly over the first 1,000 steps to `peak`, is halved when 20 validations in a row bring no gain, and does not fall below 1e-5.
Gradients are clipped at a global norm of 1.0. The 20 validation volumes are scored every 100 steps and at step 0. The run keeps the state with the lowest validation error.

- **Guard.** A run returns to its best state, and halves the rate, when a validation is not finite or exceeds three times the best (a rewind). 50 skipped (non-finite) steps in a row also rewind. At most 20 rewinds are made. After the last one, 50 skipped steps in a row stop the run as diverged.
- **Stop rule.** `patience: 6000` stops a run 6,000 steps after its best state or its last rewind, never before `min_stop_step` and never after `steps`. The configurations of the final models set `min_stop_step: 36000` and `steps: 10000000`, so that the stop rule ends the run: the final copper model stopped at step 43,600 (best state at 37,600), and the final Zener-8 model at 69,500 (best state at 63,500) (Table 3).
- **Stall rule.** A run is stalled if its best state lies at step 8,000 or earlier and more than half of its steps had their gradient clipped. With `failed_min_stop_step: 12000` such a run may stop at step 12,000 instead of `min_stop_step`.

## Start states

`start_states: true` (labels-energy-fixed only) starts each volume of a batch, from step 1,001 on, from the uniform strain (probability 1/2), from the state of the network after 1 to 12 correction steps (1/4) or from the iterate of the FFT-based solver after 1 to 5 iterations (1/4)
(Table 7, row 7). The correction steps and the loss are those of a run without start states, and no gradient flows into the start. The choices come from a generator of their own, so a run of a seed makes the same batches as the run without start states.
The solver iterates of the training volumes are read from `outputs/solver-states/<data set>/<material>`, which `solver_states` writes ([DATA.md](DATA.md)).

## Continue a run

`resume: true` continues a run from `state.pt` of its folder. It refuses a change in a setting of the recipe, and allows a change of `steps` (above the step of the state), `patience`, `min_stop_step`, `failed_min_stop_step`, `state_every` and `device`.
A run stopped by a failure continues with `--set resume=true`. Two training runs of the paper had two phases:

1. Copper, unet-4-step, labels-energy-fixed, seed 0, and the adaptive run of the same configuration, on the earlier Voronoi volumes. Phase 1 trains 36,000 steps without a stop, phase 2 continues under the stop rule of the file.

       uv run train --config configs/train/copper-unet-4-step-labels-energy-fixed.yaml --set steps=36000 --set patience=null --set min_stop_step=null
       uv run train --config configs/train/copper-unet-4-step-labels-energy-fixed.yaml --set resume=true

2. Zener-8, unet-4-step, labels-energy-fixed, seed 1, stopped at its limit of 96,000 steps with its validation error still falling. The continuation raises the limit, and the stop rule ended the run at step 208,600 (best state at 202,600).

       uv run train --config configs/train/zener-8-unet-4-step-labels-energy-fixed.yaml
       uv run train --config configs/train/zener-8-unet-4-step-labels-energy-fixed.yaml --set resume=true --set steps=300000

If the first command of 2 ends by the stop rule before step 96,000, the run is complete. A run on a GPU is not repeated bit for bit, so a continuation has the same recipe and not the same weights.
