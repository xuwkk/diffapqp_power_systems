# DiffAPQP Power-System Experiments

This repository contains the power-system experiments for **DiffAPQP**, a
differentiable optimization framework for continuous affine-parametric
quadratic programs. The experiments compare DiffAPQP with
[CvxpyLayers](https://github.com/cvxgrp/cvxpylayers) in two
decision-focused learning (DfL) formulations:

- **Closed-loop DfL:** the forecast is passed through economic dispatch (ED),
and the realized redispatch (RD) cost is differentiated through the coupled
ED--RD solution maps.
- **Counterfactual DfL:** the forecaster is trained using the squared error
between the predicted and perfect-information ED values. DiffAPQP obtains
the value gradient directly without an adjoint KKT solve.

The study uses an IEEE 118-bus system, a 24-hour operational horizon, and one
year of quasi-realistic nodal weather, load, solar, and wind data derived from
the synthetic Texas system. Before solver canonicalization, the ED model has
8,952 scalar variables and 24,024 scalar constraints; the RD model has 10,584
scalar variables and 28,920 scalar constraints.

DiffAPQP is maintained separately:

- [Package and source](https://github.com/xuwkk/diffapqp)
- [Documentation](https://xuwkk.github.io/diffapqp/)
- [GridForge](https://github.com/xuwkk/gridforge), used to construct the grid
and assign the time-series data



## Reproducibility workflow

```text
TX-123BT raw data (a quasi-real power system dataset)
        |
        v
GridForge preprocessing and IEEE 118-bus data assignment
        |
        v
Accuracy-based forecaster pretraining (ABL)
        |
        v
Closed-loop and counterfactual DFL fine-tuning
        |
        v
Timing, resource, cost, and gradient evaluation
```



## Repository structure


| Path                                   | Purpose                                                            |
| -------------------------------------- | ------------------------------------------------------------------ |
| `config/118bus/`                       | IEEE 118-bus grid, data-assignment, and experiment configurations  |
| `scripts/generate_tx123bt_bus_data.sh` | Raw TX-123BT preprocessing and sanity checks                       |
| `construct_grid.py`                    | Grid generation, bus-data assignment, and line-limit scaling       |
| `run_abl.py`                           | One accuracy-based forecaster run                                  |
| `run_abl_grid_search.py`               | Accuracy-based hyperparameter search                               |
| `run_dfl.py`                           | One CvxpyLayers or DiffAPQP DfL run                                |
| `run_all_cvxpylayers.py`               | Sequential CvxpyLayers benchmark suite                             |
| `run_all_diffapqp.py`                  | Sequential DiffAPQP benchmark suite                                |
| `evaluate.py`                          | Optimization summaries, performance tables, and paper figures      |
| `evaluate_grad.py`                     | Forecast-gradient cosine-similarity tables                         |
| `utils/`                               | Datasets, models, optimization layers, training loops, and metrics |




## Environment

The publication experiments were run on Ubuntu Linux with Python 3.12, two
Intel Xeon Gold 6230R processors, and 256 GB RAM. Each benchmark process was
restricted to 32 logical CPUs. DfL training uses CPU-based optimization
layers; AbL pretraining can use a CUDA device. The following versions
reproduce the principal software environment:


| Package                      | Version          |
| ---------------------------- | ---------------- |
| Python                       | 3.12             |
| PyTorch                      | 2.13.0           |
| DiffAPQP                     | 0.1.0            |
| Custom CVXPY fork            | `v1.9.0-lapso.7` |
| CvxpyLayers                  | 1.0.0            |
| GridForge (`powergridforge`) | 1.1.6            |
| QPALM                        | 1.2.6            |
| SCS                          | 3.2.11           |
| OSQP                         | 1.1.3            |
| Clarabel                     | 0.11.1           |


Create an isolated environment and install the dependencies:

```bash
conda create -n diffapqp-power python=3.12 -y
conda activate diffapqp-power

python -m pip install torch==2.13.0
python -m pip install \
  "cvxpy @ git+https://github.com/xuwkk/cvxpy.git@v1.9.0-lapso.7"
python -m pip install \
  diffapqp==0.1.0 \
  powergridforge==1.1.6 \
  cvxpylayers==1.0.0 \
  cvxpy-summary==0.1.2 \
  qpalm==1.2.6 \
  matplotlib pyyaml tqdm psutil pandas openpyxl \
  finalert==0.1.0
```

The custom CVXPY fork is required to reproduce the explicit sample-indexed
warm-start and in-place solver-data update experiments. Standard DiffAPQP
operation without these features can use upstream CVXPY.

The complete solver study also requires Gurobi:

```bash
python -m pip install gurobipy
```

A valid Gurobi licence is required for the Gurobi experiments, line-limit
construction, and generation of the counterfactual perfect-information ED
labels. Clarabel, SCS, and OSQP are installed with CVXPY.

The batch runners use `[finalert](https://github.com/xuwkk/finalert)` for
best-effort completion notifications. Provider configuration is optional;
missing notification credentials do not stop an experiment.

## Data and grid preparation



### 1. Download the TX-123BT data

Download the
[TX-123BT archive](https://figshare.com/ndownloader/files/39478540) as
`data/raw_data.zip`:

```bash
mkdir -p data
curl -L "https://figshare.com/ndownloader/files/39478540" \
  -o data/raw_data.zip
```



### 2. Preprocess the nodal profiles

```bash
bash scripts/generate_tx123bt_bus_data.sh
```

The script extracts the archive, creates the per-bus profiles under
`data/bus_data/`, and performs random sanity checks. To delete unused raw-data
folders after successful preprocessing:

```bash
KEEP_RAW_DATA=0 bash scripts/generate_tx123bt_bus_data.sh
```



### 3. Construct the IEEE 118-bus experiment

```bash
python construct_grid.py \
  --name 118_bus \
  --generate-new-grid \
  --assign-data \
  --rescale-line-limit
```

This command reads `config/118bus/118_bus.yaml` and
`config/118bus/118_bus_data_assignment.yaml`, then writes:

- `config/118bus/118_bus.xlsx`: generated GridForge workbook;
- `config/118bus/118_bus_resolved.yaml`: resolved line limits;
- `data/118_bus_data/`: assigned and scaled bus profiles; and
- `data/118_bus_data_assignment_resolved.yaml`: reproducible data assignment.

Line-limit rescaling solves representative ED problems with Gurobi. Use
`--skip-scale N` to evaluate every N-th daily sample; the default is 2.

## Experiment configuration

The main configuration is `config/118bus/118_bus_exp.yaml`:

```yaml
random_seed: 404
T: 24
grid_xlsx_path: config/118bus/118_bus.xlsx
data_dir: data/118_bus_data
output_dir: runs
device: auto
hidden_dim: 256
num_layers: 2
pretrain_epochs: 100
early_stop_patience: 10
dfl_epochs: 5
batch_size: 32
dfl_batch_size: 32
lr: 0.005
dfl_lr: 0.00001
dfl_loss_scale: 1000000.0
```

The run identifier is
`{hidden_dim}_{num_layers}_{lr}_{batch_size}`; the default configuration
therefore writes to `runs/256_2_0.005_32/`. Command-line `--device` values
override the configuration.

The daily samples are split into 255/54/56 train/validation/test days using
seed 404. Rolling AbL windows are retained only when every day touched by a
window belongs to the same split, preventing cross-split leakage.

## Accuracy-based forecaster

Run the configured AbL model:

```bash
python run_abl.py --device cuda:0
```

Use `--device cpu` when CUDA is unavailable. The checkpoint required by DfL is
saved as:

```text
runs/256_2_0.005_32/forecaster_abl.pt
```

Run the current 36-configuration hyperparameter search with:

```bash
python run_abl_grid_search.py --device cuda:0
```

Each configuration receives its own run directory containing the best
checkpoint and train/validation/test trajectories. The current grid is
defined by `hyperparameter_grid()` in `run_abl_grid_search.py`.

## Decision-focused learning

`run_dfl.py` requires the matching AbL checkpoint described above.

### Individual runs

CvxpyLayers closed-loop baseline:

```bash
python run_dfl.py \
  --layer-type cvxpylayers \
  --dfl-mode closed-loop \
  --solver Clarabel
```

DiffAPQP reduced-KKT solution-map layer:

```bash
python run_dfl.py \
  --layer-type diffapqp \
  --dfl-mode closed-loop \
  --solver Clarabel \
  --reduced-kkt \
  --warm-start
```

Omit `--reduced-kkt` to use the full-KKT adjoint. Add `--update` only for
backends supported by the custom CVXPY interface (SCS, OSQP, and QPALM in this
study).

DiffAPQP counterfactual value-function layer:

```bash
python run_dfl.py \
  --layer-type diffapqp \
  --dfl-mode counterfactual \
  --solver Clarabel \
  --warm-start
```

On the first counterfactual run, perfect-information ED labels are generated
and cached in `runs/true_ed_cost_labels.pt`. The current label generator uses
Gurobi. Later runs reuse the same labels across methods and solver settings.

### Complete benchmark suites

The batch runners execute their configurations sequentially and bind each
child process to logical CPUs 0--31 with Linux `taskset`:

```bash
python -u run_all_cvxpylayers.py
python -u run_all_diffapqp.py
```

For a detached run:

```bash
nohup python -u run_all_cvxpylayers.py \
  > run_all_cvxpylayers.log 2>&1 &

nohup python -u run_all_diffapqp.py \
  > run_all_diffapqp.log 2>&1 &
```

Run the suites one at a time on an otherwise idle machine when comparing
runtime, CPU, or memory. Running them concurrently invalidates the resource
comparison. If the host exposes fewer than 32 logical CPUs, change the
`taskset` range in both batch runners.

## Evaluation and figures

After the benchmark trajectories are available, run:

```bash
python evaluate.py
```

This command:

- prints the ED and RD problem dimensions;
- prints closed-loop and counterfactual time and cost tables;
- selects the fastest saved DiffAPQP configuration by recorded train-plus-
validation time for SCS and Clarabel; and
- writes the publication figures to:

```text
plots/cvxpylayers_vs_best_diffapqp_closed-loop_epoch_times.pdf
plots/cvxpylayers_vs_best_diffapqp_counterfactual_epoch_times.pdf
```

`evaluate.py` currently reads `runs/256_2_0.005_32/dfl`. Update `RUN_BASE` at
the top of the file when evaluating another ABL configuration.

Print the controlled Clarabel gradient comparison with:

```bash
python evaluate_grad.py --scope first-batch
```

The comparison uses the first batch of the first DfL epoch with
backpropagation: 32 samples evaluated before any method-specific optimizer
update. Solar and wind cosine similarities include only positive forecasts,
avoiding degenerate gradients at the zero-curtailment boundary. Use
`--scope all` only as a training-path diagnostic, because later batches are
evaluated after the two methods have updated their forecasters independently.

To evaluate one saved forecaster using direct CVXPY ED and RD solves:

```bash
python evaluate_forecaster.py \
  --checkpoint-path runs/256_2_0.005_32/forecaster_abl.pt \
  --solver Gurobi \
  --device cpu
```



## Saved artifacts

AbL artifacts are stored under:

```text
runs/{hidden_dim}_{num_layers}_{lr}_{batch_size}/
├── forecaster_abl.pt
├── abl_train_trajectory.pt
├── abl_val_trajectory.pt
└── abl_test_trajectory.pt
```

DfL artifacts are stored in the `dfl/` subdirectory. Each unique method and
setting has its own prefix:

```text
CvxpyLayers:
  cvxpylayers_{mode}_{solver}

DiffAPQP closed-loop:
  diffapqp_closed-loop_{solver}_{reduced_kkt}_{warm_start}_{update}

DiffAPQP counterfactual:
  diffapqp_counterfactual_{solver}_{warm_start}_{update}
```

Each prefix has:

```text
{prefix}_forecaster_dfl.pt
{prefix}_dfl_train_trajectory.pt
{prefix}_dfl_val_trajectory.pt
{prefix}_dfl_test_trajectory.pt
{prefix}_dfl_gradient.pt
```

Trajectories contain forecast errors, operating loss, NN and optimization
forward/backward times, CPU utilization, and system-memory measurements. The
gradient file contains gradients with respect to the load, solar, and wind
forecasts for all 255 training samples during the first epoch with
backpropagation; it does not contain gradients from later epochs.

## Metric interpretation

- DfL epoch 1 is an evaluation of the pretrained ABL model and has no backward
pass. Logged epochs 2--5 perform DfL updates.
- Closed-loop `cost` is the mean realized RD operating cost in dollars.
- Counterfactual `cost` is the mean squared ED-value error with units
(/10^6)^2.
- `effective_cores_mean` is process-tree CPU usage divided by 100.
- `system_memory_peak_delta_mb` is the peak increase in total system memory
relative to the beginning of the measured block.
- The `Total h` column printed by `evaluate.py` includes recorded training,
validation, and test time.



## Reproducibility Notes and Implementation Details

- All primary experiments use random seed 404 and the same matched data split.
- Solver warm-start and update behavior is backend dependent. Clarabel and
Gurobi are reported with update marked as not available.
- SCS uses `eps_abs=eps_rel=1e-5` and `max_iters=100000`; OSQP uses
`eps_abs=eps_rel=1e-4`.
- Reduced-KKT backward solves use MINRES with `rtol=1e-9`. Full-KKT experiments
use LSQR with `atol=btol=1e-6` and `iter_lim=5000`.
- Resource measurements are meaningful only when competing workloads are
controlled. The publication runs were executed sequentially with affinity
limited to 32 logical CPUs.



## Citation

If you use this repository, please cite the accompanying paper,
*Structured Differentiable Optimization for Efficient Decision-Focused
Learning in Power Systems*, together with the DiffAPQP and GridForge software
repositories. Formal citation metadata can be added here when the public
preprint or archival version is available.

## License

This project is released under the [MIT License](LICENSE).
