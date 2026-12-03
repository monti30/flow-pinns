# Flow-PINN: physics-informed neural networks for the characteristic flow map

Code of the numerical experiments of the paper (Section 4). Flow-PINN learns the
inverse characteristic flow map Psi_theta(t, z) -> z0 of a transport equation
and reconstructs the solution as f = f0(Psi_theta); sources are integrated
along the learned characteristics.

The functions are in the library `slpinn/`; each notebook reproduces one
experiment of the paper and calls the library. The library, the run
directories (`slpinn-s<seed>`) and the method key `"slpinn"` keep the earlier
name of the method, SL-PINN; they all refer to Flow-PINN.

| Notebook | Paper | Figures (`outputs/figures/`) |
|---|---|---|
| `00_summary.ipynb` | 4.1, overview of the cases in one and two dimensions | `summary` |
| `01_advection.ipynb` | 4.2.1, variable-speed advection | `advection` |
| `02_pendulum.ipynb` | 4.2.2, pendulum; the map composed with unseen initial conditions | `pendulum`, `pendulum_unseen` |
| `03_landau_damping.ipynb` | 4.3.1, Vlasov–Poisson, Landau damping | `landau` |
| `04_two_stream.ipynb` | 4.3.2, Vlasov–Poisson, two-stream instability; Section 2, characteristics | `two_stream`, `characteristics` |
| `05_kelvin_helmholtz.ipynb` | 4.3.3, Kelvin–Helmholtz instability (guiding-centre model) | `kelvin_helmholtz` |
| `06_advection_reaction.ipynb` | 4.4.1, advection–reaction | `advection_reaction` |
| `07_bgk_shock_tube.ipynb` | 4.4.2, nonlinear BGK, shock tube | `bgk_shock` |
| `08_high_dimension.ipynb` | 4.5, field of plane waves, d = 2, 4, 6 | `multiwave_d6`, `error_vs_memory`, `runtime` |
| `09_classical_grid.ipynb` | 4.5, the full-grid solver at increasing resolution | (rows of the figures of 08) |

Notebook 00 reads the evaluations of notebooks 01 to 07, and notebook 08
reads the rows of notebook 09 (stored in `outputs/high_dimension/grid_d*.json`);
the order above can be followed as it is. Every notebook ends with a cell
that prints the numbers quoted in the text. The figures are written to
`outputs/figures/` as PDF and PNG.

## Library

    slpinn/
      problems.py        the test problems (domain, initial condition, velocity, sources)
      models/            shear map, unconstrained map, PINN, time windows, Duhamel quadrature
      physics/           characteristic residuals, Poisson solves, field and moment tables
      training/          configuration, collocation sampling, training loop, checkpoints
      solvers/           reference solvers (1D pseudo-spectral, spectral semi-Lagrangian in
                         2, 4 and 6 dimensions, guiding centre, BGK, characteristics)
      evaluation/        errors against the references, scoring at off-grid points
      figures/           the figures of the paper
      experiments.py     the configuration of every run, run directories, train / evaluate

The configuration of every run is in `slpinn/experiments.py` (`RUNS`);
`experiments.config(case, method, seed)` returns it as a `TrainConfig`.

## Installation

    pip install -e .          # torch >= 2.2, numpy, matplotlib
    pip install jupyter       # to run the notebooks

The notebooks are run from the root of the repository. The results of the
paper were obtained with Python 3.12.3, PyTorch 2.12.1 (CUDA 13.0),
NumPy 2.5.5 and Matplotlib 3.11.2.

## Trained runs and evaluations

Each run has its own directory `outputs/<case>/<method>-s<seed>/`, with

- `config.json`: the training configuration;
- `train_time.json`: training time, iterations and peak GPU memory;
- `eval/metrics.json`, `eval/series.csv`, `eval/fields.npz`: the evaluation
  against the reference (`eval_multiwave.json` for the plane waves in
  d = 2, 4, 6, scored at off-grid points);
- `checkpoint.pt`: the trained network, for every run except
  `pendulum/pinn_large-s0` (only its evaluation is stored).

Methods: `slpinn` (Flow-PINN) and `pinn` for every case, three seeds each (0, 1, 2); the
PINN has the training budget of Flow-PINN (iterations × time slices × points
per slice). Additional runs: `pinn_large`, the PINN with a larger
budget (pendulum, two-stream, Kelvin–Helmholtz; quoted in Section 4.1), and
`exact_map`, the BGK control with the closed-form free-streaming map.

Each notebook of 01 to 08 has two switches at the top:

- `SKIP_TRAINING = True` uses the stored runs; `False` trains every seed again
  (`slpinn.experiments.train`) and replaces the stored runs.
- `EVALUATE = True` recomputes the evaluation of the runs whose checkpoint is
  present, including the reference solution (on the GPU).

With `SKIP_TRAINING = True` and `EVALUATE = False` the notebooks draw the
figures and print the numbers from the stored evaluations, on a CPU, in
seconds to a few minutes. Notebook 09 has one switch, `RUN = False`, which
reads the stored rows of the full-grid solver; `True` runs the sweeps again
(minutes for d = 2, hours for d = 4 and 6).

Not stored, computed when needed and cached:

- the reference solutions (`outputs/references/`);
- the scoring points of the high-dimension section
  (`outputs/high_dimension/points_d*.pt`, 0.3 to 0.7 GB each).

Stored caches that the figures read (delete one to recompute it on a GPU):
`outputs/pendulum/unseen.npz` (feet of the characteristics for the unseen
initial conditions), `outputs/pendulum/invariants.json` and
`outputs/high_dimension/d6_figure.npz` (slices and kinetic energy of the
six-dimensional figure; recomputing it needs the checkpoints of all seeds).

`slpinn.experiments.train(case, method, seed, iters=50)` runs a short test of
any configuration; it is written to `<method>-s<seed>-test/` and does not
replace the runs of the paper.

## Hardware

The runs of the paper were trained on one 48 GB GPU in single precision,
10 000 to 20 000 iterations per run; a run takes from 4 minutes (advection)
to about 2 hours (Flow-PINN on Landau damping, two-stream and
Kelvin–Helmholtz), with less than 4 GB of GPU memory. The references are
computed in double precision on the GPU.

The full-grid solver in six dimensions needs a 48 GB GPU up to N = 40
(34 GiB). The run with N = 48 (93 GiB) was made on the CPU with 36 threads
(set `SLPINN_CPU_WORKERS=36` before starting the kernel); the scoring of that
grid needs about 475 GB of memory, and its run time is not comparable with
the GPU rows.
