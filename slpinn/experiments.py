"""The runs of the paper: one training configuration per test case and method.

Every SL-PINN run and every PINN run is repeated with seeds 0, 1 and 2. The
PINN has the training budget of SL-PINN (iterations x time slices x points
per slice). Run directories are

    outputs/<case>/<method>-s<seed>/      checkpoint.pt, eval/, train_time.json

Methods: "slpinn" and "pinn" for every case; "pinn_large" is the PINN with a
larger budget (pendulum, two-stream, Kelvin-Helmholtz; quoted in Section 4.1),
"exact_map" the BGK control with the closed-form free-streaming map.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .training.config import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
REFERENCES = OUTPUTS / "references"      # reference solutions (cached, not shipped)
FIGURES = OUTPUTS / "figures"
SEEDS = (0, 1, 2)

# optimiser shared by every run
_OPT = dict(lr=1e-3, lr_schedule="cosine", grad_clip=1.0)
# shear map with 6 layers, conditioners of width 128 and depth 3
_SHEAR = dict(model="symplectic", width=128, depth=3, n_layers=6)
_PINN = dict(model="vanilla", residual="scalar")
# shear map, K sequential windows on their local residuals
_SEQ = dict(window_local=True, window_sequential=True)
# damped Picard iteration of the field table (Vlasov-Poisson, guiding centre)
_PICARD = dict(detach_field=True, field_refresh=250, field_relax=0.5,
               window_local=True, windows=8, t_curriculum=0.5)
_MULTIWAVE = dict(problem_kwargs={"eps": 0.8, "omega3": 1.0}, field_nx=32, field_nv=32)
_BGK = dict(problem="bgk_shock", problem_kwargs={"nu": 100.0}, iters=10000,
            field_nx=384, field_nv=96, field_times=151)

RUNS = {
    # 4.2 prescribed velocity
    "advection": {
        "slpinn": dict(problem="varadv", model="mlp", iters=15000, **_OPT),
        "pinn": dict(problem="varadv", iters=15000, **_PINN, **_OPT),
    },
    "pendulum": {
        "slpinn": dict(problem="pendulum", iters=20000, n_per_slice=640,
                       sampling="support", oversample=16, windows=10,
                       **_SEQ, **_SHEAR, **_OPT),
        "pinn": dict(problem="pendulum", iters=20000, n_per_slice=640,
                     t_curriculum=0.5, **_PINN, **_OPT),
        "pinn_large": dict(problem="pendulum", iters=15000, t_curriculum=0.5,
                           **_PINN, **_OPT),
    },
    # 4.3 self-consistent velocity
    "landau": {
        "slpinn": dict(problem="landau_k05", problem_kwargs={"alpha": 0.05},
                       iters=15000, n_per_slice=640, field_nx=64, field_times=81,
                       **_PICARD, **_SHEAR, **_OPT),
        "pinn": dict(problem="landau_k05", problem_kwargs={"alpha": 0.05},
                     iters=15000, n_per_slice=640, field_nx=64, t_curriculum=0.5,
                     **_PINN, **_OPT),
    },
    "two_stream": {
        "slpinn": dict(problem="two_stream", iters=15000, n_per_slice=640,
                       field_nx=64, field_times=201, **_PICARD, **_SHEAR, **_OPT),
        "pinn": dict(problem="two_stream", iters=15000, n_per_slice=640,
                     t_curriculum=0.5, **_PINN, **_OPT),
        "pinn_large": dict(problem="two_stream", iters=15000, t_curriculum=0.5,
                           **_PINN, **_OPT),
    },
    "kelvin_helmholtz": {
        "slpinn": dict(problem="guiding_center", iters=20000, n_per_slice=640,
                       field_nx=64, field_nv=32, field_times=81,
                       window_edges=[0.0, 8.0, 12.0, 14.0, 16.0, 17.0, 18.0, 19.0, 20.0],
                       **_PICARD, **_SHEAR, **_OPT),
        "pinn": dict(problem="guiding_center", iters=20000, n_per_slice=640,
                     t_curriculum=0.5, **_PINN, **_OPT),
        "pinn_large": dict(problem="guiding_center", iters=15000, t_curriculum=0.5,
                           **_PINN, **_OPT),
    },
    # 4.4 sources
    "advection_reaction": {
        "slpinn": dict(problem="advreact", model="mlp", iters=15000,
                       duhamel_quad=True, duhamel_nodes=16, **_OPT),
        "pinn": dict(problem="advreact", iters=15000, **_PINN, **_OPT),
    },
    "bgk_shock": {
        "slpinn": dict(field_refresh=2500, duhamel_quad=True, duhamel_nodes=16,
                       duhamel_exp=True, **_BGK, **_SHEAR, **_OPT),
        "pinn": dict(width=256, depth=5, sampling="support", oversample=8,
                     field_refresh=500, field_relax=0.5, head_envelope=3.0,
                     **_BGK, **_PINN, **_OPT),
        # closed-form map, same quadrature and table: three Picard sweeps
        "exact_map": dict(problem="bgk_shock", problem_kwargs={"nu": 100.0},
                          iters=3, lr=1e-3, n_slices=4, n_per_slice=64,
                          field_nx=384, field_nv=96, field_times=151,
                          field_refresh=1, duhamel_quad=True, duhamel_nodes=16,
                          duhamel_exp=True, exact_map=True, **_SHEAR),
    },
    # 4.5 high dimension (d = 2 is the pendulum)
    "multiwave_d4": {
        "slpinn": dict(problem="multiwave_2d", iters=20000, n_per_slice=640,
                       sampling="pushforward", weight_alpha=0.5, windows=20,
                       **_MULTIWAVE, **_SEQ, **_SHEAR, **_OPT),
        "pinn": dict(problem="multiwave_2d", iters=20000, n_per_slice=640,
                     t_curriculum=0.5, sampling="support", oversample=16,
                     width=256, depth=5, **_MULTIWAVE, **_PINN, **_OPT),
    },
    "multiwave_d6": {
        "slpinn": dict(problem="multiwave_3d", iters=20000, n_per_slice=640,
                       sampling="pushforward", weight_alpha=0.5, windows=20,
                       **_MULTIWAVE, **_SEQ, **_SHEAR, **_OPT),
        "pinn": dict(problem="multiwave_3d", iters=20000, n_per_slice=640,
                     t_curriculum=0.5, sampling="support", oversample=16,
                     width=256, depth=5, **_MULTIWAVE, **_PINN, **_OPT),
    },
    "separable_d6": {
        "slpinn": dict(problem="pendulum_3d", iters=20000, n_per_slice=640,
                       sampling="support", oversample=16, windows=10,
                       **_SEQ, **_SHEAR, **_OPT),
        "pinn": dict(problem="pendulum_3d", iters=20000, n_per_slice=640,
                     t_curriculum=0.5, sampling="support", oversample=16,
                     width=256, depth=5, **_PINN, **_OPT),
    },
}

# seeds of the runs quoted in the paper (the others have three)
_SEEDS = {("bgk_shock", "exact_map"): (0,), ("pendulum", "pinn_large"): (0,),
          ("two_stream", "pinn_large"): (0,), ("kelvin_helmholtz", "pinn_large"): (0,)}


def seeds(case: str, method: str) -> tuple:
    return _SEEDS.get((case, method), SEEDS)


# names printed for the run keys; "SL-PINN" is the key of the method in
# invariants.json and scan.json, written under the earlier name of the method
LABELS = {"slpinn": "Flow-PINN", "SL-PINN": "Flow-PINN", "pinn": "PINN",
          "pinn_large": "PINN, larger budget", "exact_map": "exact map"}


def label(key: str) -> str:
    """Name of a method in printed output (other keys are returned as they are)."""
    return LABELS.get(key, key)


def config(case: str, method: str, seed: int = 0, **overrides) -> TrainConfig:
    kw = dict(RUNS[case][method])
    kw.update(seed=seed, **overrides)
    return TrainConfig(**kw)


def run_dir(case: str, method: str, seed: int = 0) -> Path:
    return OUTPUTS / case / f"{method}-s{seed}"


def train(case: str, method: str, seed: int = 0, device=None, **overrides) -> Path:
    """Train one run and write it to its run directory. `overrides` change
    the configuration (e.g. iters=50 for a quick test); the directory is then
    <method>-s<seed>-test, so that the runs of the paper are not replaced."""
    from .training.trainer import Trainer
    cfg = config(case, method, seed, device=device, **overrides)
    out = run_dir(case, method, seed)
    if overrides:
        out = out.with_name(out.name + "-test")
    Trainer(cfg).train(out)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    return out


def train_all(case: str, methods=("slpinn", "pinn"), device=None, **overrides):
    return [train(case, m, s, device=device, **overrides)
            for m in methods for s in seeds(case, m)]


def available(case: str, method: str) -> list[Path]:
    """Evaluated run directories of a method, in the order of the seeds."""
    out = []
    for s in seeds(case, method):
        d = run_dir(case, method, s)
        if (d / "eval" / "metrics.json").exists() or (d / "eval_multiwave.json").exists():
            out.append(d)
    return out


def trained(case: str, method: str) -> list[int]:
    """Seeds of a method whose checkpoint is in its run directory."""
    return [s for s in seeds(case, method)
            if (run_dir(case, method, s) / "checkpoint.pt").exists()]


def evaluate(case: str, method: str, seed: int = 0, device=None) -> dict:
    """Evaluate a trained run against the reference of its case; writes its
    eval/ directory (and eval_multiwave.json in four and six dimensions)."""
    from .evaluation import grid, multiwave, separable6d
    rd = run_dir(case, method, seed)
    if case in ("multiwave_d4", "multiwave_d6"):
        return multiwave.evaluate_run(rd, OUTPUTS / "high_dimension", device)
    if case == "separable_d6":
        return separable6d.evaluate_run(rd, OUTPUTS / "separable_d6" / "pendulum_1d.pt",
                                        device)
    return grid.evaluate_run(rd, REFERENCES, device)


def series(case: str, method: str) -> list[dict]:
    """eval/series.csv of every evaluated seed of a method."""
    from .figures.cases import read_series
    return [read_series(d) for d in available(case, method)
            if (d / "eval" / "series.csv").exists()]


def metrics(case: str, method: str) -> list[dict]:
    from .figures.cases import read_metrics
    return [read_metrics(d) for d in available(case, method)
            if (d / "eval" / "metrics.json").exists()]


def errors(case: str, method: str):
    """Relative L2 error at T and averaged over time, one entry per seed."""
    import numpy as np
    s = series(case, method)
    return (np.array([q["rel_l2"][-1] for q in s]),
            np.array([q["rel_l2"].mean() for q in s]))


def pm(v, fmt=".3g") -> str:
    """mean +- standard deviation over the seeds."""
    import numpy as np
    v = np.asarray(v, dtype=float)
    return f"{v.mean():{fmt}} +- {v.std():.2g}" if len(v) > 1 else f"{v[0]:{fmt}}"
