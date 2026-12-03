"""Training configuration and checkpoint loading."""

from __future__ import annotations

from dataclasses import dataclass, field, fields


@dataclass
class TrainConfig:
    problem: str
    model: str = "symplectic"           # symplectic | mlp | vanilla
    residual: str = "vector"            # vector (maps) | scalar (vanilla PINN)
    iters: int = 2000
    lr: float = 1e-4
    weight_decay: float = 1e-4
    lr_schedule: str = "constant"       # constant | cosine
    grad_clip: float = 0.0
    n_slices: int = 16                  # time slices per iteration
    n_per_slice: int = 1280             # collocation points per slice
    t_curriculum: float = 0.0           # fraction of iters to grow the horizon to T
    seed: int = 0
    device: str | None = None
    log_every: int = 100
    # collocation sampling
    sampling: str = "uniform"           # uniform | support | pushforward
    uniform_frac: float = 0.25          # uniform share of each slice
    oversample: int = 4                 # candidate pool multiplier (support)
    weight_alpha: float = 1.0           # points ~ f^alpha
    # architecture (None: the model's default)
    width: int | None = None
    depth: int | None = None
    n_layers: int | None = None
    problem_kwargs: dict = field(default_factory=dict)
    # time windows
    windows: int = 0                    # >1: composition of one map per window
    window_local: bool = False          # each window trained on its own residual
    window_sequential: bool = False     # windows trained one after another
    window_edges: list | None = None    # explicit edges (default uniform)
    # self-consistent field / moments
    field_nx: int = 128                 # Eulerian grid of the field solve
    field_nv: int = 128                 # velocity quadrature nodes
    detach_field: bool = False          # no gradient through the field solve
    field_refresh: int = 0              # >0: table refreshed every K iterations
    field_times: int = 65               # size of the table in time
    field_relax: float = 1.0            # damped Picard update of the table
    # sources
    duhamel_quad: bool = False          # source integral by quadrature
    duhamel_nodes: int = 8
    duhamel_exp: bool = False           # nodes in u = exp(-nu (t - s))
    exact_map: bool = False             # closed-form map of the problem (control)
    head_envelope: float = 0.0          # >0: Gaussian envelope in v on the PINN


# keys written by earlier versions of the training code: a checkpoint that
# carries them is accepted only if they are at these values
_ABSENT = {
    "change_of_variables": False, "lambda_jac": 0.0, "amplitude": False,
    "correction": False, "head_norm": False, "head_windows": False,
    "field_quad": "trapz", "shift_scale": 1.0, "causal_eps": 0.0,
}
# bookkeeping keys without effect on the model
_IGNORED = {"out_dir", "tag", "head_width", "head_depth", "head_weight",
            "param_grid", "detach_flow", "jac_stride"}


def config_from_dict(d: dict) -> TrainConfig:
    names = {f.name for f in fields(TrainConfig)}
    kept = {}
    for k, v in d.items():
        if k in names:
            kept[k] = v
        elif k in _ABSENT:
            if v != _ABSENT[k]:
                raise ValueError(f"checkpoint uses {k}={v!r}, which this code "
                                 "does not support")
        elif k not in _IGNORED:
            raise ValueError(f"unknown config key {k!r}")
    return TrainConfig(**kept)
