"""Training loop for SL-PINN and for the PINN baseline.

Per iteration:
  1. sample stratified time slices and phase-space collocation points
     (uniform, on the support of f_theta, or pushed forward from f0);
  2. self-consistent problems: the field at the sampled slices, from a
     per-step Eulerian solve (differentiable unless `detach_field`) or from a
     time table refreshed every `field_refresh` iterations (Picard iteration);
  3. the characteristic residual: vector residual of the map Psi_theta
     (SL-PINN) or scalar residual of f_theta (PINN);
  4. AdamW step (cosine schedule and gradient clipping optional).

There is no initial-condition or boundary loss: Psi(0, .) = id holds in every
architecture and x-periodicity is built into the coordinate features.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from ..device import default_dtype, pick_device
from ..models import make_flow_map
from ..models.duhamel import DuhamelQuadrature, ExactFlow
from ..models.mlp import VanillaPINN
from ..models.windowed import WindowedFlow
from ..physics.coupling import FieldCoupling, FieldTable, MomentCoupling
from ..physics.moments import maxwellian
from ..physics.residuals import (reconstruct_f, scalar_residual,
                                 transport_residual, vector_residual)
from ..problems import Problem, make_problem
from .config import TrainConfig, config_from_dict
from .sampling import sample_collocation, sample_times


def build_model(cfg: TrainConfig, problem: Problem, device, dtype):
    kwargs = {}
    if cfg.width is not None:
        kwargs["width"] = cfg.width
    if cfg.depth is not None:
        kwargs["depth"] = cfg.depth
    halves = problem.axis_half_lengths()
    if cfg.model == "vanilla":
        model = VanillaPINN(problem.dim, problem.f0,
                            periodic_half_length=problem.periodic_half_length,
                            space_dim=problem.space_dim,
                            periodic_half_lengths=halves,
                            envelope=cfg.head_envelope, **kwargs)
        return model.to(device=device, dtype=dtype)
    if cfg.n_layers is not None and cfg.model == "symplectic":
        kwargs["n_layers"] = cfg.n_layers
    kwargs["periodic_half_lengths"] = halves
    if cfg.exact_map:
        model = ExactFlow(problem)
    elif cfg.windows > 1:
        model = WindowedFlow([make_flow_map(cfg.model, problem.dim,
                                            problem.periodic_half_length,
                                            space_dim=problem.space_dim,
                                            **kwargs)
                              for _ in range(cfg.windows)], problem.t_final,
                             edges=cfg.window_edges)
    else:
        model = make_flow_map(cfg.model, problem.dim,
                              problem.periodic_half_length,
                              space_dim=problem.space_dim, **kwargs)
    if cfg.duhamel_quad:
        rate = None
        if problem.moment_source:
            nu = problem.relax_nu
        elif problem.variable_rate:     # S(t, z) integrated on the characteristic
            nu, rate = 0.0, problem.rate
        else:                           # constant rate S = -nu
            z0 = torch.zeros(1, problem.dim)
            nu = -float(problem.rate(torch.zeros(1), z0)[0])
        model = DuhamelQuadrature(model, problem.f0, nu,
                                  problem, cfg.field_times, cfg.field_nx,
                                  cfg.duhamel_nodes,
                                  exp_nodes=cfg.duhamel_exp, rate=rate)
    return model.to(device=device, dtype=dtype)


class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.device = pick_device(cfg.device)
        self.dtype = default_dtype(self.device)
        torch.manual_seed(cfg.seed)

        self.problem = p = make_problem(cfg.problem, **cfg.problem_kwargs)
        self.model = build_model(cfg, p, self.device, self.dtype)

        if cfg.model == "vanilla":
            if cfg.residual != "scalar":
                raise ValueError("the PINN has no flow map: use residual='scalar'")
            self.f_fn = lambda t, z: self.model(t, z)
        else:
            self.f_fn = reconstruct_f(self.model, p.f0)

        if cfg.sampling not in ("uniform", "support", "pushforward"):
            raise ValueError(f"unknown sampling strategy {cfg.sampling!r}")
        self._pushforward_fn = None
        if cfg.sampling == "pushforward":
            if p.sample_f0 is None or cfg.model == "vanilla" \
                    or isinstance(self.model, DuhamelQuadrature):
                raise ValueError("pushforward sampling needs a plain flow map "
                                 "and a problem with a sample_f0 hook")
            self._pushforward_fn = lambda t, z0: self.model.inverse(t, z0)
        # 'support': points drawn ~ f_theta at the slice time, mixed with a
        # uniform fraction
        self._sample_weight_fn = self.f_fn if cfg.sampling == "support" else None

        if cfg.window_local and cfg.windows < 2:
            raise ValueError("window_local needs windows >= 2")
        if cfg.window_sequential and not cfg.window_local:
            raise ValueError("window_sequential needs window_local")

        # field_nx / field_nv are the x / y sizes for the guiding-centre model
        self.coupling = FieldCoupling(p, cfg.field_nx, cfg.field_nv,
                                      self.device, self.dtype) \
            if p.has_field else None
        if p.moment_source and cfg.field_refresh <= 0:
            raise ValueError("BGK moments are computed on a table: set "
                             "field_refresh > 0")
        self.field_table = None
        if p.has_field and cfg.field_refresh > 0:
            self.field_table = FieldTable(self.coupling.grid, p.t_final,
                                          cfg.field_times, cfg.field_relax,
                                          self.device, self.dtype)
        self.moment_table = None
        if p.moment_source:
            self.moment_coupling = MomentCoupling(p, cfg.field_nx, cfg.field_nv,
                                                  self.device, self.dtype)
            self.moment_table = FieldTable(self.moment_coupling.grid, p.t_final,
                                           cfg.field_times, cfg.field_relax,
                                           self.device, self.dtype)

        self._has_params = any(True for _ in self.model.parameters())
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr,
                                     weight_decay=cfg.weight_decay) \
            if self._has_params else None
        self.sched = None
        if cfg.lr_schedule == "cosine" and self._has_params:
            self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.opt, T_max=max(1, cfg.iters), eta_min=0.02 * cfg.lr)
        elif cfg.lr_schedule not in ("constant", "cosine"):
            raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")
        self.history: list[dict] = []

    # ------------------------------------------------------------------

    def _horizon(self, it: int) -> float:
        """Time-curriculum horizon fraction at iteration `it` (1-based)."""
        c = self.cfg.t_curriculum
        if c <= 0:
            return 1.0
        return min(1.0, 0.1 + 0.9 * it / max(1.0, c * self.cfg.iters))

    def _velocity(self, t, z, field_grid, slice_index):
        e = self.coupling.at(field_grid, z, slice_index) \
            if field_grid is not None else None
        return self.problem.phase_velocity(t, z, e)

    def _batch_forcing(self, batch, t_slices):
        """Forcing g(t, z) at the batch points, as a closure (or None).

        BGK: g = nu M[rho, u, T](t, x, v), with the moments interpolated from
        the table at the slices of the batch."""
        p = self.problem
        if p.moment_source:
            grid = self.moment_table.at_times(t_slices)
            prim = self.moment_coupling.at(grid, batch.z, batch.slice_index)
            g = p.relax_nu * maxwellian(prim[:, 0], prim[:, 1:2],
                                        prim[:, 2], batch.z[:, 1:2])
            return lambda t_, z_: g
        return p.forcing

    def _main_residual(self, t, z, velocity, forcing=None) -> torch.Tensor:
        """Per-point squared residual of the unknown (map or f)."""
        cfg, p = self.cfg, self.problem
        if forcing is None:
            forcing = p.forcing
        if cfg.model != "vanilla" and cfg.residual == "vector":
            if cfg.window_local:
                return self._flow().local_residual(t, z, velocity).pow(2).sum(dim=-1)
            return vector_residual(self.model, t, z, velocity).pow(2).sum(dim=-1)
        if p.has_source:
            return transport_residual(self.f_fn, t, z, velocity,
                                      p.rate, forcing).pow(2)
        return scalar_residual(self.f_fn, t, z, velocity).pow(2)

    def _sequential_window(self, it: int):
        """Sequential windows: window k trains alone on its own time interval
        with the earlier windows frozen, with a fresh optimiser and cosine
        schedule per window and the field table refreshed against the
        converged past. Returns (k, t_lo, t_hi)."""
        K = self.cfg.windows
        per = max(1, self.cfg.iters // K)
        k = min(K - 1, (it - 1) // per)
        if k != getattr(self, "_cur_window", None):
            self._cur_window = k
            params = list(self._flow().flows[k].parameters())
            self.opt = torch.optim.AdamW(params, lr=self.cfg.lr,
                                         weight_decay=self.cfg.weight_decay)
            self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.opt, T_max=per, eta_min=0.02 * self.cfg.lr) \
                if self.cfg.lr_schedule == "cosine" else None
            self._force_refresh = True
        e = self.p_edges
        return k, float(e[k]), float(e[k + 1])

    def _flow(self):
        return self.model.flow if hasattr(self.model, "flow") else self.model

    def step(self) -> dict:
        cfg, p = self.cfg, self.problem
        it = len(self.history) + 1
        if cfg.window_sequential:
            if not hasattr(self, "p_edges"):
                self.p_edges = self._flow().edges.tolist()
            k, t_lo, t_hi = self._sequential_window(it)
            t_slices = t_lo + sample_times(cfg.n_slices, t_hi - t_lo,
                                           self.device, self.dtype)
        else:
            t_slices = sample_times(cfg.n_slices, p.t_final * self._horizon(it),
                                    self.device, self.dtype)

        if cfg.field_refresh > 0 and ((it - 1) % cfg.field_refresh == 0
                                      or getattr(self, "_force_refresh", False)):
            self._force_refresh = False
            if isinstance(self.model, DuhamelQuadrature):
                # time-ordered (Gauss-Seidel) Picard sweep into the model's
                # own table; moments of the full f (transport + source part)
                self.model.sweep(lambda tt: self.moment_coupling.grid(self.f_fn, tt),
                                 relax=cfg.field_relax)
                self.moment_table.values = self.model.table.clone()
            else:
                win = (t_lo, t_hi) if cfg.window_sequential else None
                for tab in (self.field_table, self.moment_table):
                    if tab is not None:
                        tab.refresh(self.f_fn, window=win)

        if not self._has_params:
            # closed-form map: only the Picard refreshes run
            return {"loss": 0.0, "loss_char": 0.0}

        field_grid = None
        if self.field_table is not None:
            field_grid = self.field_table.at_times(t_slices)
        elif p.has_field:
            field_grid = self.coupling.grid(self.f_fn, t_slices)
            if cfg.detach_field:
                field_grid = field_grid.detach()

        batch = sample_collocation(p, cfg.n_slices, cfg.n_per_slice,
                                   self.device, self.dtype,
                                   weight_fn=self._sample_weight_fn,
                                   uniform_frac=cfg.uniform_frac,
                                   oversample=cfg.oversample,
                                   weight_alpha=cfg.weight_alpha,
                                   t_slices=t_slices,
                                   pushforward_fn=self._pushforward_fn)
        velocity = self._velocity(batch.t, batch.z, field_grid,
                                  batch.slice_index)
        forcing = self._batch_forcing(batch, t_slices)
        loss = self._main_residual(batch.t, batch.z, velocity, forcing).mean()
        return self._finish_step(loss)

    def _finish_step(self, loss) -> dict:
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if self.cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                           self.cfg.grad_clip)
        self.opt.step()
        if self.sched is not None:
            self.sched.step()
        return {"loss": loss.item(), "loss_char": loss.item()}

    def train(self, run_dir: str | Path) -> Path:
        cfg = self.cfg
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for it in range(1, cfg.iters + 1):
            rec = self.step()
            rec["iter"] = it
            self.history.append(rec)
            if it % cfg.log_every == 0 or it == 1:
                rate = it / (time.time() - t0)
                print(f"[{self.problem.name}/{cfg.model}] iter {it:6d}  "
                      f"loss={rec['loss']:.3e}  ({rate:.1f} it/s)", flush=True)
                if not torch.isfinite(torch.tensor(rec["loss"])):
                    print("non-finite loss, stopping early", flush=True)
                    break
        self.train_seconds = time.time() - t0
        self.save(run_dir)
        return run_dir

    def save(self, run_dir: Path) -> None:
        torch.save({"model_state": self.model.state_dict(),
                    "config": asdict(self.cfg)}, run_dir / "checkpoint.pt")
        with open(run_dir / "history.json", "w") as fh:
            json.dump(self.history, fh)
        if hasattr(self, "train_seconds"):
            rec = {"seconds": self.train_seconds, "iters": len(self.history)}
            if self.device.type == "cuda":
                rec["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(self.device)
            (run_dir / "train_time.json").write_text(json.dumps(rec))
        print(f"saved checkpoint and history to {run_dir}")


def load_checkpoint(path: str | Path, device=None):
    """Rebuild model, problem and f_fn from a checkpoint (file or run dir)."""
    path = Path(path)
    if path.is_dir():
        path = path / "checkpoint.pt"
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(blob["config"])
    device = pick_device(cfg.device if device is None else device)
    dtype = default_dtype(device)
    problem = make_problem(cfg.problem, **cfg.problem_kwargs)
    model = build_model(cfg, problem, device, dtype)
    model.load_state_dict(blob["model_state"])
    model.eval()
    if cfg.model == "vanilla":
        f_fn = lambda t, z: model(t, z)  # noqa: E731
    else:
        f_fn = reconstruct_f(model, problem.f0)
    return model, problem, f_fn, cfg
