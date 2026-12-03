"""Field of plane waves: the full grid, SL-PINN and the PINN over the three
dimensions. Every error is the relative L2 error at T at the shared
off-grid points (three seeds for the networks: mean, bar = min-max)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .style import INK2, METHOD, SERIES, save

GPU_BYTES = 48 * 2 ** 30        # memory of the GPU the grid solver runs on


def _stat(runs, key="err_T"):
    v = np.array([q[key] for q in runs], dtype=float)
    return float(v.mean()), float(v.min()), float(v.max())


def error_vs_memory(data: dict, path) -> None:
    """Error at T against peak memory, one panel per dimension."""
    C = SERIES
    dims = sorted(data)
    fig, axes = plt.subplots(1, len(dims), figsize=(3.7 * len(dims), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, dims):
        blk = data[d]
        g = blk["grid"]
        ax.loglog([q["mem"] / 2 ** 30 for q in g], [q["err_T"] for q in g], "-",
                  color=C["ref"])
        gg = [q for q in g if q.get("device") != "cpu"]
        ax.loglog([q["mem"] / 2 ** 30 for q in gg], [q["err_T"] for q in gg], "o",
                  color=C["ref"], ms=3.5, label="full grid")
        gc = [q for q in g if q.get("device") == "cpu"]
        if gc:      # grids beyond the GPU memory, run on the CPU: open markers
            ax.loglog([q["mem"] / 2 ** 30 for q in gc], [q["err_T"] for q in gc], "o",
                      color=C["ref"], mfc="white", ms=4.5, label="full grid (CPU)")
        for q in g:
            ax.annotate(str(q["n"]), (q["mem"] / 2 ** 30, q["err_T"]), fontsize=6,
                        xytext=(3, 3), textcoords="offset points", color=INK2)
        for name, lab, col, mk in (("SL-PINN", METHOD, C["model"], "s"),
                                   ("PINN", "PINN", C["third"], "^")):
            runs = blk["methods"].get(name)
            if not runs:
                continue
            m, lo_, hi_ = _stat(runs)
            mem = max(q["mem"] or 0 for q in runs) / 2 ** 30
            ax.errorbar([mem], [m], yerr=[[m - lo_], [hi_ - m]], fmt=mk, color=col,
                        ms=5, capsize=2, label=lab)
        ax.axvline(GPU_BYTES / 2 ** 30, color=INK2, lw=0.8, ls=":")
        ax.set_title(f"$d={d}$")
        ax.set_xlabel("peak memory [GiB]")
    axes[0].set_ylabel("relative $L^2$ error at $T$")
    axes[-1].legend(loc="lower left")
    fig.tight_layout()
    save(fig, path)
    return fig


def runtime(data: dict, path) -> None:
    """Highest dimension: error at T against run time (grid: stepping time of
    each run, the CPU run with an open marker; SL-PINN: training time of each
    seed), and error against time for SL-PINN, the two largest GPU grids and
    the first-seed PINN."""
    C = SERIES
    dims = sorted(data)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.2, 3.0))
    sl = {d: data[d]["methods"].get("SL-PINN") for d in dims}
    pn = {d: data[d]["methods"].get("PINN") for d in dims}
    dmax = [d for d in dims if sl[d]][-1]
    g = data[dmax]["grid"]
    gg = [q for q in g if q.get("device") != "cpu"]
    gc = [q for q in g if q.get("device") == "cpu"]
    ax0.loglog([q["seconds"] for q in gg], [q["err_T"] for q in gg], "o-",
               color=C["ref"], ms=3.5, label="full grid")
    if gc:
        ax0.loglog([gg[-1]["seconds"]] + [q["seconds"] for q in gc],
                   [gg[-1]["err_T"]] + [q["err_T"] for q in gc], ":", color=C["ref"])
        ax0.loglog([q["seconds"] for q in gc], [q["err_T"] for q in gc], "o",
                   color=C["ref"], mfc="white", ms=4.5, label="full grid (CPU)")
    for q in g:
        ax0.annotate(str(q["n"]), (q["seconds"], q["err_T"]), fontsize=6, ha="right",
                     xytext=(-3, -8), textcoords="offset points", color=INK2)
    ax0.loglog([q["seconds"] for q in sl[dmax]], [q["err_T"] for q in sl[dmax]], "s",
               color=C["model"], ms=5, mec="white", mew=0.6,
               label=f"{METHOD} (training, three seeds)")
    ax0.set_xlabel("run time [s]")
    ax0.set_ylabel("relative $L^2$ error at $T$")
    ax0.set_title(f"$d={dmax}$")
    yt = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]     # the errors span less than a decade
    ax0.set_ylim(0.48, 1.06)
    ax0.set_yticks(yt)
    ax0.set_yticks([], minor=True)
    ax0.set_yticklabels([f"{v:g}" for v in yt])
    ax0.legend(fontsize=7, loc="lower left")
    for k, q in enumerate(sl[dmax]):
        ts, rel = zip(*q["series"])
        ax1.semilogy(ts, rel, color=C["model"], lw=1.2,
                     label=f"{METHOD} (three seeds)" if k == 0 else None)
    # the two largest grids of the GPU sweep (bars: standard error of the
    # estimate); the CPU grid was scored at T only
    shades = {0: 0.5, 1: 1.0}
    for k, q in enumerate(gg[-2:]):
        ts, rel, se = zip(*q["series"])
        ax1.errorbar(ts, rel, yerr=se, fmt="o-", color=C["ref"], capsize=2, ms=3.5,
                     alpha=shades[k], label=f"grid, $N={q['n']}$")
    if pn[dmax]:
        ts, rel = zip(*pn[dmax][0]["series"])
        ax1.semilogy(ts, rel, color=C["third"], lw=1.2, label="PINN")
    ax1.set_xlabel("$t$")
    ax1.set_ylabel("relative $L^2$ error")
    ax1.set_title(f"$d={dmax}$")
    ax1.legend(fontsize=7)
    fig.tight_layout()
    save(fig, path)
    return fig
