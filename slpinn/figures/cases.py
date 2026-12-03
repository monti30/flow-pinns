"""Figures of the test cases: maps of the reference, of SL-PINN and of its
error over a row of curves (error against time for every seed, and one
diagnostic per case)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .style import C_GREY, C_PINN, C_REF, C_SL, DIV, METHOD, SEQ, SERIES, WIDTH, save

# three rows of maps of ~1.5 in and a row of curves: figure and caption fit
# on one page
MAPS_HEIGHT = 6.4


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------

def read_series(run_dir) -> dict:
    """eval/series.csv of a run as a dict of arrays."""
    with open(Path(run_dir) / "eval" / "series.csv") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for k in rows[0]:
        try:
            out[k] = np.array([float(r[k]) for r in rows])
        except ValueError:
            pass
    return out


def read_metrics(run_dir) -> dict:
    return json.loads((Path(run_dir) / "eval" / "metrics.json").read_text())


# ---------------------------------------------------------------------------
# drawing blocks
# ---------------------------------------------------------------------------

def maps_figure(n: int, n_curves: int, extra_rows: int = 0):
    """Three rows of n maps, a column of colour bars, and a row of n_curves
    panels below, on one grid: the colour bars share one column and the
    panels of curves end at the right edge of the maps. With `extra_rows`,
    as many rows of n_curves panels are added at the bottom; they are
    returned after the first row in `lines`."""
    unit = MAPS_HEIGHT / 4.12                    # height of one row of maps
    fig = plt.figure(figsize=(WIDTH, MAPS_HEIGHT + 1.12 * unit * extra_rows),
                     layout="constrained")
    gs = fig.add_gridspec(4 + extra_rows, n + 1, width_ratios=[1.0] * n + [0.06],
                          height_ratios=[1.0, 1.0, 1.0] + [1.12] * (1 + extra_rows))
    axs = np.array([[fig.add_subplot(gs[r, c]) for c in range(n)] for r in range(3)])
    for ax in axs.flat:
        if ax is not axs[0, 0]:
            ax.sharex(axs[0, 0])
            ax.sharey(axs[0, 0])
    for r in range(3):
        for c in range(n):
            axs[r, c].tick_params(labelbottom=(r == 2), labelleft=(c == 0))
    caxs = [fig.add_subplot(gs[r, n]) for r in range(3)]
    lines = []
    for r in range(3, 4 + extra_rows):
        sub = gs[r, :n].subgridspec(1, n_curves)
        lines += [fig.add_subplot(sub[0, k]) for k in range(n_curves)]
    return fig, axs, caxs, lines


def cbar(fig, im, cax, label, **kw):
    """Colour bar in its own axes (column of maps_figure)."""
    cb = fig.colorbar(im, cax=cax, **kw)
    cb.ax.grid(False)
    cb.set_label(label)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.5, length=2)
    if "ticks" not in kw:
        cb.formatter.set_powerlimits((-2, 3))
        cb.update_ticks()
    return cb


def handle(color, label, ls="-", marker=None):
    return Line2D([], [], color=color, ls=ls, marker=marker, ms=4, lw=1.3,
                  label=label)


def error_panel(ax, sl: list[dict], pinn: list[dict], legend=True) -> None:
    """Relative L2 error against time, one line per seed (first seed bold)."""
    for runs, col in ((pinn, C_PINN), (sl, C_SL)):
        for i, s in enumerate(runs):
            ok = (s["rel_l2"] > 0) & (s["t"] > 0)
            ax.semilogy(s["t"][ok], s["rel_l2"][ok], color=col,
                        lw=1.2 if i == 0 else 0.7, alpha=1.0 if i == 0 else 0.75)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"relative $L^2$ error")
    ax.set_xlim(0, float(sl[0]["t"][-1]))
    if legend:
        ax.legend(handles=[handle(C_SL, METHOD), handle(C_PINN, "PINN")],
                  loc="lower right")


def symmetric(a, q=100.0) -> float:
    v = float(np.percentile(np.abs(a), q))
    return v if v > 0 else 1.0


def maxwellian(v):
    return np.exp(-0.5 * v ** 2) / math.sqrt(2.0 * math.pi)


# ---------------------------------------------------------------------------
# one-dimensional cases: the (x, t) plane
# ---------------------------------------------------------------------------

def xt_figure(d: dict, sl: list[dict], pinn: list[dict], path) -> dict:
    """Maps of the reference, of SL-PINN (first seed, colour scale of the
    reference) and of its error in the (x, t) plane; below, the error against
    time and the error of the mass, one line per seed."""
    err = d["model"] - d["ref"]
    ext = [d["x"][0], 2 * d["x"][-1] - d["x"][-2], d["t"][0], d["t"][-1]]

    fig = plt.figure(figsize=(WIDTH, 4.4), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1.0])
    axs = [fig.add_subplot(gs[0, k]) for k in range(3)]
    for ax in axs[1:]:
        ax.sharex(axs[0])
        ax.sharey(axs[0])
        ax.tick_params(labelleft=False)
    vmax = float(d["ref"].max())
    lim = symmetric(err)
    maps = ((d["ref"], dict(cmap=SEQ, vmin=0.0, vmax=vmax), r"$f$, reference"),
            (d["model"], dict(cmap=SEQ, vmin=0.0, vmax=vmax), r"$f$, " + METHOD),
            (err, dict(cmap=DIV, vmin=-lim, vmax=lim), "error of " + METHOD))
    for ax, (a, kw, lab) in zip(axs, maps):
        im = ax.imshow(a, origin="lower", extent=ext, aspect="auto",
                       interpolation="bilinear", **kw)
        cb = fig.colorbar(im, ax=ax, location="top", fraction=0.06, pad=0.03,
                          aspect=22)
        cb.ax.grid(False)
        cb.set_label(lab)
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(width=0.5, length=2, labelsize=6.5)
        cb.formatter.set_powerlimits((-2, 3))
        cb.update_ticks()
        ax.set_xlabel(r"$x$")
        ax.set_xticks([-math.pi, 0, math.pi], [r"$-\pi$", "0", r"$\pi$"])
        ax.grid(False)
    axs[0].set_ylabel(r"$t$")

    sub = gs[1, :].subgridspec(1, 2)
    lines = [fig.add_subplot(sub[0, k]) for k in range(2)]
    error_panel(lines[0], sl, pinn)
    # mass: not an invariant of either equation, so its error against the
    # reference is shown
    ax = lines[1]
    for runs, col in ((pinn, C_PINN), (sl, C_SL)):
        for i, r in enumerate(runs):
            ok = r["t"] > 0
            ax.semilogy(r["t"][ok], np.abs(r["mass"][ok] / r["mass_ref"][ok] - 1.0),
                        color=col, lw=1.2 if i == 0 else 0.7,
                        alpha=1.0 if i == 0 else 0.75)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel("mass error")
    ax.set_xlim(0, float(sl[0]["t"][-1]))
    save(fig, path)

    rel = np.linalg.norm(err, axis=1) / np.linalg.norm(d["ref"], axis=1)
    return {"xt_err_T": float(rel[-1]), "max_abs_err": float(np.abs(err).max()),
            "mass_err_max_sl": [float(np.abs(r["mass"] / r["mass_ref"] - 1).max())
                                for r in sl],
            "mass_err_max_pinn": [float(np.abs(r["mass"] / r["mass_ref"] - 1).max())
                                  for r in pinn],
            "mass_change_ref": float(sl[0]["mass_ref"][-1] / sl[0]["mass_ref"][0] - 1)}


# ---------------------------------------------------------------------------
# two-dimensional cases: diagnostics
# ---------------------------------------------------------------------------

def field_peaks(s: dict) -> list:
    """(time, model / reference) at the local maxima of the reference field."""
    t, r, m = s["t"], s["e_rms_ref"], s["e_rms"]
    return [(float(t[i]), float(m[i - 1:i + 2].max() / r[i]))
            for i in range(1, len(t) - 1) if r[i] >= r[i - 1] and r[i] >= r[i + 1]]


def diag_e_rms(ax, sl, pinn) -> None:
    """Root-mean-square electric field, every seed, reference dashed."""
    for i, s in enumerate(pinn):
        ax.semilogy(s["t"], s["e_rms"], color=C_PINN, lw=1.1 if i == 0 else 0.6,
                    alpha=1.0 if i == 0 else 0.7)
    for i, s in enumerate(sl):
        ax.semilogy(s["t"], s["e_rms"], color=C_SL, lw=1.1 if i == 0 else 0.6,
                    alpha=1.0 if i == 0 else 0.7)
    ax.semilogy(sl[0]["t"], sl[0]["e_rms_ref"], color=C_REF, lw=1.1, ls="--")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$E_{\mathrm{rms}}$")
    ax.set_xlim(0, float(sl[0]["t"][-1]))
    ax.legend(handles=[handle(C_REF, "reference", ls="--"), handle(C_SL, METHOD),
                       handle(C_PINN, "PINN")], loc="best")


def diag_invariants(ax, inv: dict) -> None:
    """Relative drift of mass, int f^2 and entropy for SL-PINN and the PINN
    (first seeds), from `pendulum.invariants`."""
    t = np.array(inv["times"])
    kinds = (("mass", r"$\int f$", "-"), ("l2", r"$\int f^2$", "--"),
             ("entropy", r"$-\int f\ln f$", ":"))
    methods = [("SL-PINN", C_SL, METHOD)]
    if "PINN" in inv["series"]:
        methods.append(("PINN", C_PINN, "PINN"))
    for name, col, _ in methods:
        s = inv["series"][name]
        for key, _, ls in kinds:
            y = np.array(s[key])
            drift = np.abs(y - y[0]) / abs(y[0])
            ok = drift > 0
            ax.semilogy(t[ok], drift[ok], color=col, ls=ls)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel("relative drift")
    ax.set_xlim(0, float(t[-1]))
    ax.legend(handles=[handle(C_GREY, lab, ls=ls) for _, lab, ls in kinds]
              + [handle(col, lab) for _, col, lab in methods],
              loc="lower right", ncols=5 if len(methods) > 1 else 1, fontsize=6,
              handlelength=1.4, columnspacing=0.8, handletextpad=0.4,
              borderaxespad=0.2)
    if len(methods) > 1:                # room for the legend under the curves
        ax.set_ylim(bottom=ax.get_ylim()[0] / 30.0)


def diag_mode(ax, sl, pinn) -> None:
    """Kelvin-Helmholtz: amplitude of the unstable mode, relative to its
    initial value."""
    a0 = abs(sl[0]["mode_ref"][0])
    for i, s in enumerate(pinn):
        ax.semilogy(s["t"], np.abs(s["mode"]) / a0, color=C_PINN,
                    lw=1.1 if i == 0 else 0.6, alpha=1.0 if i == 0 else 0.7)
    for i, s in enumerate(sl):
        ax.semilogy(s["t"], np.abs(s["mode"]) / a0, color=C_SL,
                    lw=1.1 if i == 0 else 0.6, alpha=1.0 if i == 0 else 0.7)
    ax.semilogy(sl[0]["t"], np.abs(sl[0]["mode_ref"]) / a0, color=C_REF, ls="--")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"mode $k_x=1/2$, amplitude")
    ax.set_xlim(0, float(sl[0]["t"][-1]))
    ax.legend(handles=[handle(C_REF, "reference", ls="--"), handle(C_SL, METHOD),
                       handle(C_PINN, "PINN")], loc="lower right")


# ---------------------------------------------------------------------------
# two-dimensional cases: the figure
# ---------------------------------------------------------------------------

def phase_figure(fields, sl: list[dict], pinn: list[dict], diag, path, *,
                 field: str = r"$f$", axes=(r"$x$", r"$v$"),
                 subtract_maxwellian: bool = False, signed: bool = False,
                 ylim=None, extra=None) -> dict:
    """Reference, SL-PINN (first seed, same colour scale) and error of SL-PINN
    at the stored times t > 0; below, the error against time and `diag(ax)`.
    `fields` is the eval/fields.npz of the first seed. `extra(axes)`, if
    given, draws on a further row of two panels at the bottom."""
    z = fields
    keep = [i for i, t in enumerate(z["times"]) if t > 0]
    times = z["times"][keep]
    ref, model = z["ref"][keep], z["model"][keep]
    g0, g1 = z["grid0"], z["grid1"]
    err = model - ref
    m = maxwellian(g1)[None, None, :] if subtract_maxwellian else 0.0
    shown, pshown = ref - m, model - m

    n = len(times)
    fig, axs, caxs, lines = maps_figure(n, 2, extra_rows=1 if extra else 0)
    ext = [g0[0], 2 * g0[-1] - g0[-2], g1[0], 2 * g1[-1] - g1[-2]]
    if signed or subtract_maxwellian:
        lim = symmetric(shown)
        kw = dict(cmap=DIV, vmin=-lim, vmax=lim)
    else:
        kw = dict(cmap=SEQ, vmin=0.0, vmax=float(shown.max()))
    elim = symmetric(err)
    for j in range(n):
        im0 = axs[0, j].imshow(shown[j].T, origin="lower", extent=ext,
                               aspect="auto", **kw)
        imp = axs[1, j].imshow(pshown[j].T, origin="lower", extent=ext,
                               aspect="auto", **kw)
        im1 = axs[2, j].imshow(err[j].T, origin="lower", extent=ext, aspect="auto",
                               cmap=DIV, vmin=-elim, vmax=elim)
        axs[0, j].set_title(f"$t={times[j]:g}$")
        axs[2, j].set_xlabel(axes[0])
        for ax in axs[:, j]:
            ax.grid(False)
            if ylim:
                ax.set_ylim(*ylim)
    for ax in axs[:, 0]:
        ax.set_ylabel(axes[1])
    cbar(fig, im0, caxs[0], f"{field}, reference")
    cbar(fig, imp, caxs[1], f"{field}, {METHOD}")
    cbar(fig, im1, caxs[2], "error of " + METHOD)

    error_panel(lines[0], sl, pinn)
    diag(lines[1])
    if extra:
        extra(lines[2:])
    save(fig, path)
    return {"times": times.tolist(), "max_abs_err": float(np.abs(err).max()),
            "max_abs_field": float(np.abs(shown).max()),
            "sl_shown_min": float(pshown.min()), "sl_shown_max": float(pshown.max())}


def error_rel_perturbation(fields: dict) -> float:
    """Landau damping: error of f at T relative to the perturbation f - M."""
    pert = fields["ref"][-1] - maxwellian(fields["grid1"])[None, :]
    return float(np.linalg.norm(fields["model"][-1] - fields["ref"][-1])
                 / np.linalg.norm(pert))


# ---------------------------------------------------------------------------
# summary over the cases in one and two dimensions
# ---------------------------------------------------------------------------

def summary_figure(cases: list[dict], path) -> dict:
    """Error at T and time-averaged error of every seed of SL-PINN and of the
    PINN. `cases`: dicts with label, group, sl (series list), pinn."""
    stats = {}
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.4), layout="constrained",
                            sharey=True)
    ypos, y, last = [], 0.0, None
    for c in cases:
        if last is not None and c["group"] != last:
            y += 0.6
        ypos.append(y)
        y += 1.0
        last = c["group"]
    for ax, key, title in ((axs[0], "T", r"relative $L^2$ error at $T$"),
                           (axs[1], "mean", r"mean relative $L^2$ error over $[0,T]$")):
        for c, yc in zip(cases, ypos):
            for which, col, mk, dy in (("sl", C_SL, "o", -0.17),
                                       ("pinn", C_PINN, "s", 0.17)):
                v = np.array([s["rel_l2"][-1] if key == "T" else s["rel_l2"].mean()
                              for s in c[which]])
                yy = yc + dy
                ax.plot([v.min(), v.max()], [yy, yy], color=col, lw=1.0)
                ax.plot(v, [yy] * len(v), ls="", marker="|", ms=5, color=col,
                        mew=0.9)
                ax.plot([v.mean()], [yy], ls="", marker=mk, ms=4.5, color=col,
                        mec="white", mew=0.6)
                stats.setdefault(c["label"], {})[f"{which}_{key}"] = [
                    float(v.mean()), float(v.std()), len(v)]
        ax.set_xscale("log")
        ax.set_xlabel(title)
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(ypos, [c["label"] for c in cases])
    axs[0].invert_yaxis()
    axs[0].tick_params(axis="y", length=0)
    axs[1].tick_params(axis="y", length=0)
    fig.legend(handles=[handle(C_SL, METHOD, ls="", marker="o"),
                        handle(C_PINN, "PINN", ls="", marker="s")],
               loc="outside lower center", ncols=2, frameon=False)
    save(fig, path)
    return stats


# ---------------------------------------------------------------------------
# pendulum: the trained map composed with other initial conditions
# ---------------------------------------------------------------------------

def unseen_figure(d: dict, res: dict, unseen: tuple, path,
                  show=(1, 6, 5)) -> None:
    """Reference, SL-PINN and error at T for three unseen conditions (a
    displaced Gaussian, the anisotropic one, the largest error); error against
    time and relative change of the mass for all of them. `d` from
    `pendulum.unseen_feet`, `res` from `pendulum.unseen_errors`."""
    t, g0s, g1s = d["t"], d["grid0"], d["grid1"]
    n = len(g0s)
    conds, err = res["conditions"], res["err"]
    ext = [g0s[0] - 0.5 * (g0s[1] - g0s[0]), g0s[-1] + 0.5 * (g0s[1] - g0s[0]),
           g1s[0] - 0.5 * (g1s[1] - g1s[0]), g1s[-1] + 0.5 * (g1s[1] - g1s[0])]
    fig, axs, caxs, lines = maps_figure(len(show), 2)
    fields = [(conds[i][0](d["exact"][-1]).reshape(n, n),
               conds[i][0](d["learned"][-1]).reshape(n, n)) for i in show]
    elim = max(symmetric(m - r) for r, m in fields)
    for j, (i, (ref, mod)) in enumerate(zip(show, fields)):
        im0 = axs[0, j].imshow(ref.T, origin="lower", extent=ext, aspect="auto",
                               cmap=SEQ, vmin=0.0, vmax=1.0)
        ims = axs[1, j].imshow(mod.T, origin="lower", extent=ext, aspect="auto",
                               cmap=SEQ, vmin=0.0, vmax=1.0)
        im1 = axs[2, j].imshow((mod - ref).T, origin="lower", extent=ext,
                               aspect="auto", cmap=DIV, vmin=-elim, vmax=elim)
        kind, c, _ = unseen[i]
        what = "anisotropic Gaussian" if kind == "aniso" else "Gaussian"
        axs[0, j].set_title(f"{what} at $({c[0]:g},\\,{c[1]:g})$\n"
                            f"error at $T$: {err[i, -1]:.3f}")
        axs[2, j].set_xlabel(r"$x$")
        for ax in axs[:, j]:
            ax.grid(False)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$v$")
    cbar(fig, im0, caxs[0], r"reference at $T$")
    cbar(fig, ims, caxs[1], METHOD + r" at $T$")
    cbar(fig, im1, caxs[2], "error of " + METHOD)

    ax = lines[0]
    for i in range(len(err)):
        ax.semilogy(t, err[i], color=C_GREY, lw=0.8)
    ax.semilogy(t, res["err_train"], color=C_SL, lw=1.4)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"relative $L^2$ error")
    ax.set_xlim(0, float(t[-1]))
    ax.legend(handles=[handle(C_SL, "training condition"), handle(C_GREY, "unseen")],
              loc="lower right")
    ax = lines[1]
    for i in range(len(res["mass"])):
        ax.semilogy(t, np.ma.masked_less_equal(res["mass"][i], 0.0), color=C_GREY,
                    lw=0.8)
    ax.semilogy(t, np.ma.masked_less_equal(res["mass_train"], 0.0), color=C_SL, lw=1.4)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel("relative mass change")
    ax.set_xlim(0, float(t[-1]))
    save(fig, path)


def unseen_panel(axes, d: dict, res: dict, unseen: tuple) -> None:
    """Pendulum, bottom row of the phase figure: relative L2 error against
    time of the map of seed 0 composed with the training condition and with
    the unseen conditions, coloured by kind; the legend fills the right
    panel. `d` from `pendulum.unseen_feet`, `res` from
    `pendulum.unseen_errors`."""
    ax, lax = axes
    t, err = d["t"], res["err"]
    c_shift, c_aniso = SERIES["fifth"], C_GREY
    for i, (kind, _, _) in enumerate(unseen):
        if kind == "aniso":
            ax.semilogy(t, err[i], color=c_aniso, lw=1.0, ls="--")
        else:
            ax.semilogy(t, err[i], color=c_shift, lw=0.8)
    ax.semilogy(t, res["err_train"], color=C_SL, lw=1.6)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"relative $L^2$ error")
    ax.set_xlim(0, float(t[-1]))
    ax.set_xticks(np.arange(0.0, float(t[-1]) + 1e-9, 2.5))   # as in the row above
    n_shift = sum(kind != "aniso" for kind, _, _ in unseen)
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
             7: "seven", 8: "eight", 9: "nine"}
    lax.axis("off")
    lax.legend(handles=[
        handle(C_SL, "training condition"),
        handle(c_shift, f"Gaussians at {words.get(n_shift, n_shift)} other centres"),
        handle(c_aniso, "anisotropic Gaussian", ls="--")],
        loc="center left", title=f"{METHOD}, map of the first seed,\ncomposed with:",
        alignment="left")


# ---------------------------------------------------------------------------
# BGK shock tube
# ---------------------------------------------------------------------------

def bgk_moments(f: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(rho, u, T) of f [Nx, Nv] on a uniform velocity grid -> [3, Nx]."""
    dv = float(v[1] - v[0])
    rho = f.sum(-1) * dv
    u = (f * v).sum(-1) * dv / rho
    return np.stack([rho, u, (f * v ** 2).sum(-1) * dv / rho - u ** 2])


def bgk_figure(z: dict, zp: dict, sl: list[dict], pinn: list[dict], path) -> dict:
    """Reference, SL-PINN (first seed) and its error at the stored times;
    error against time, one line per seed; density at T on x >= 0 (the
    solution is even in x), with the waves of the interface at x = pi/2.
    `z`, `zp`: eval/fields.npz of the first SL-PINN and PINN runs."""
    keep = [i for i, t in enumerate(z["times"]) if t > 0]
    times = z["times"][keep]
    ref, err = z["ref"][keep], z["model"][keep] - z["ref"][keep]
    pmod = z["model"][keep]
    x, v = z["grid0"], z["grid1"]
    n = len(times)

    fig, axs, caxs, lines = maps_figure(n, 2)
    ext = [x[0], 2 * x[-1] - x[-2], v[0], 2 * v[-1] - v[-2]]
    elim = symmetric(err)
    for j in range(n):
        im0 = axs[0, j].imshow(ref[j].T, origin="lower", extent=ext, aspect="auto",
                               cmap=SEQ, vmin=0.0, vmax=float(ref.max()))
        imp = axs[1, j].imshow(pmod[j].T, origin="lower", extent=ext, aspect="auto",
                               cmap=SEQ, vmin=0.0, vmax=float(ref.max()))
        im1 = axs[2, j].imshow(err[j].T, origin="lower", extent=ext, aspect="auto",
                               cmap=DIV, vmin=-elim, vmax=elim)
        axs[0, j].set_title(f"$t={times[j]:g}$")
        axs[2, j].set_xlabel(r"$x$")
        for ax in axs[:, j]:
            ax.grid(False)
            ax.set_ylim(-4.0, 4.0)
            # ticks at the two interfaces of the initial condition
            ax.set_xticks([-math.pi / 2, math.pi / 2], [r"$-\pi/2$", r"$\pi/2$"])
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$v$")
    cbar(fig, im0, caxs[0], r"$f$, reference")
    cbar(fig, imp, caxs[1], r"$f$, " + METHOD)
    cbar(fig, im1, caxs[2], "error of " + METHOD)

    error_panel(lines[0], sl, pinn, legend=False)
    half = x >= 0.0
    m_ref = bgk_moments(z["ref"][-1], v)
    m_sl = bgk_moments(z["model"][-1], v)
    m_pinn = bgk_moments(zp["model"][-1], v)
    ax = lines[1]
    ax.plot(x[half], m_ref[0][half], color=C_REF, lw=1.8)
    ax.plot(x[half], m_pinn[0][half], color=C_PINN, lw=1.0)
    ax.plot(x[half], m_sl[0][half], color=C_SL, lw=1.0, ls="--")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"density at $T$")
    ax.set_xlim(0.0, math.pi)
    ax.set_xticks([0, math.pi / 2, math.pi], ["0", r"$\pi/2$", r"$\pi$"])
    # waves of the interface at x = pi / 2 (positions read on the reference)
    top_rho = float(m_ref[0][half].max())
    for xw, lab, dx in ((math.pi / 2 - 0.56, "expansion", 0.0),
                        (math.pi / 2 + 0.33, "contact", 0.45),
                        (math.pi / 2 + 1.15, "shock", 0.0)):
        yw = float(np.interp(xw, x, m_ref[0]))
        ax.annotate(lab, xy=(xw, yw), xytext=(xw + dx, yw + 0.22 * top_rho),
                    ha="center", fontsize=6, color=C_GREY,
                    arrowprops=dict(arrowstyle="-", color=C_GREY, lw=0.5))
    ax.legend(handles=[handle(C_REF, "reference"),
                       handle(C_SL, METHOD, ls="--"), handle(C_PINN, "PINN")],
              loc="lower left")
    save(fig, path)
    return {"times": times.tolist(), "max_abs_err": float(np.abs(err).max()),
            "max_f": float(ref.max())}


# ---------------------------------------------------------------------------
# field of plane waves, d = 6
# ---------------------------------------------------------------------------

def multiwave_d6_figure(d: dict, scan6: dict, path) -> dict:
    """Reference, SL-PINN (first seed) and its error on the plane (x_1, v_1)
    through the image of the centre of f_0 at four times; error against time
    (three seeds of SL-PINN and of the PINN); kinetic energy against time.
    `d` from `multiwave.d6_figure_data`, `scan6` the d = 6 entry of the scan."""
    from matplotlib.colors import SymLogNorm

    def runs(name):
        out = []
        for q in scan6["methods"][name]:
            t, r = (np.array(c, dtype=float) for c in zip(*q["series"]))
            out.append({"t": t, "rel_l2": r})
        return out

    sl, pinn = runs("SL-PINN"), runs("PINN")
    times, ref, err = d["slice_t"], d["slice_ref"], d["slice_model"] - d["slice_ref"]
    x, v = d["x"], d["v"]
    ext = [x[0], x[-1], v[0], v[-1]]
    n = len(times)
    fig, axs, caxs, lines = maps_figure(n, 2)
    # the error grows from 0.03 to 0.9 between the first and the last time: one
    # colour scale, linear below 0.02 and logarithmic above
    norm = SymLogNorm(linthresh=0.02, linscale=0.6, vmin=-1.0, vmax=1.0)
    for j in range(n):
        im0 = axs[0, j].imshow(ref[j].T, origin="lower", extent=ext, aspect="auto",
                               cmap=SEQ, vmin=0.0, vmax=float(ref.max()),
                               interpolation="bilinear")
        imp = axs[1, j].imshow(d["slice_model"][j].T, origin="lower", extent=ext,
                               aspect="auto", cmap=SEQ, vmin=0.0,
                               vmax=float(ref.max()), interpolation="bilinear")
        im1 = axs[2, j].imshow(err[j].T, origin="lower", extent=ext, aspect="auto",
                               cmap=DIV, norm=norm, interpolation="bilinear")
        axs[0, j].set_title(f"$t={times[j]:g}$")
        axs[2, j].set_xlabel(r"$x_1$")
        for ax in axs[:, j]:
            ax.grid(False)
            ax.set_xticks([-math.pi, 0, math.pi], [r"$-\pi$", "0", r"$\pi$"])
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$v_1$")
    cbar(fig, im0, caxs[0], "$f$, reference")
    cbar(fig, imp, caxs[1], "$f$, " + METHOD)
    cb = cbar(fig, im1, caxs[2], "error of " + METHOD, ticks=[-1, -0.1, 0, 0.1, 1])
    cb.ax.set_yticklabels(["$-1$", "$-0.1$", "0", "0.1", "1"])
    cb.ax.minorticks_off()

    error_panel(lines[0], sl, pinn)
    lines[0].set_xlim(0, float(times[-1]))
    # kinetic energy on a logarithmic axis; a PINN seed whose estimate is
    # negative at some time is not drawn
    ax = lines[1]
    k0 = float(d["kin_ref"][0])                  # every method starts from f_0
    tp = np.concatenate([[0.0], d["kin_t_is"]])
    for i, row in enumerate(d["kin_pinn"]):
        k = np.concatenate([[k0], row])
        if (k <= 0).any():
            continue
        lw, al = (1.1, 1.0) if i == 0 else (0.6, 0.7)
        ax.semilogy(tp, k, color=C_PINN, lw=lw, alpha=al)
    for i, row in enumerate(d["kin_sl"]):
        ax.semilogy(d["kin_t"], row, color=C_SL, lw=1.1 if i == 0 else 0.6,
                    alpha=1.0 if i == 0 else 0.7)
    ax.semilogy(d["kin_t"], d["kin_ref"], color=C_REF, lw=1.1, ls="--")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel("kinetic energy")
    ax.set_xlim(0, float(times[-1]))
    ax.set_ylim(0.1, 3e4)                         # room for the legend on top
    ax.legend(handles=[handle(C_REF, "reference", ls="--"), handle(C_SL, METHOD),
                       handle(C_PINN, "PINN")],
              loc="upper left", ncols=3, fontsize=6.5)
    save(fig, path)
    rel = d["kin_sl"] / d["kin_ref"] - 1.0
    i_is = [int(np.argmin(np.abs(d["kin_t_is"] - t))) for t in times]
    return {
        "times": times.tolist(),
        "slice_rel_l2": [float(np.linalg.norm(e) / np.linalg.norm(r))
                         for e, r in zip(err, ref)],
        "kin_ref_at_slices": np.interp(times, d["kin_t"], d["kin_ref"]).tolist(),
        "kin_ref_T": float(d["kin_ref"][-1]),
        "kin_sl_T": d["kin_sl"][:, -1].tolist(),
        "kin_sl_rel_err_max": np.abs(rel).max(axis=1).tolist(),
        "kin_sl_rel_err_T": rel[:, -1].tolist(),
        "kin_pinn_T": d["kin_pinn"][:, -1].tolist(),
        "kin_pinn_at_slices": d["kin_pinn"][:, i_is].tolist(),
        "kin_is_check_max_rel": float(np.abs(
            d["kin_ref_is"] / np.interp(d["kin_t_is"], d["kin_t"], d["kin_ref"])
            - 1).max())}
