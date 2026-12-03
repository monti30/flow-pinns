"""Figure of Section 2: the inverse characteristic flow map. Bottom plane:
f_0; top plane: f at time t; lines: characteristics followed backward from
points z of the top plane to their feet Psi(t, z) on the bottom plane.

Two versions: the pendulum (exact characteristics, RK4) and the two-stream
instability (characteristics in the field of the reference solution, which
is rebuilt from its density at the stored times). No trained model."""

from __future__ import annotations

import math

import numpy as np
import matplotlib.pyplot as plt

from .style import C_GREY, C_SL, INK, SEQ, SERIES, save
from matplotlib.lines import Line2D


def _rk4_backward(velocity, x, v, t, n_steps):
    """Paths [n_steps + 1, ...] of the characteristics through (x, v) at time
    t, from t down to 0; velocity(s, x, v) -> (dx, dv)."""
    h = -t / n_steps
    s = t
    path = [(x, v)]
    for _ in range(n_steps):
        k1 = velocity(s, x, v)
        k2 = velocity(s + 0.5 * h, x + 0.5 * h * k1[0], v + 0.5 * h * k1[1])
        k3 = velocity(s + 0.5 * h, x + 0.5 * h * k2[0], v + 0.5 * h * k2[1])
        k4 = velocity(s + h, x + h * k3[0], v + h * k3[1])
        x = x + h * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
        v = v + h * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6
        s += h
        path.append((x, v))
    xs, vs = (np.array(a) for a in zip(*path))
    return xs, vs


def _spread(xs, vs, scale, n, seed=1):
    """n points among (xs, vs), spread by farthest-point sampling."""
    rng = np.random.default_rng(seed)
    pts = np.stack([xs / scale[0], vs / scale[1]], 1)
    idx = [int(rng.integers(len(pts)))]
    d = np.linalg.norm(pts - pts[idx[0]], axis=1)
    for _ in range(n - 1):
        idx.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(pts - pts[idx[-1]], axis=1))
    return np.array(idx)


# ---------------------------------------------------------------------------
# data of the two versions
# ---------------------------------------------------------------------------

def pendulum_data(t_top: float = 8.0, n_lines: int = 9, n_grid: int = 160) -> dict:
    """Pendulum f_t + v f_x - sin(x) f_v = 0, Gaussian of the training."""
    c, sig = (0.0, 1.2), 0.3

    def f0(x, v):
        return np.exp(-((x - c[0]) ** 2 + (v - c[1]) ** 2) / (2 * sig ** 2))

    def vel(s, x, v):
        return v, -np.sin(x)

    lim = 2.2
    xg = vg = np.linspace(-lim, lim, n_grid)
    X, V = np.meshgrid(xg, vg, indexing="ij")
    fx, fv = _rk4_backward(vel, X, V, t_top, 300)
    f_top = f0(fx[-1], fv[-1])
    cand = np.argwhere(f_top > 0.08)
    xs, vs = xg[cand[:, 0]], vg[cand[:, 1]]
    ang = np.arctan2(vs, xs)
    targets = np.linspace(np.quantile(ang, 0.01), np.quantile(ang, 0.99), n_lines)
    pick = np.array([int(np.argmin(np.abs(ang - a))) for a in targets])
    px, pv = xs[pick], vs[pick]
    cx, cv = _rk4_backward(vel, px, pv, t_top, 400)
    return {"X": X, "V": V, "f_bot": f0(X, V), "f_top": f_top, "t_top": t_top,
            "px": px, "pv": pv, "cx": cx, "cv": cv, "highlight": n_lines // 2,
            "xlim": (-lim, lim), "vlim": (-lim, lim), "period": None,
            "xticks": None, "aspect": (1.0, 1.0, 0.95)}


def two_stream_data(ref_path, t_top: float = 25.0, n_lines: int = 28,
                    vmax: float = 4.0, stride: int = 2) -> dict:
    """Two-stream instability, reference solution of `ref_path` (the cached
    reference of the two-stream case: f [n_t, n_x, n_v] at uniform times).
    E is computed from the density at the stored times (E' = rho - mean,
    spectrally) and interpolated linearly in t and x; velocity (v, E)."""
    import torch
    ref = torch.load(ref_path, map_location="cpu", weights_only=False)
    f = ref["f"].double().numpy()
    times = np.asarray(ref["times"], dtype=float)
    xg, vg = (np.asarray(g, dtype=float) for g in ref["grids"])
    L = 4.0 * math.pi
    dv = vg[1] - vg[0]
    rho = f.sum(-1) * dv
    rho = rho - rho.mean(-1, keepdims=True)
    k = 2.0 * math.pi * np.fft.fftfreq(len(xg), d=L / len(xg))
    k[0] = 1.0
    e_hat = np.fft.fft(rho, axis=-1) / (1j * k)
    e_hat[:, 0] = 0.0
    E = np.fft.ifft(e_hat, axis=-1).real                  # [n_t, n_x]
    xp = np.concatenate([xg, [xg[0] + L]])
    Ep = np.concatenate([E, E[:, :1]], axis=1)
    dt = times[1] - times[0]

    def vel(s, x, v):
        a = np.clip(s / dt, 0.0, len(times) - 1.000001)
        i = int(a)
        w = a - i
        xm = np.mod(x, L)
        e = (1 - w) * np.interp(xm, xp, Ep[i]) + w * np.interp(xm, xp, Ep[i + 1])
        return v, e

    it = int(np.argmin(np.abs(times - t_top)))
    t_top = float(times[it])
    keep = np.abs(vg) <= vmax
    Xs, Vs = np.meshgrid(xg[::stride], vg[keep][::stride], indexing="ij")
    top = f[it][:, keep][::stride, ::stride]
    bot = f[0][:, keep][::stride, ::stride]
    norm = float(f[0].max())
    # candidates on the support of f(t); only characteristics that stay in
    # one period in x are drawn, so that no line is cut at the boundary
    cand = np.argwhere(f[it] > 0.3 * norm)
    xs, vs = xg[cand[:, 0]], vg[cand[:, 1]]
    ok = np.abs(vs) <= vmax
    xs, vs = xs[ok], vs[ok]
    sub = np.random.default_rng(0).choice(len(xs), min(20000, len(xs)), replace=False)
    xs, vs = xs[sub], vs[sub]
    n_steps = int(round(t_top / 0.02))
    cx, cv = _rk4_backward(vel, xs, vs, t_top, n_steps)
    inside = (cx.min(0) > 0.0) & (cx.max(0) < L)
    xs, vs, cx, cv = xs[inside], vs[inside], cx[:, inside], cv[:, inside]
    pick = _spread(xs, vs, (L, 2 * vmax), min(n_lines, len(xs)))
    px, pv, cx, cv = xs[pick], vs[pick], cx[:, pick], cv[:, pick]
    # highlight: the point closest to the centre of the vortex
    hl = int(np.argmin(((px - 0.5 * L) / L) ** 2 + (pv / (2 * vmax)) ** 2))
    return {"X": Xs, "V": Vs, "f_bot": bot / norm, "f_top": top / norm,
            "t_top": t_top, "px": px, "pv": pv, "cx": cx, "cv": cv,
            "highlight": hl,
            "xlim": (0.0, L), "vlim": (-vmax, vmax), "period": L,
            "xticks": ([0.0, 2 * math.pi, L], ["0", r"$2\pi$", r"$4\pi$"]),
            "aspect": (1.5, 1.0, 1.0), "label_offset": (-0.12, -0.32),
            "groups": (cv[-1] < 0).astype(int),
            "group_colors": (SERIES["model"], SERIES["fifth"]),
            "group_labels": (r"foot in the beam $v>0$", r"foot in the beam $v<0$")}


# ---------------------------------------------------------------------------
# the figure
# ---------------------------------------------------------------------------

def _broken(x, period):
    """x reduced to [0, period) with NaN where a path wraps around."""
    if period is None:
        return x
    xm = np.mod(x, period)
    jump = np.abs(np.diff(xm, axis=0)) > 0.5 * period
    xm = xm.copy()
    xm[1:][jump] = np.nan
    return xm


def characteristics_figure(d: dict, path, figsize=(4.6, 4.0), elev=30, azim=-58):
    X, V, t_top = d["X"], d["V"], d["t_top"]
    cx, cv, h = d["cx"], d["cv"], d["highlight"]
    n_lines = cx.shape[1]
    ct = np.linspace(t_top, 0.0, cx.shape[0])
    cxb = _broken(cx, d["period"])
    fx, fv = cx[-1], cv[-1]
    if d["period"] is not None:
        fx = np.mod(fx, d["period"])
    span_x = d["xlim"][1] - d["xlim"][0]
    span_v = d["vlim"][1] - d["vlim"][0]

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(projection="3d", computed_zorder=False)

    def plane(F, t, z, depth):
        """Map of F on the lighter part of the blue ramp (up to `depth`), so
        that it reads as semi-transparent; drawn opaque, because transparent
        faces leave seams at their edges."""
        rgba = SEQ(depth * np.clip(F, 0.0, 1.0))
        ax.plot_surface(X, V, np.full_like(X, t), facecolors=rgba, rstride=1,
                        cstride=1, shade=False, linewidth=0, antialiased=False,
                        zorder=z)

    groups = d.get("groups")
    if groups is None:              # one colour, the highlighted line in orange
        col = np.array([C_GREY] * n_lines, dtype=object)
        col_h, lw, al = C_SL, 0.6, 0.8
    else:                           # colour of the beam of the foot
        col = np.array([d["group_colors"][g] for g in groups], dtype=object)
        col_h, lw, al = col[h], 0.7, 0.85
    plane(d["f_bot"], 0.0, 0, 0.6)
    for k in range(n_lines):
        if k != h:
            ax.plot(cxb[:, k], cv[:, k], ct, color=col[k], lw=lw, alpha=al, zorder=1)
    ax.plot(cxb[:, h], cv[:, h], ct, color=col_h, lw=1.8, zorder=3)
    ax.scatter(fx, fv, 0.0, s=6, c=list(col), depthshade=False, zorder=2)
    plane(d["f_top"], t_top, 4, 0.6)
    # the lines again over the top plane, faint: they show through it
    for k in range(n_lines):
        ax.plot(cxb[:, k], cv[:, k], ct, color=col_h if k == h else col[k],
                lw=1.8 if k == h else lw, alpha=0.45 if k == h else 0.3, zorder=4.5)
    ax.scatter(d["px"], d["pv"], t_top, s=6, c=list(col), depthshade=False, zorder=5)
    if groups is not None:
        ax.legend(handles=[Line2D([], [], color=c, lw=1.3, label=l)
                           for c, l in zip(d["group_colors"], d["group_labels"])],
                  loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=7)

    # the highlighted characteristic: z at time t, its foot Psi(t, z) at t = 0
    zx, zv = d["px"][h], d["pv"][h]
    for (a, b, c) in ((zx, zv, t_top), (fx[h], fv[h], 0.0)):
        ax.scatter([a], [b], [c], s=26, color=col_h, edgecolor="white", linewidth=0.8,
                   depthshade=False, zorder=6)
    ax.text(zx + 0.05 * span_x, zv, t_top + 0.05 * t_top, r"$(t,\mathbf{z})$",
            color=INK, fontsize=8, zorder=7)
    ox, ov = d.get("label_offset", (0.15, -0.38))
    ax.text(fx[h] + ox * span_x, fv[h] + ov * span_v, 0.0, r"$\Psi(t,\mathbf{z})$",
            color=INK, fontsize=8, zorder=7)
    ax.text2D(0.02, 0.97, r"$f(t,\mathbf{z})=f_0(\Psi(t,\mathbf{z}))$",
              transform=ax.transAxes, fontsize=9, color=INK)

    ax.set_xlabel(r"$x$", labelpad=-8 if d["xticks"] is None else -4)
    ax.set_ylabel(r"$v$", labelpad=-8)
    ax.set_zlabel(r"time", labelpad=-6)
    ax.set_xlim(*d["xlim"])
    ax.set_ylim(*d["vlim"])
    ax.set_zlim(0.0, t_top)
    if d["xticks"] is None:
        ax.set_xticks([])
    else:
        ax.set_xticks(*d["xticks"])
        ax.tick_params(axis="x", pad=-3)
    ax.set_yticks([])
    ax.set_zticks([0.0, t_top], ["$0$", "$t$"])
    ax.tick_params(axis="z", pad=-2)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_visible(False)
        a._axinfo["grid"]["linewidth"] = 0.0
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect(d["aspect"], zoom=1.1)
    save(fig, path)
    return fig
