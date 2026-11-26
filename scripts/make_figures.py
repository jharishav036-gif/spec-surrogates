#!/usr/bin/env python
"""Publication figures generated from the CSV/NPZ artifacts in
``results/``.  Every figure is deterministic (no randomness), reads only
stored experiment outputs, and is written to ``results/figures/`` as
300-dpi PNG + vector PDF.

Figures
-------
fig1_rollouts            qualitative rollouts: Lorenz x(t), Robertson
                          species (log time), pendulum p(t)
fig2_ks_spacetime        KS spacetime: truth u(x,t), |SPEC error|, |MLP error|
fig3_vpt_summary         median VPT + 95% bootstrap CI, all four systems
fig4_error_calibration   NMSE-vs-horizon and coverage-vs-horizon curves
fig5_data_efficiency     E3 data efficiency + E4 active learning
fig6_distribution_shift  E5 shift stress: VPT and coverage vs shifted params
fig7_inference_cost      E6 measured inference cost per trajectory-frame

Every figure passes an automated overlap audit (``audit()``) before it is
saved: pairwise text/text bounding-box intersections, text-vs-data-line
collisions, legend-vs-data collisions, text-vs-bar collisions, and
out-of-canvas text are all reported and fail the build.

Run:  python scripts/make_figures.py
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "figures")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ style --
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 1.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.color": "#4B5563",
    "ytick.color": "#4B5563",
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.titlepad": 10,
    "axes.titlelocation": "left",
    "legend.frameon": False,
    "legend.fontsize": 17,
    "figure.dpi": 110,
})

G900, G700, G500, G400, G300 = ("#111827", "#374151", "#6B7280",
                                 "#9CA3AF", "#D1D5DB")

# method -> (color, linestyle, marker, display name)
STYLE = {
    "spec":         ("#0077BB", "-",  "o", "SPEC"),
    "spec_nosym":   ("#EE7733", "-",  "^", "SPEC (no symmetry)"),
    "spec_nophys":  ("#EE3377", "-",  "v", "SPEC (no physics)"),
    "mlp":          ("#33BBEE", "--", "s", "MLP"),
    "aug":          ("#009988", "-.", "D", "MLP + sym. augmentation"),
    "esn_ens":      ("#CC3311", "-",  "P", "ESN ensemble"),
    "dmd":          (G500,     "--", "o", "DMD"),
    "persistence":  (G300,     "--", "o", "Persistence"),
    "rk4_stride":   (G900,     ":",  "x", "RK4 @ stride"),
    "rk4log":       (G900,     ":",  "x", "RK4 @ stride"),
    "rk4_stride_ks": (G900,    ":",  "x", "RK4 @ stride (diverges)"),
    "verlet":       (G900,     ":",  "x", "Verlet @ stride"),
    "ifrk4_stride": (G900,     "--", "x", "IF-RK4 @ stride"),
}

# rollout time grids (horizon i of a stored curve/rollout = i * dt;
# rollout-example frame i is horizon i+1)
DT = {"lorenz": 0.1, "robertson": 1.0, "ks": 0.25, "pendulum": 0.1}
CAP = {"lorenz": 80.0, "robertson": 161.0, "ks": 40.25, "pendulum": 60.1}
LOGX = {"lorenz": True, "robertson": True, "ks": False, "pendulum": True}
SHORT = {"lorenz": "Lorenz-63", "robertson": "Robertson",
         "ks": "KS", "pendulum": "Pendulum"}
PANEL_TITLE = {
    "lorenz": "Lorenz-63 (chaotic ODE)",
    "robertson": "Robertson (stiff)",
    "ks": "Kuramoto-Sivashinsky",
    "pendulum": "Pendulum",
}


def curve(system, method, key="nmse"):
    fname = method[:-4] if method.endswith("_ens") else method
    d = np.load(os.path.join(RES, "curves", f"{system}_{fname}.npz"))
    return np.asarray(d[key], dtype=float)


def rollout_ex(system, method):
    d = np.load(os.path.join(RES, "rollout_examples",
                             f"{system}_{method}.npz"))
    return np.asarray(d["members"], dtype=float), \
        np.asarray(d["truth"], dtype=float), int(d["seed"])


E1 = pd.read_csv(os.path.join(RES, "e1_fidelity.csv"))
E7 = pd.read_csv(os.path.join(RES, "e7_bootstrap_ci.csv"))
E3 = pd.read_csv(os.path.join(RES, "e3_data_efficiency.csv"))
E4 = pd.read_csv(os.path.join(RES, "e4_active_learning.csv"))
E5 = pd.read_csv(os.path.join(RES, "e5_shift.csv"))
E6 = pd.read_csv(os.path.join(RES, "e6_speedup.csv"))


def _e1_row(system, method, seed=1):
    if method == "esn":
        method = "esn_ens"
    m = (E1.system == system) & (E1.method == method) & (E1.seed == seed)
    if not m.any():                     # ESN / classical rows use seed 0
        m = (E1.system == system) & (E1.method == method) & \
            (E1.seed == 0)
    return E1.loc[m].iloc[0]


def vpt_of(system, method, seed=1):
    return float(_e1_row(system, method, seed).vpt)


def cov_of(system, method, seed=1):
    return float(_e1_row(system, method, seed).coverage)


def rolling(a, w):
    return pd.Series(a).rolling(w, center=True, min_periods=1).mean().values


def clean(ax, xgrid=False):
    ax.yaxis.grid(True, alpha=0.15, color=G300, linewidth=0.6)
    if xgrid:
        ax.xaxis.grid(True, alpha=0.15, color=G300, linewidth=0.6)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ audit --
def _bbox_intersects(a, b, pad=2.0):
    """True if display-coord bboxes a and b intersect (with pad px)."""
    return (a.x0 - pad < b.x1 and a.x1 + pad > b.x0 and
            a.y0 - pad < b.y1 and a.y1 + pad > b.y0)


def audit(fig, name):
    """Fail the build on any text/legend/line/bar overlap or clipped text.

    Checks, per figure:
      1. text vs text (all ax.texts, tick labels, titles, axis labels,
         legend boxes) -- pairwise bbox intersection;
      2. annotation text and legends vs plotted data (Line2D vertices);
      3. annotation text and legends vs filled bars (Rectangle patches,
         excluding a text's own bbox background).
    Tick labels of the same axis are laid out by matplotlib and skipped.
    """
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    fb = fig.bbox
    issues = []

    texts = []            # (bbox, desc, artist, ax)
    legends = []          # (bbox, desc, ax)
    for ax in fig.axes:
        title_artists = [a for a in (ax.title, ax._left_title,
                                     ax._right_title)
                         if a.get_text()]
        tag = (ax.get_title() or
               (title_artists[0].get_text() if title_artists else
                "panel"))[:20]
        for t in ax.texts:
            if not t.get_text():
                continue
            bb = t.get_window_extent(ren)
            texts.append((bb, f'[{tag}] text "{t.get_text()[:24]}"', t, ax))
        # only ticks whose data location lies inside the view are drawn
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                loc = tick.get_loc()
                if loc is None or not (lo <= loc <= hi):
                    continue
                tl = tick.label1
                if tl.get_text():
                    texts.append((tl.get_window_extent(ren),
                                  f'[{tag}] tick "{tl.get_text()}"', tl,
                                  ax))
        for lab in ([ax.xaxis.label, ax.yaxis.label] + title_artists):
            if lab.get_text():
                texts.append((lab.get_window_extent(ren),
                              f'[{tag}] label "{lab.get_text()[:24]}"',
                              lab, ax))
        leg = ax.get_legend()
        if leg is not None:
            legends.append((leg.get_window_extent(ren),
                            f"[{tag}] legend", ax))
    if fig.legends:
        for leg in fig.legends:
            legends.append((leg.get_window_extent(ren), "[fig] legend",
                            None))

    # 1. text vs text (skip same-axis tick-vs-tick: handled by mpl)
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            (b1, d1, t1, a1), (b2, d2, t2, a2) = texts[i], texts[j]
            if a1 is a2 and (t1 in a1.get_xticklabels() +
                             a1.get_yticklabels()) and \
               (t2 in a2.get_xticklabels() + a2.get_yticklabels()):
                continue
            if _bbox_intersects(b1, b2):
                issues.append(f"text-text: {d1} overlaps {d2}")

    # 2./3. annotations + legends vs data lines and bars
    probes = [(bb, d, ax) for (bb, d, t, ax) in texts
              if t in ax.texts] + legends
    for bb, desc, ax in probes:
        if ax is None:
            continue
        for ln in ax.lines:
            xy = ln.get_xydata()
            if len(xy) == 0:
                continue
            pts = ax.transData.transform(xy)
            inside = ((pts[:, 0] > bb.x0 - 2) & (pts[:, 0] < bb.x1 + 2) &
                      (pts[:, 1] > bb.y0 - 2) & (pts[:, 1] < bb.y1 + 2))
            if inside.any():
                lbl = ln.get_label()
                issues.append(f"text-data: {desc} collides with line "
                              f'"{lbl[:24]}" ({int(inside.sum())} pts)')
                break
        for p in ax.patches:
            try:
                pb = p.get_window_extent(ren)
            except Exception:
                continue
            if pb.width < 1 or pb.height < 1:
                continue
            # skip a text's own background box
            own = any(t.get_bbox_patch() is p for (b, d, t, a) in texts
                      for _ in [0])
            if own:
                continue
            if _bbox_intersects(bb, pb, pad=1.0):
                issues.append(f"text-bar: {desc} collides with a filled "
                              "bar/patch")

    # 4. out-of-canvas text
    for bb, d, t, ax in texts:
        if bb.x0 < fb.x0 - 1 or bb.x1 > fb.x1 + 1 or bb.y0 < fb.y0 - 1 \
                or bb.y1 > fb.y1 + 1:
            issues.append(f"clipped: {d} extends outside the canvas")

    if issues:
        print(f"  [AUDIT FAIL] {name}: {len(issues)} issue(s)")
        for s in issues:
            print("    - " + s)
        raise SystemExit(1)
    print(f"  [audit] {name}: no overlaps detected")


def save(fig, name):
    audit(fig, name)
    png = os.path.join(OUT, name + ".png")
    pdf = os.path.join(OUT, name + ".pdf")
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"[ok] {name}.png/.pdf  "
          f"({os.path.getsize(png) / 1024:.0f} KB / "
          f"{os.path.getsize(pdf) / 1024:.0f} KB)")


# ================================================================ figure 1 ==
def fig1():
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2),
                             constrained_layout=True)

    # ---- (a) Lorenz-63: x(t) with SPEC ensemble band ----
    ax = axes[0]
    mem, truth, _ = rollout_ex("lorenz", "spec")
    mm, _, _ = rollout_ex("lorenz", "mlp")
    t = np.arange(1, truth.shape[0] + 1) * DT["lorenz"]
    x = truth[:, 0, 0]
    mu = mem[:, :, 0, 0].mean(axis=0)
    sd = mem[:, :, 0, 0].std(axis=0)
    mu_mlp = mm[:, :, 0, 0].mean(axis=0)
    ax.fill_between(t, mu - 2 * sd, mu + 2 * sd, color="#0077BB",
                    alpha=0.16, linewidth=0)
    ax.plot(t, x, color=G900, lw=1.6)
    ax.plot(t, mu, color="#0077BB", lw=1.5)
    ax.plot(t, mu_mlp, color="#33BBEE", lw=1.2, ls="--")
    ax.set_xlim(0, 20)
    ax.set_xlabel("t")
    ax.set_ylabel("x(t)")
    ax.set_title("(a) Lorenz-63: x(t)")
    clean(ax)

    # ---- (b) Robertson: species on the log-time grid ----
    ax = axes[1]
    mem, truth, _ = rollout_ex("robertson", "spec")
    tg = 10.0 ** (-6.0 + 0.05 * np.arange(1, truth.shape[0] + 1))
    names = ["A", "B", "C"]
    ys = [1.0, 2.2e-8, 2.6e-2]           # y positions of the end labels
    for j, nm in enumerate(names):
        ax.plot(tg, truth[:, 0, j], color=G900, lw=1.6)
        ax.plot(tg[::8], mem[:, :, 0, j].mean(axis=0)[::8],
                color="#0077BB", ls="none", marker="o", ms=5)
        ax.text(1.35e2, ys[j], nm, fontsize=17.5, color=G700,
                ha="left", va="center", style="italic")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8e-7, 6e2)
    ax.set_ylim(1.2e-8, 4)
    ax.set_xticks([1e-6, 1e-4, 1e-2, 1e0, 1e2])
    ax.set_xticklabels(["$10^{-6}$", "$10^{-4}$", "$10^{-2}$",
                        "$10^{0}$", "$10^{2}$"])
    ax.set_yticks([1e-7, 1e-5, 1e-3, 1e-1])
    ax.set_yticklabels(["$10^{-7}$", "$10^{-5}$", "$10^{-3}$",
                        "$10^{-1}$"])
    ax.set_xlabel("t (log grid)")
    ax.set_ylabel("species concentration")
    ax.set_title("(b) Robertson: species")
    clean(ax, xgrid=True)

    # ---- (c) Pendulum: p(t) ----
    ax = axes[2]
    mem, truth, _ = rollout_ex("pendulum", "spec")
    mm, _, _ = rollout_ex("pendulum", "mlp")
    t = np.arange(1, truth.shape[0] + 1) * DT["pendulum"]
    ax.plot(t, truth[:, 0, 2], color=G900, lw=1.6)
    ax.plot(t, mem[:, :, 0, 2].mean(axis=0), color="#0077BB", lw=1.5)
    ax.plot(t, mm[:, :, 0, 2].mean(axis=0), color="#33BBEE", lw=1.2,
            ls="--")
    ax.set_xlim(0, 60)
    ax.set_xlabel("t")
    ax.set_ylabel("p(t)")
    ax.set_title("(c) Pendulum: p(t)")
    clean(ax)

    handles = [
        plt.Line2D([], [], color=G900, lw=1.6, label="Truth (reference)"),
        plt.Line2D([], [], color="#0077BB", lw=1.5,
                   label="SPEC ensemble mean"),
        plt.Rectangle((0, 0), 1, 1, color="#0077BB", alpha=0.16,
                      label="SPEC $\\pm 2\\sigma$ (a)"),
        plt.Line2D([], [], color="#33BBEE", lw=1.2, ls="--",
                   label="MLP mean"),
        plt.Line2D([], [], color="#0077BB", ls="none", marker="o", ms=7,
                   label="SPEC mean, every 8th frame (b)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=5,
               fontsize=17)
    save(fig, "fig1_rollouts")


# ================================================================ figure 2 ==
def fig2():
    mem_s, truth, _ = rollout_ex("ks", "spec")
    mem_m, _, _ = rollout_ex("ks", "mlp")
    n_frames = 60                     # t = 0.25 .. 15.0
    u = truth[:n_frames, 0, :]
    err_s = np.abs(mem_s[:, :n_frames, 0, :].mean(axis=0) - u)
    err_m = np.abs(mem_m[:, :n_frames, 0, :].mean(axis=0) - u)
    vmax_err = float(np.percentile(np.maximum(err_s, err_m), 99.5))
    vmax_err = max(round(vmax_err, 1), 0.2)

    fig = plt.figure(figsize=(12.4, 4.7), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.058])

    extent = [0, 22, 15.25, 0.25]
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(u, origin="upper", extent=extent, aspect="auto",
                     cmap="RdBu_r", vmin=-3, vmax=3,
                     interpolation="nearest")
    ax0.set_title("(a) Truth  u(x, t)")
    ax0.set_ylabel("t")
    cb0 = fig.colorbar(im0, cax=fig.add_subplot(gs[1, 0]),
                       orientation="horizontal")
    cb0.ax.tick_params(labelsize=14)
    cb0.set_label("u", fontsize=16)

    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(err_s, origin="upper", extent=extent, aspect="auto",
                     cmap="Blues", vmin=0, vmax=vmax_err,
                     interpolation="nearest")
    ax1.set_title("(b) SPEC: |error|")
    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(err_m, origin="upper", extent=extent, aspect="auto",
                     cmap="Blues", vmin=0, vmax=vmax_err,
                     interpolation="nearest")
    ax2.set_title("(c) MLP: |error|")
    cb1 = fig.colorbar(im1, cax=fig.add_subplot(gs[1, 1]),
                       orientation="horizontal")
    cb1.ax.tick_params(labelsize=14)
    cb1.set_label("|$\\Delta$u|  (b, c shared scale)", fontsize=16)

    for ax in (ax0, ax1, ax2):
        ax.set_xlabel("x")
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_yticks([5, 10, 15])
    save(fig, "fig2_ks_spacetime")


# ================================================================ figure 3 ==
def fig3():
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2),
                             constrained_layout=True)
    order = [("lorenz", axes[0, 0]), ("robertson", axes[0, 1]),
             ("ks", axes[1, 0]), ("pendulum", axes[1, 1])]
    for k, (system, ax) in enumerate(order):
        sub = E7[E7.system == system].copy()
        sub = sub.sort_values("median_vpt", ascending=True)
        cap = CAP[system]
        logx = LOGX[system]
        n = len(sub)
        ys = np.arange(n)
        for i, (_, r) in enumerate(sub.iterrows()):
            m = r.method
            c, _, mk, label = STYLE[m]
            is_spec = m.startswith("spec")
            ax.plot([r.ci_low, r.ci_high], [i, i], color=c, lw=2.2,
                    alpha=0.45, solid_capstyle="round", zorder=2)
            ax.plot(r.median_vpt, i, marker=mk, ms=13 if is_spec else 10,
                    mfc=(c if is_spec else "white"), mec=c, mew=1.7,
                    ls="none", zorder=3)
        # rollout-cap reference line
        if system in ("robertson", "ks", "pendulum"):
            ax.axvline(cap, color=G400, ls="--", lw=1.1, zorder=1)
            xt = cap / 1.09 if logx else cap - 0.9
            ax.text(xt, -0.62, "rollout cap", ha="right", va="top",
                    fontsize=15, color=G500)
        ax.set_yticks(ys)
        ax.set_yticklabels(
            [STYLE[r.method][3] for _, r in sub.iterrows()], fontsize=16)
        if logx:
            ax.set_xscale("log")
        ax.set_ylim(-1.15, n - 0.35)
        ax.set_xlabel("VPT (log-grid frames)" if system == "robertson"
                      else "median VPT (time units)", fontsize=16)
        ax.set_title(f"({'abcd'[k]}) {PANEL_TITLE[system]}",
                     fontsize=17)
        clean(ax, xgrid=True)
        if logx:
            lo = float(sub.ci_low.min())
            ax.set_xlim(lo / 3.0, cap * 3.2)
        else:
            ax.set_xlim(-cap * 0.02, cap * 1.2)
    fig.suptitle("Rollout fidelity: median valid prediction time with "
                 "95% bootstrap CI", fontsize=20, fontweight="bold")

    # ---- value labels: measured placement, clear of cap line and edges --
    fig.canvas.draw()
    for system, ax in order:
        sub = E7[E7.system == system].copy()
        sub = sub.sort_values("median_vpt", ascending=True)
        cap = CAP[system]
        logx = LOGX[system]
        has_cap = system in ("robertson", "ks", "pendulum")
        xlim = ax.get_xlim()
        for i, (_, r) in enumerate(sub.iterrows()):
            if r.median_vpt >= 0.90 * cap:
                continue                  # at the cap: the line explains
            c = STYLE[r.method][0]
            txt = f"{r.median_vpt:.3g}"
            wpx = 10.5 * len(txt) + 12
            if logx:
                xr, xl = r.ci_high * 1.22, r.ci_low / 1.22
            else:
                xr = r.ci_high + 0.04 * cap
                xl = r.ci_low - 0.04 * cap
            right_px = ax.transData.transform((xr, i))[0] + wpx
            cap_px = (ax.transData.transform((cap, i))[0]
                      if has_cap else np.inf)
            xlim1_px = ax.transData.transform((xlim[1], i))[0]
            left_px = ax.transData.transform((xl, i))[0] - wpx
            xlim0_px = ax.transData.transform((xlim[0], i))[0]
            near_cap = (r.ci_high >= 0.90 * cap)
            if not near_cap and right_px < min(cap_px, xlim1_px) - 4:
                ax.text(xr, i, txt, ha="left", va="center", fontsize=15,
                        color=c)
            elif left_px > xlim0_px + 4:
                ax.text(xl, i, txt, ha="right", va="center", fontsize=15,
                        color=c)
            else:
                pass                  # no safe spot: omit the label
    save(fig, "fig3_vpt_summary")


# ================================================================ figure 4 ==
def fig4():
    fig = plt.figure(figsize=(12.4, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.24])
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])

    def nmse_panel(ax, system, methods, letter):
        allmin = np.inf
        for m in methods:
            y = curve(system, m)[1:]                 # drop exact horizon-0
            t = np.arange(1, len(y) + 1) * DT[system]
            c, ls, mk, label = STYLE[m]
            if m == "rk4_stride_ks":
                # blows up after 1 frame: show it leaving the panel
                yy = np.minimum(y[:3], 180.0)
                ax.plot(t[:3], yy, color=c, ls=ls, lw=1.4,
                        marker=mk, ms=7.5, label=label, zorder=3)
                continue
            ax.plot(t, y, color=c, ls=ls, lw=1.5 if m == "spec" else 1.1,
                    label=label, zorder=3)
            if np.isfinite(y).any():
                allmin = min(allmin, np.nanmin(y))
        ax.axhline(1.0, color=G400, ls="--", lw=1.1, zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(max(allmin / 2.5, 1e-9), 200)
        ax.set_xlabel("rollout horizon t")
        ax.set_ylabel("NMSE (log scale)")
        ax.set_title(f"({letter}) {SHORT[system]}: NMSE", fontsize=15)
        clean(ax, xgrid=True)

    nmse_panel(axA, "lorenz",
               ["spec", "mlp", "aug", "esn_ens", "dmd", "persistence",
                "rk4_stride"], "a")
    nmse_panel(axB, "ks",
               ["spec", "mlp", "aug", "esn_ens", "dmd", "persistence",
                "ifrk4_stride", "rk4_stride_ks"], "b")

    def cov_panel(ax, system, letter, w):
        raw_all = []
        for m in ["spec", "mlp", "aug"]:
            y = curve(system, m, "coverage")[1:]
            t = np.arange(1, len(y) + 1) * DT[system]
            c, ls, _, label = STYLE[m]
            ax.plot(t, y, color=c, lw=1.0, alpha=0.22, zorder=2)
            r = rolling(y, w)
            raw_all.append(y)
            ax.plot(t, r, color=c, ls=ls, lw=1.6 if m == "spec" else 1.2,
                    label=label, zorder=3)
        ax.axhline(0.90, color=G400, ls="--", lw=1.1, zorder=1)
        ymin = min(float(np.nanmin(a)) for a in raw_all)
        ax.set_ylim(ymin - 0.045, 1.005)
        ax.set_xlabel("rollout horizon t")
        ax.set_ylabel("per-horizon coverage")
        ax.set_title(f"({letter}) {SHORT[system]}: coverage", fontsize=15)
        clean(ax)

    cov_panel(axC, "lorenz", "c", 11)
    cov_panel(axD, "ks", "d", 5)

    # ---- shared legend column ----
    lax = fig.add_subplot(gs[:, 2])
    lax.axis("off")
    handles, labels = [], []
    for m in ["spec", "mlp", "aug", "esn_ens", "dmd", "persistence",
              "rk4_stride", "ifrk4_stride", "rk4_stride_ks"]:
        c, ls, mk, label = STYLE[m]
        handles.append(plt.Line2D([], [], color=c, ls=ls, lw=1.6,
                                  marker=mk, ms=7.5))
        labels.append(label)
    handles.append(plt.Line2D([], [], color=G400, ls="--", lw=1.1))
    labels.append("NMSE = 1 threshold / 90% nominal coverage")
    lax.legend(handles, labels, loc="upper left", fontsize=17,
               handlelength=2.6, borderaxespad=0)
    save(fig, "fig4_error_calibration")


# ================================================================ figure 5 ==
def fig5():
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.0, 5.0),
                                   constrained_layout=True)

    # ---- (a) E3 data efficiency ----
    for m in ["spec", "mlp", "aug", "esn"]:
        sub = E3[E3.method == m].groupby("N").vpt
        mean, std = sub.mean(), sub.std(ddof=1)
        c, ls, mk, label = STYLE[m if m != "esn" else "esn_ens"]
        axA.errorbar(mean.index, mean.values, yerr=std.values,
                     color=c, ls=ls, marker=mk, ms=8, lw=2.2,
                     capsize=4, elinewidth=1.5, label=label)
    axA.set_xscale("log")
    axA.set_xticks([64, 256, 1024, 8192])
    axA.set_xticklabels(["64", "256", "1024", "8192"])
    axA.set_xlim(46, 11500)
    axA.set_ylim(0, 12.6)
    axA.set_xlabel("training budget N (transition pairs)")
    axA.set_ylabel("VPT (time units)")
    axA.set_title("(a) Data efficiency (Lorenz-63)")
    hA, lA = axA.get_legend_handles_labels()
    fig.legend(hA, lA, loc="outside upper center", ncol=4, fontsize=13)
    clean(axA, xgrid=True)

    # ---- (b) E4 active learning ----
    colors = {"random": "#0077BB", "uncertainty": "#EE7733",
              "diversity": "#009988"}
    for strat, c in colors.items():
        sub = E4[E4.strategy == strat]
        g = sub.groupby("n_labels").vpt
        axB.plot(g.mean().index, g.mean().values, color=c, lw=1.6,
                 marker="o", ms=7.5, label=strat)
        for s in sub.seed.unique():
            ss = sub[sub.seed == s]
            axB.plot(ss.n_labels, ss.vpt, ls="none", marker="o",
                     ms=5, mfc="white", mec=c, mew=1.0, alpha=0.85)
    axB.set_xlim(0, 1150)
    axB.set_ylim(0, 5.6)
    axB.set_xlabel("number of labelled pairs")
    axB.set_ylabel("VPT (time units)")
    axB.set_title("(b) Active learning (Lorenz-63)")
    axB.legend(loc="upper left", title="acquisition", title_fontsize=13,
               fontsize=13)
    clean(axB)
    save(fig, "fig5_data_efficiency")


# ================================================================ figure 6 ==
def fig6():
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8),
                             constrained_layout=True)
    methods = ["spec", "mlp", "esn"]

    # ---- (a) Lorenz VPT vs rho (log y) ----
    ax = axes[0, 0]
    for m in methods:
        sub = E5[(E5.system == "lorenz") & (E5.method == m) &
                 (E5.arm == "zero_shot")].sort_values("value")
        pts = sorted(zip(list(sub.value.values) + [28.0],
                         list(sub.vpt.values) +
                         [vpt_of("lorenz", m)]))
        c, ls, mk, label = STYLE[m if m != "esn" else "esn_ens"]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c,
                ls=ls, marker=mk, ms=8, lw=2.2, label=label)
    ft = E5[(E5.system == "lorenz") & (E5.arm == "finetuned")]
    ax.plot(ft.value, ft.vpt, marker="*", ms=22, color="#0077BB",
            mec="white", mew=0.8, ls="none")
    ax.annotate("fine-tuned", xy=(35.2, 2.7),
                xytext=(35.2, 4.9), fontsize=13, color="#0077BB",
                ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", color="#0077BB",
                                lw=0.9, shrinkA=2, shrinkB=4))
    ax.axvline(28.0, color=G400, ls="--", lw=1.1)
    ax.text(28.8, 0.085, "training $\\rho$ = 28", fontsize=15, color=G500,
            ha="left", va="center")
    ax.set_yscale("log")
    ax.set_ylim(0.05, 22)
    ax.set_yticks([0.1, 1, 10])
    ax.set_yticklabels(["$10^{-1}$", "$10^{0}$", "$10^{1}$"])
    ax.set_xlim(11, 52)
    ax.set_xlabel("$\\rho$")
    ax.set_ylabel("VPT (time units, log)")
    ax.set_title("(a) Lorenz-63: VPT vs $\\rho$", fontsize=16)
    hA, lA = ax.get_legend_handles_labels()
    ax.legend(hA, [{"SPEC (ours)": "SPEC", "MLP ensemble": "MLP",
                    "ESN ensemble": "ESN"}.get(l, l) for l in lA],
              loc="upper left", fontsize=13)
    clean(ax, xgrid=True)

    # ---- (b) Lorenz coverage vs rho ----
    ax = axes[0, 1]
    for m in methods:
        sub = E5[(E5.system == "lorenz") & (E5.method == m) &
                 (E5.arm == "zero_shot")].sort_values("value")
        pts = sorted(zip(list(sub.value.values) + [28.0],
                         list(sub.coverage.values) +
                         [cov_of("lorenz", m)]))
        c, ls, mk, label = STYLE[m if m != "esn" else "esn_ens"]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c,
                ls=ls, marker=mk, ms=8, lw=2.2, label=label)
    ax.plot(ft.value, ft.coverage, marker="*", ms=22, color="#0077BB",
            mec="white", mew=0.8, ls="none",
            label="fine-tuned at $\\rho$=35")
    ax.axhline(0.90, color=G400, ls="--", lw=1.1)
    ax.text(51, 0.958, "nominal 90%", fontsize=15, color=G500,
            ha="right", va="bottom")
    ax.set_ylim(0.70, 1.0)
    ax.set_xlim(11, 52)
    ax.set_xlabel("$\\rho$")
    ax.set_ylabel("coverage")
    ax.set_title("(b) Lorenz-63: coverage vs $\\rho$", fontsize=16)
    ax.legend(loc="lower left", fontsize=13, ncol=2)
    clean(ax)

    # ---- (c) KS VPT vs L ----
    ax = axes[1, 0]
    for m in ["spec", "mlp"]:
        zero = E5[(E5.system == "ks") & (E5.method == m)].sort_values(
            "value")
        pts = sorted(zip(list(zero.value.values) + [22.0],
                         list(zero.vpt.values) + [vpt_of("ks", m)]))
        c, ls, mk, label = STYLE[m]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c,
                ls=ls, marker=mk, ms=9, lw=1.6, label=label)
    ax.axvline(22.0, color=G400, ls="--", lw=1.1)
    ax.text(23.2, 0.6, "training L = 22", fontsize=15, color=G500,
            ha="left", va="bottom")
    ax.set_xlim(14.5, 33.5)
    ax.set_ylim(0, 27)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel("domain size L")
    ax.set_ylabel("VPT (time units)")
    ax.set_title("(c) KS: VPT vs domain size L", fontsize=16)
    ax.legend(loc="upper right")
    clean(ax, xgrid=True)

    # ---- (d) Robertson VPT vs k1 ----
    ax = axes[1, 1]
    for m in ["spec", "mlp"]:
        zero = E5[(E5.system == "robertson") &
                  (E5.method == m)].sort_values("value")
        pts = sorted(zip(list(zero.value.values) + [0.04],
                         list(zero.vpt.values) +
                         [vpt_of("robertson", m)]))
        c, ls, mk, label = STYLE[m]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c,
                ls=ls, marker=mk, ms=9, lw=1.6, label=label)
    ax.axhline(161.0, color=G400, ls="--", lw=1.1)
    ax.text(0.018, 159, "rollout cap (161 frames)", fontsize=15,
            color=G500, ha="left", va="top")
    ax.set_xlim(0.016, 0.084)
    ax.set_ylim(136, 174)
    ax.set_yticks([140, 150, 160, 170])
    ax.set_xlabel("$k_1$")
    ax.set_ylabel("VPT (frames)")
    ax.set_title("(d) Robertson: VPT vs $k_1$", fontsize=16)
    ax.legend(loc="lower right")
    clean(ax, xgrid=True)
    save(fig, "fig6_distribution_shift")


# ================================================================ figure 7 ==
def fig7():
    # horizontal bars: each method has its own row, so bar labels and
    # speedup callouts cannot collide with the other method's bar
    fig, ax = plt.subplots(figsize=(9.2, 4.6), constrained_layout=True)
    groups = [
        ("Lorenz-63\nRK4 $\\times$50 substeps", "lorenz",
         "rk4_reference"),
        ("Kuramoto-Sivashinsky\nIF-RK4 $\\times$16 substeps", "ks",
         "ifrk4_reference"),
        ("Robertson\nscipy BDF (log grid)", "robertson",
         "bdf_reference"),
    ]
    for i, (title, sysname, m_ref) in enumerate(groups):
        y = 2 - i
        s = float(E6[(E6.system == sysname) & (E6.method == "spec")]
                  .us_per_traj_frame.iloc[0])
        r = float(E6[(E6.system == sysname) & (E6.method == m_ref)]
                  .us_per_traj_frame.iloc[0])
        ax.barh(y + 0.19, s, height=0.30, color="#0077BB", zorder=3)
        ax.barh(y - 0.19, r, height=0.30, color=G400, zorder=3)
        ax.text(s * 1.16, y + 0.19, f"{s:.1f} $\\mu$s", ha="left",
                va="center", fontsize=16, color="#0077BB",
                fontweight="bold")
        ax.text(r * 1.16, y - 0.19, f"{r:.0f} $\\mu$s", ha="left",
                va="center", fontsize=16, color=G700)
        ax.text(s * 3.6, y + 0.19, f"{r / s:.0f}$\\times$ faster",
                ha="left", va="center", fontsize=19,
                fontweight="bold", color="#0077BB",
                bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF",
                          ec="#0077BB", lw=1.0))
    ax.set_xscale("log")
    ax.set_xlim(3, 4200)
    ax.set_xticks([10, 100, 1000])
    ax.set_xlabel("inference cost per trajectory-frame "
                  "($\\mu$s, log scale)")
    ax.set_ylim(-0.62, 2.62)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels([g[0] for g in groups], fontsize=17)
    ax.set_title("Inference cost per frame (2 CPU cores)")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#0077BB",
                             label="SPEC (1 forward pass/frame)"),
               plt.Rectangle((0, 0), 1, 1, color=G400,
                             label="classical reference step")]
    ax.legend(handles=handles, loc="upper right", fontsize=13,
              title="one step per frame", title_fontsize=13)
    clean(ax, xgrid=True)
    save(fig, "fig7_inference_cost")


# ------------------------------------------------------------------- main --
def main():
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    print(f"\nAll figures written to {OUT}")


if __name__ == "__main__":
    main()
