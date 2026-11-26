# SPEC surrogates - publication figures

All figures are generated deterministically from the CSV/NPZ artifacts in
`results/` by `scripts/make_figures.py` (300-dpi PNG + vector PDF, colorblind-
safe Paul Tol palette, DejaVu Sans). Regenerate with:

```bash
python scripts/make_figures.py
```

**Quality control.** Every figure passes an automated overlap audit before it
is written (fail-loud `audit()` in `scripts/make_figures.py`): pairwise
text/text bounding-box intersections, annotation-text and legend collisions
against plotted line vertices, text-vs-bar intersections, and out-of-canvas
text. Tick labels are included only when their tick location lies inside the
axis view. All seven figures report `no overlaps detected`; they were
additionally reviewed visually (panel by panel) for rendering quality.

| figure | panels | source artifacts |
|---|---|---|
| `fig1_rollouts` | 3 | `results/rollout_examples/*.npz` (median seed) |
| `fig2_ks_spacetime` | 3 | `results/rollout_examples/ks_{spec,mlp}.npz` |
| `fig3_vpt_summary` | 4 | `results/e7_bootstrap_ci.csv` |
| `fig4_error_calibration` | 4 | `results/curves/*.npz` (median seed) |
| `fig5_data_efficiency` | 2 | `results/e3_data_efficiency.csv`, `results/e4_active_learning.csv` |
| `fig6_distribution_shift` | 4 | `results/e5_shift.csv` + nominal points from `results/e1_fidelity.csv` |
| `fig7_inference_cost` | 1 | `results/e6_speedup.csv` |

## Figure captions

### Figure 1 - Qualitative rollout fidelity (ODE systems)

(a) Lorenz-63: x(t) for a held-out test trajectory, truth (black) vs the
SPEC ensemble mean (blue, with a +/- 2 sigma ensemble band) and the MLP
ensemble mean (dashed). The surrogate tracks the chaotic oscillation up to
its decorrelation time (median VPT 5.9 time units) and the ensemble spread
grows exactly where the trajectory becomes unpredictable.
(b) Robertson: all three species on the 8-decade log-time grid (each frame
is one log-grid step, t = 10^-5.95 .. 10^1.95); SPEC mean (blue markers,
every 8th frame) sits on top of the BDF reference (black) including the
stiff transient of species B (3.5e-3 -> 1.8e-7 within the first frames).
(c) Pendulum: p(t) for 60 time units; SPEC stays on the true orbit
(median VPT 52.1 of a 60.1-unit rollout).

### Figure 2 - Kuramoto-Sivashinsky spacetime error maps

(a) Truth u(x, t) for t = 0.25..15 (of the 40.25-unit rollout), symmetric
diverging colormap; (b) absolute error of the SPEC ensemble mean and (c) of
the best plain-MLP seed's ensemble mean, shared sequential color scale.
This is the one-step/rollout dissociation of finding 4 made visible: SPEC
decorrelates early (VPT 3.3) although its one-step validation error is
~5x lower than the MLP's; the MLP stays coherent to t ~ 12.

### Figure 3 - Rollout fidelity summary (headline figure)

Median valid prediction time with 95% bootstrap CI (over test-trajectory
draws of the seed-averaged VPT; E7) for all methods on the four systems,
sorted per panel. Dots are medians, bars are CIs; SPEC is the filled blue
circle, ablations are open circles, the dashed vertical line is the rollout
cap (full-length rollout). Value labels are placed clear of the cap line.
Reading: on Lorenz the ESN ensemble leads (10.8 vs SPEC 5.9 - an honest
strong baseline); on Robertson SPEC, MLP and DMD all reach the 161-frame
cap while naive RK4 at the stride stops at 53; on KS only IF-RK4 (exact
linear integration at the stride) beats the learned models; on the
pendulum SPEC (52.1) is statistically inseparable from Verlet (60.1, cap)
and beats every learned ablation except spec_nosym.

### Figure 4 - Error growth and conformal calibration vs horizon

(a) Lorenz-63 and (b) KS: NMSE of the ensemble-mean rollout vs horizon
(log y). The dotted black "RK4 @ stride (diverges)" series leaves the panel
after one frame (NMSE -> 10^62 on KS; stability limit of the explicit
scheme at the surrogate stride). The horizontal dashed line is the
NMSE = 1 VPT threshold.
(c) Lorenz-63 and (d) KS: per-horizon empirical coverage of the
split-conformal intervals (thin lines: raw; thick lines: rolling mean over
~1 time unit) against the 0.90 nominal level (dashed). Coverage holds at
or above nominal for SPEC on both systems (0.90-0.96), degrading only at
long horizons where few trajectories remain undecorrelated.

### Figure 5 - Data efficiency and active learning (Lorenz)

(a) E3: mean VPT (+/- 1 std over 3 seeds) vs training-pair budget N for
SPEC, MLP, MLP+augmentation, and ESN. SPEC is the strongest learner at
N = 64 (1.71 vs 1.37 MLP); from N = 256 up the ESN with a budget-scaled
washout dominates (10.9 at N = 8192).
(b) E4: mean VPT vs number of labelled pairs for three acquisition
strategies (small open circles: individual seeds). No acquisition strategy
beats random sampling (finding 8): at the final round random 3.50 vs
uncertainty 3.57 vs diversity 4.51 - within seed noise.

### Figure 6 - Distribution-shift stress tests (E5)

(a) Lorenz-63 zero-shot VPT vs rho (log y; training at rho = 28, dashed
line). All methods degrade smoothly away from the training parameter; the
star marks the fine-tuned recovery arm at rho = 35 (VPT 2.40 vs 0.34
zero-shot, coverage restored to 0.936).
(b) Coverage vs rho: zero-shot calibration degrades monotonically with
shift magnitude (0.95 at rho = 24.5 -> 0.82 at rho = 50); the fine-tuned
arm (star) returns to nominal.
(c) KS: VPT vs domain size L, including the nominal L = 22 point (E1 seed
1). The plain MLP generalises better to smaller domains, SPEC to the
regime it was trained on; both degrade at L = 32.
(d) Robertson: VPT vs k1 - both surrogates sit at the 161-frame rollout
cap at every shift (2x down, 2x up in k1): the stiff system is the easy
case for the learned maps and the hard case for naive integrators.

### Figure 7 - Measured inference cost (E6)

Per-trajectory-frame inference cost (log scale, 2 CPU cores): one SPEC
forward pass vs one classical reference step per system - RK4 x50
substeps (Lorenz), IF-RK4 x16 substeps (KS), scipy BDF over the log grid
(Robertson). Measured speedups: Lorenz 10x, KS 14x, Robertson 131x.
(KS speedup corrected in review from an earlier 232x overcount.)
