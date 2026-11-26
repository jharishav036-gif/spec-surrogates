# Full review of the SPEC-surrogates repository

Review scope: complete audit of `src/`, `experiments/`, `scripts/`,
`tests/`, `data/`, and `results/`; every headline number in
`results/RESULTS.md` re-derived from the stored CSVs/NPZs; unit tests
re-run; load-bearing claims re-verified empirically (diagnostic
re-training, clip bit-identity, benchmark re-timing, data regeneration
checksums). Verification is automated in `scripts/audit_results.py`
(43 checks, all passing) and `tests/` (8 tests, all passing).

## Verdict

**Approved.** The pipeline is methodologically sound (anti-leakage
splits verified, conformal machinery correct, equivariance exact to
machine precision, baselines honest), and after the corrections listed
below every number in `RESULTS.md` is re-derived from the artifacts and
every claim is backed by a check.

## Issues found and fixed in this review

1. **E6 KS speedup was inflated 16x (critical, fixed).** The classical
   KS benchmark advanced `F * stride` frames per trajectory but divided
   by `F`, so the IF-RK4 reference cost was overcounted by 16x.
   Reported KS speedup changed from 232x to **14x** (measured
   1114 us/frame vs 80 us/frame). Lorenz (10x) and Robertson (131x)
   were benchmarked correctly and are re-measured, unchanged within
   timing noise.
2. **E5 fine-tuned-arm coverage was an artifact (major, fixed).** The
   recovery arm calibrated its conformal quantiles from a single
   trajectory (n=1), which yields the *observed* score itself as the
   quantile; the reported 0.674 coverage measured that artifact, not
   fine-tuning. The fine-tune set now contains 17 trajectories
   (trajectory 0 - the original source, bit-identical - plus 16 held-out
   shifted-parameter calibration trajectories), and the arm reports
   VPT 2.40 (unchanged) with coverage **0.936**.
3. **E3 ESN was degenerate at small N (major, fixed).** With a fixed
   200-frame washout on a 64-frame budget the ESN readout was fitted on
   **1 training row**. The washout now scales with the budget (max 25%
   of frames). E3 ESN VPT at N=64/256 changes from 0.18/1.85 to
   0.69/5.64; the ESN is now honestly strong from N=256 up, and SPEC's
   low-data advantage holds at N=64 only (finding 3 reworded).
4. **Two inconsistent "medians" in the per-system tables (major,
   fixed).** The bootstrap-CI table pooled per-trajectory VPT across
   seeds while the Wilcoxon lines used the seed-averaged per-trajectory
   vector; e.g. KS `mlp` appeared as 6.47 in the table and 12.14 in the
   text. The bootstrap now resamples trajectories of the seed-averaged
   vector (the same aggregation the tests use), so all medians agree
   and the seed correlation is respected. P-values are unchanged.
5. **Overstated coverage claim (moderate, fixed).** "Within Monte-Carlo
   noise of the 0.90 nominal level" was not accurate for Lorenz (0.963)
   and Pendulum (0.952). Finding 1 now states the observed 0.90-0.96
   range and explains the small-calibration-set conservatism
   (finite-sample conformal level 0.96/1.0/1.0 at n_cal = 24/16/12).
6. **Dangling negative-result reference (moderate, fixed).** Finding 8
   cites `euler_target` rows in `hparam_selection.csv`, but exp0 no
   longer generated them on a fresh run. The Euler-target negative
   control is now a first-class arm of `exp0_tuning.py`
   (`vector_field_euler` phys target in `src/training.py`), so the
   rejected-first-order-physics-loss result regenerates end-to-end.
7. **E4 early stopping validated on training data (moderate, fixed).**
   The active-learning loop used the last 64 *labelled* pairs as its
   early-stopping validation set (val subset of train). It now uses the
   fixed pool-tail validation split, as in E3, identical across
   strategies. E4 re-run: uncertainty 3.57 vs random 3.50 at the final
   round - the negative result stands (no meaningful advantage).
8. **Finding 6 numeric correction (minor, fixed).** Measured max |z| on
   trajectory is 2.93 (Lorenz) and 5.11 (Robertson), not "2.9-3.2" for
   both; rollouts are bit-identical with the clip disabled on both
   systems, and the unclipped KS rollout diverges, exactly as
   documented. Finding 4's "~6x" one-step gap is measured at 5.3x
   (reworded to ~5x).

## What was verified and left unchanged

* **Equivariance is exact**: `sym_err = 0.0` for every SPEC row on
  Lorenz/KS/Pendulum (machine precision, as designed); plain nets
  violate the symmetry at 3e-4 - 5e-5.
* **Conservation on Robertson**: SPEC 3.4e-7 vs MLP 8.0e-4 (projection
  layer works as specified).
* **Anti-leakage protocol**: pool/calibration/test from independent
  seeds; validation is the time-ordered pool tail; normalisation and
  `train_var` from the training region only; shifted sets are fresh
  trajectories. Verified in code and by the data checksums.
* **Data determinism**: regenerating `data/lorenz` reproduces every
  file byte-identically except the (intentionally extended)
  fine-tune set; DATACARD SHA-256 entries match the files.
* **E1 fidelity/calibration table**: 59 rows, no missing metrics, all
  coverage/CRPS present for surrogate methods; Wilcoxon + Holm
  statistics deterministic and unchanged.
* **Findings 2-8** re-verified against the (corrected) artifacts,
  including the E5 monotone coverage degradation, the ESN dominance on
  Lorenz, the KS one-step/rollout dissociation (diagnostic re-run:
  9.0e-7 vs 4.8e-6), and the Verlet/IF-RK4 classical bounds.

## Known limitations that remain (documented, accepted)

* Calibration-set sizes (24/16/12 trajectories) make the 0.90 intervals
  conservative by construction; this is inherent to split conformal at
  these sizes and now stated explicitly.
* The E7 bootstrap CI is a CI over test-trajectory draws of the
  seed-averaged VPT (seed-to-seed variability is reported separately
  through the three seeds per method).
* ESN test rollouts use the observed warm-up prefix of the very
  trajectory being forecast (standard reservoir-computing continuation
  protocol; disclosed in `experiments/common.py`; no other method sees
  any of the evaluated trajectory).
