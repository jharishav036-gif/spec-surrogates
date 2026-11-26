#!/usr/bin/env bash
# End-to-end reproduction of all experiments in the SPEC-surrogates study.
#
# Requirements: python >= 3.12 with the packages in requirements.txt.
# Approximate total runtime on 2 CPU cores: 3-4 hours.
#
# Every experiment script is idempotent and checkpointed: rows already in
# the results CSVs are skipped, so a killed run resumes where it stopped.
# The per-system commands below are repeated because each invocation has
# an internal 480 s time budget (chunks); repeat until a run prints no
# new rows.  Data generation is fully deterministic (see data/DATACARD.md).
set -euo pipefail
cd "$(dirname "$0")"

echo "== 0. unit tests =="
python -m pytest tests/ -q

echo "== 1. deterministic datasets (anti-leakage splits, data card) =="
python -m src.data

echo "== 2. hyper-parameter selection on validation splits only =="
python -m experiments.exp0_tuning nets
python -m experiments.exp0_tuning esn lorenz
python -m experiments.exp0_tuning esn robertson
python -m experiments.exp0_tuning esn ks
python -m experiments.exp0_tuning esn pendulum

echo "== 3. E1/E2 rollout fidelity + conformal calibration =="
# chunked: repeat each line until it completes (idempotent)
for sysname in lorenz robertson ks pendulum; do
  for chunk in 1 2 3 4 5 6 7 8; do
    python -m experiments.exp1_fidelity_calibration "$sysname" 480
  done
done

echo "== 4. E3 data efficiency =="
for chunk in 1 2 3 4 5; do
  python -m experiments.exp3_data_efficiency lorenz 480
done

echo "== 5. E4 active learning =="
for chunk in 1 2 3 4; do
  python -m experiments.exp4_active_learning 480
done

echo "== 6. E5 distribution-shift stress tests =="
for sysname in lorenz ks robertson; do
  for chunk in 1 2 3; do
    python -m experiments.exp5_shift_stress "$sysname" 480
  done
done

echo "== 7. E6 inference-cost benchmark =="
python -m experiments.exp6_speedup

echo "== 8. E7 statistics (Wilcoxon + Holm, bootstrap CIs) =="
python -m experiments.exp7_statistics

echo "== 9. results summary =="
python scripts/make_results_md.py

echo "== 10. publication figures (with overlap audit) =="
python scripts/make_figures.py

echo "Done. See results/RESULTS.md and results/FIGURES.md"
