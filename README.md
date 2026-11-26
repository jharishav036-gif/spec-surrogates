# SPEC: Symmetry-aware Physics-informed Ensembles with Conformal calibration

Research code for data-driven surrogates of dynamical systems with
**exact structural guarantees, calibrated uncertainty, and honest
benchmarks** across four canonical systems.

## Authors

**Rishav Jha** and **Suresh Kumar Sahani**\*

Faculty of Science, Technology and Engineering, Rajarshi Janak
University, MIT Campus, Janakpurdham, Nepal

\* Corresponding author: sureshsahani54@gmail.com

## What SPEC is

A one-step flow-map surrogate

```
F(x) = A^-1 H(A(x)),   A(x) = (x - mu) / sigma,   H(z) = z + h(z)
```

with three ingredients layered on a plain network `h`:

1. **Architectural equivariance** - `H` is replaced by its group average
   `H_eq(z) = (H(z) + g H(g z)) / 2` for the exact discrete symmetry `g`
   of the system (Lorenz: R = diag(-1,-1,+1); pendulum: (q,p)->(-q,-p);
   KS: u(x) -> -u(-x)). Equivariance holds to machine precision for any
   parameters of `h`, and the normalisation statistics are chosen to
   commute with `g`.
2. **Physics priors** - an RK4 flow-consistency loss (Lorenz), an exact
   linear-conservation projection layer (Robertson), and a Hamiltonian
   drift penalty (pendulum).
3. **Deep ensembles + split conformal** - per-horizon, per-dimension
   conformal calibration of the ensemble, giving distribution-free
   marginal coverage; CRPS and rolling-coverage diagnostics.

## Systems

| system | kind | symmetry | stride | classical baselines |
|---|---|---|---|---|
| Lorenz-63 | chaotic ODE | Z2 rotation | dt=0.1 | persistence, DMD, RK4@stride, ESN |
| Robertson | stiff kinetics | (conservation) | log-time grid | persistence, DMD, RK4@stride, ESN |
| Kuramoto-Sivashinsky | chaotic PDE, L=22 | Z2 flip | 0.25 (16 IF-RK4 substeps) | persistence, DMD, RK4@stride, IF-RK4@stride, ESN |
| Pendulum | Hamiltonian | Z2 negation | dt=0.1 | persistence, DMD, Verlet@stride, ESN |

## Repository layout

```
src/            systems, symmetries, models, conformal, baselines, data, training, active, metrics
experiments/    exp0 tuning, exp1 fidelity+calibration, exp3 data efficiency,
                exp4 active learning, exp5 shift stress, exp6 speedup, exp7 statistics
scripts/        diagnostics, results-table and figure generation
tests/          unit tests (equivariance exactness, conservators, conformal coverage, ...)
data/           deterministic datasets + DATACARD.md (regenerate: python -m src.data)
results/        all CSVs + figure-input NPZs + RESULTS.md + FIGURES.md
results/figures publication figures (PNG 300 dpi + PDF, overlap-audited)
reproduce.sh    end-to-end pipeline
```

## Reproduce

```bash
pip install -r requirements.txt
bash reproduce.sh        # ~3-4 h on 2 CPU cores; idempotent, chunked
```

Headline results, honest limitations, and negative results:
**[results/RESULTS.md](results/RESULTS.md)**.

## Anti-leakage protocol

* Training pool, calibration trajectories, and test trajectories come
  from independent seeds (see `src/data.py`, verified in `tests/`).
* Validation = contiguous tail of the training pool (time-ordered);
  hyper-parameters selected on validation only.
* Normalisation statistics from the training region only.
* Shifted test sets are fresh trajectories at shifted parameters,
  never seen in training or calibration.
* Active learning retrains from scratch each round, acquisition scores
  use only the current model.

## License

MIT (see `LICENSE`).

## Citation

If you use this code, data, or figures, please cite the associated
article by Rishav Jha and Suresh Kumar Sahani. Citation metadata is in
[`CITATION.cff`](CITATION.cff).
