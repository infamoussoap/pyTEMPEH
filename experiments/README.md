# Reproducing the experiments

- [Two-dimensional bistable system](bistable_2d/README.md)
- [Periodic chains](periodic_chains/README.md)
- [Higher-order ecology](ecology/README.md)
- [Kuramoto oscillator networks](kuramoto/README.md)

The scripts are run from the repository root with pyTEMPEH installed.
Raw runs under `runs/` are ignored by Git. The drivers write summaries
for the manuscript's local plotting and table scripts.

## Shared bistable comparisons

The coverage calculation takes four disjoint groups of five ensembles
and one group of 20 from each replicate. The ablation compares the
surrogate force, exact force and residual-only proposal with
post-reweighting at matched sweep and CPU budgets.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.coverage --cases 2d005 2d010 2d020 2d010eq 10d005 \
  --output runs/coverage
python -m experiments.ablation --dimensions 2 --output runs/ablation_2d
python -m experiments.ablation --dimensions 10 --output runs/ablation_10d
```

Coverage can resume completed groups. For a new run, select a fresh
directory. Matched-CPU sweep counts can vary with the machine.
