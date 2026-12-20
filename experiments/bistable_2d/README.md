# Two-dimensional bistable benchmark

The coupled system at coupling 0.2 has nine regular equilibria.
The benchmark uses the C++ surrogate PT-MAKLA kernel and compares its
count and basin probabilities with deterministic quadrature.

From the repository root, install the package and run the fixed-seed check.

```sh
python -m pip install -e .
python -m experiments.bistable_2d.run --output runs/bistable_check
```

The check verifies the nine analytic roots, visits to all nine basins,
and agreement between two cold quadratures. It checks the count
against the finite-noise quadrature within 5% and the basin
probabilities within 0.035 total variation. These are smoke-test
tolerances for this fixed run.

Reproduce the paper's five-ensemble, eight-rung runs at residual scales
0.05, 0.10 and 0.20, with 20,000 and 100,000 sweeps and both starting
protocols.

```sh
python -m experiments.bistable_2d.run --case paper --workers 5 \
  --output runs/bistable_paper
```

Use a fresh output directory for each invocation. Each run writes a
`summary.json` with the quadrature reference, empirical estimates,
intervals and tuning. Add `--save-samples` to keep the draws and rung
energies for reanalysis.
