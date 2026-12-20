# pyTEMPEH

**Tempered Equilibrium Hunting** samples regular equilibria and estimates
their counts with a Jacobian-corrected residual ensemble.

## Native surrogate PT-MAKLA

The Python interface runs independent full temperature ladders in C++.
The default is five ensembles and at most one ensemble per available CPU
worker. The sampler attempts one odd or even exchange round after every
10 local proposals per rung. Momentum persistence is configured
separately. Warmup adapts the preconditioner, adjacent temperature gaps,
and step sizes toward 90% local Metropolis acceptance. Sampling uses the
frozen tuning. The uniform rung of a compact model uses independent
refreshes and is excluded from the local acceptance rate.

## Install and run

Build with a C++17 compiler and Python 3.10 or later.

```sh
python -m pip install -e .
python -m pyTEMPEH bistable --epsilon 0.05
python -m pyTEMPEH periodic --dimension 10 --replicas 16 --draws 100000
python -m pyTEMPEH periodic --dimension 20 --draws 120000
python -m pyTEMPEH kuramoto --nodes 21 --topology tree --replicas 32
python -m pyTEMPEH ecology --family separable --species 2 --epsilon 0.005
python -m pyTEMPEH ecology --species 5 --degree 3 --realizations 5
```

For a local build with existing pybind11 headers, set
`PYTEMPEH_PYBIND11_INCLUDE` to the directory containing `pybind11/` and
run `python setup.py build_ext --inplace`. The native interface and its
quadrature references use NumPy and SciPy.

Use `--workers` to limit parallelism and `--output DIRECTORY` to save the
summary, fitted ladders, and per-ensemble diagnostics. Add
`--save-samples` to save cold positions and corrected energies from all
rungs. The live terminal output includes elapsed time, an ETA, cold
acceptance, min/median/max adjacent swap acceptance, and round trips.
`--swap-interval 6` reproduces the legacy exchange cadence for a direct
comparison with the new default.

## Python API

```python
import numpy as np

from pyTEMPEH.models import bistable
from pyTEMPEH.sampler import (DEFAULT_ENSEMBLES, SamplerConfig, default_workers,
                             initial_ladder, print_progress, random_starts,
                             sample)

model = bistable()
config = SamplerConfig()
config.epsilon = 0.05
config.workers = default_workers(DEFAULT_ENSEMBLES)
beta = initial_ladder(model, config.epsilon, replicas=8)
rng = np.random.default_rng(123)
starts = random_starts(model, (DEFAULT_ENSEMBLES, len(beta)), rng)
ensembles = sample(model, starts, beta, config, progress=print_progress)
```

Calls to `sample` return one record per ensemble. Starts are in sampler
coordinates. Returned positions are in native Cartesian coordinates,
wrapped angles, or free simplex coordinates. Energies are ordered cold to
hot. Sampling retains a seed per ensemble independent of the worker count.

- **Bistable systems.** The 2D run compares nine mode masses and the cold
  normalizer against quadrature. The periodic runs at coupling 0.05 use
  the existing product hot bridge and residual-cube correction.
- **Kuramoto.** Pass centered frequencies, an edge list, and positive
  edge weights to `pyTEMPEH.models.kuramoto`. The CLI supports trees,
  paths, rings, grids, degree-preserving randomised regular graphs, and
  small-world graphs. For a tree, repeat the same seed with
  `--extra-edges 1`, `--extra-edges 2`, and so on to hold the natural
  frequencies fixed while adding chords. The default drops the pinned
  node's residual equation. `--orthonormal` uses the full centered
  residual norm, as in the previous oscillator tests.
- **Ecology.** Pass abundance-space or homogeneous monomial exponents
  with coefficients to `pyTEMPEH.models.ecology`. The CLI supplies
  independent Kostlan polynomials and separable benchmarks with exact
  positive counts. The uniform simplex volume anchors the count.
  Dense high-degree Kostlan models grow combinatorially in the number
  of coefficients. Explicit sparse terms can be passed from Python.

Tree and ecology summaries distinguish finite-scale counts from exact
root counts where available. Stability estimates from root refinement
report how many draws resolved to regular roots. Zero detections in a
rare stability class provide a sampling diagnostic. Use the polynomial
ensemble expectation to compare across independent model realisations.

```sh
python -m unittest discover -s tests -v
```

## Repository layout

- `pyTEMPEH/` contains the Python API, CLI and numerical references.
- `cpp/` contains the C++17 model and sampler implementations.
- `tests/` contains the native regression tests.
- [`experiments/`](experiments/README.md) contains reproducible benchmark runs.

The manuscript, historical campaigns, and existing run output stay in
the local workspace. The manuscript reproduction index is
`report/REPRODUCE.md` in that workspace.
