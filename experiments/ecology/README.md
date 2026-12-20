# Higher-order ecology

The coupled polynomial models describe pairs of species with nonlinear
interactions across pairs. The native C++ sampler targets the
determinant-corrected density for additive perturbations of physical
growth rates. The marked count measures positive equilibria whose
instability index changes when the same turnover rates are rearranged.

From the repository root, install pyTEMPEH and the optional dependencies
used by this study.

```sh
python -m pip install -e . matplotlib mpmath
sh experiments/ecology/paper.sh check runs/ecology_check
```

The check certifies all 729 complex roots for each of four perturbed
12-species systems, reproduces the original five-ensemble PT-MAKLA run,
and replays the first ensemble. The replay checks its count, saved
positions and stability marks against the original prefix.

## Paper cases

Start each group in a fresh output directory. Set `WORKERS` to
limit the number of concurrent native ensembles if needed.

| Case | Run | What it writes |
| --- | --- | --- |
| 12-species control | `sh experiments/ecology/paper.sh control runs/ecology_12` | Census over 512 displacements, baseline PT-MAKLA, and both frozen-ladder SMC runs |
| 12-species budget sweep | `sh experiments/ecology/paper.sh budget runs/ecology_12` | Twenty long ensembles and the feasible and affected count intervals at nested budgets. This case uses the census and baseline outputs from `control`. |
| 64-species stress test | `sh experiments/ecology/paper.sh stress runs/ecology_stress` | Matched-budget PT-MAKLA and SMC, the longer PT repeat, and the two importance comparisons |
| 64, 128 and 256 species | `sh experiments/ecology/paper.sh scale runs/ecology_scale` | Both coupling settings, convergence diagnostics, and independent-block predictions. The 64-species runs also provide the earlier stress-test comparison. |
| 16-species witnesses | `sh experiments/ecology/paper.sh witness runs/ecology_witnesses` | Directed interval certificates for the two heterogeneous networks |

The long runs can be expensive. The tracked fixtures contain the fitted
pair-mixture anchors and frozen SMC ladders used in the paper. They are
inputs to the experiments. Sampler draws, census arrays, and generated
summaries are written under the selected output directory.
