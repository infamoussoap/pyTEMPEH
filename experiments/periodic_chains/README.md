# Periodic bistable chains

The chain at coupling 0.05 has a certified count of `3**d`. The
exact conditional instability index is binomial with parameters
`d` and `1/3`. The sampler uses a product hot bridge. The corrected
count uses the cold occupancy of the certified residual cube and its
known Gaussian mass.

Run from the repository root after installing pyTEMPEH. Use fresh paths
under `runs/` and limit BLAS to one thread for these CPU jobs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pyTEMPEH periodic --dimension 10 --replicas 16 --epsilon .05 \
  --draws 40000 --seed 41601749 --windows 7 --output runs/chain_10_short
python -m pyTEMPEH periodic --dimension 20 --replicas 24 --epsilon .05 \
  --draws 40000 --seed 40584837 --windows 7 --output runs/chain_20_short
```

The outputs report finite-scale estimates and cube-corrected counts
separately. Compare the corrected counts with 59,049 and 3,486,784,401.
The table's wider-noise rows use the same rung and sweep counts,
`--epsilon .10`, and seeds 46018705 and 44915373 for 10D and 20D.
The long rows use 20 ensembles, eight workers, scale 0.05, and the
same ladder sizes. The 10D run uses 160,000 sweeps and seed 51601749.
The 20D run uses 120,000 sweeps and seed 50584837.

For the entry-versus-determinant analysis, rerun the 20D short case
with 120,000 sweeps, five ensembles and `--save-samples`. Use the
result directory as the input to the determinant analysis.

```sh
python -m experiments.periodic_chains.determinants \
  runs/chain_20_original --output runs/chain_20_determinants.json
```

## Scaling and budget diagnostics

```sh
chain() { python -m experiments.periodic_chains.run "$@"; }
for pair in 10:16 20:24 40:32 80:48; do
  d=${pair%:*}
  rungs=${pair#*:}
  chain scale --dimension "$d" --rungs "$rungs" --seed "$((57722061+d))" \
    --draws 80000 --metric-block 8 --save-stride 3 --ensembles 20 --workers 8 \
    --output "runs/scale_d$d"
done

for pair in 40:32 80:48; do
  d=${pair%:*}
  rungs=${pair#*:}
  chain scale --dimension "$d" --rungs "$rungs" --seed "$((57722061+d))" \
    --draws 500000 --metric-block 8 --save-stride 3 --ensembles 20 --workers 8 \
    --checkpoints 20000 40000 80000 100000 150000 200000 250000 300000 \
      350000 400000 450000 500000 --output "runs/budget_d$d"
done
```

Each budget run reuses the trajectory and hot anchor across prefixes.
The earlier 40D five-ensemble comparison uses the same seed with
`--ensembles 5`. The 160D pilot uses 64 rungs, 20,000 sweeps,
seed 47722221, five ensembles, one worker, block size eight and
recording stride three.

## Rare-class diagnostics

```sh
for draws in 1600000 16000000; do
  chain stable --dimension 10 --rungs 16 --draws "$draws" --seed 45013451 \
    --save-stride 19 --output "runs/chain_stable_$draws"
done

for pair in 10:16 20:24; do
  d=${pair%:*}
  rungs=${pair#*:}
  chain rungs --dimension "$d" --rungs "$rungs" --draws 40000 \
    --seed "$((82457107+d))" --ensembles 20 --output "runs/chain_rungs_$d"
done
```

The nominal stable fraction is `(2/3)**d`. The rung output
distinguishes instantaneous Jacobian inertia from the branch index
inside the certified cube.
