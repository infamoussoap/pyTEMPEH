#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
  printf 'Usage: %s {check|control|budget|stress|scale|witness} output\n' "$0" >&2
  exit 2
fi

case_name=$1
out=$2
fixtures=experiments/ecology/fixtures
python=${PYTHON:-python}
workers=${WORKERS:-5}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p "$out"

run() {
  module=$1
  shift
  "$python" -m "experiments.ecology.$module" "$@"
}

pt() {
  run run_native --epsilon .12 --graph-seed 41607951 --shared-edge-signs \
    --mean-total 1.25 --turnover 2 --anchor-jump-interval 3 --metric-block 2 \
    --workers "$workers" "$@"
}

ring() {
  pt --modules 6 --layout ring --coupling .22 --replicas 32 --seed 593746128 \
    --windows 5 --window 500 --calibration 3200 --settle 3600 \
    --first-kish .85 --stride 4 --anchor-profile pressure \
    --draws 33000 --output "$out/pt"
}

smc_ring() {
  run smc --modules 6 --layout ring --mala-blocks 3 --refreshes 8 \
    --step .1 --hot-step .45 --ladder "$fixtures/smc_ladder_12.json" "$@"
}

holdout() {
  pt --modules 32 --layout local3 --replicas 60 --anchor-profile pressure \
    --stride 12 "$@"
}

case "$case_name" in
  check)
    run census --draws 4 --output "$out/reference"
    ring
    run budget --source "$out/pt" --ensemble 0 --multiplier 1 \
      --output "$out/replay"
    ;;
  control)
    run census --draws 512 --output "$out/reference"
    ring
    smc_ring --particles 2048 --moves 24 --seed 991622343 --output "$out/smc"
    smc_ring --particles 8192 --moves 40 --seed 265001637 \
      --output "$out/smc_larger"
    ;;
  budget)
    ensemble=0
    while [ "$ensemble" -lt 20 ]; do
      run budget --source "$out/pt" --ensemble "$ensemble" \
        --output "$out/budget/replay_e${ensemble}_budget64"
      ensemble=$((ensemble + 1))
    done
    run summarize --ensembles 20 --directory "$out/budget" \
      --reference "$out/reference/summary.json" \
      --output "$out/budget_sweep.json" --figure "$out/budget_sweep"
    ;;
  stress)
    anchor="$fixtures/anchor_m32_g022.npz"
    pt --modules 32 --layout local3 --coupling .22 --replicas 64 \
      --seed 864291307 --draws 31000 --windows 5 --window 600 \
      --calibration 4500 --settle 6500 --pilot-draws 512 --first-kish .8 \
      --stride 16 --paired-reference "$anchor" --output "$out/pt_extended"
    run run_smc_benchmark --paired-reference "$anchor" \
      --ladder "$fixtures/smc_ladder_64.json" --seed 881990257 \
      --particles 1536 --moves 32 --refreshes 8 --output "$out/smc_extended"
    run targeted_importance --training 32768 --draws 32768 --seed 347902159 \
      --output "$out/targeted"
    run targeted_importance --training 0 --draws 39322 --seed 548025911 \
      --output "$out/triangular"
    holdout --coupling .22 --seed 310632287 --draws 110000 --settle 30000 \
      --spread 1.2 --first-kish .8 --output "$out/local_g022_recheck"
    run analyze_coupled --output "$out/pt_extended_diagnostics.json" \
      "$out/pt_extended"
    run analyze_coupled --output "$out/local_g022_recheck_diagnostics.json" \
      "$out/local_g022_recheck"
    ;;
  scale)
    holdout --coupling .22 --seed 921909154 --draws 105000 \
      --output "$out/local_g022"
    holdout --coupling .30 --seed 924109101 --draws 105000 \
      --output "$out/local_g030"
    for n in 64 128; do
      if [ "$n" -eq 64 ]; then
        rungs=70; draws=14000; stride=70
      else
        rungs=82; draws=10000; stride=50
      fi
      for g in 22 30; do
        seed=$((803579077 + n))
        if [ "$g" -eq 30 ]; then seed=$((seed + 183794219)); fi
        pt --modules "$n" --layout local3 --coupling ".$g" --replicas "$rungs" \
          --draws "$draws" --stride "$stride" --seed "$seed" \
          --windows 5 --window 500 --calibration 4000 --settle 2400 \
          --pilot-draws 512 --first-kish .8 \
          --paired-reference "$fixtures/anchor_m${n}_g0${g}.npz" \
          --output "$out/pt_m${n}_g0${g}"
      done
    done
    run analyze_coupled --output "$out/scale_diagnostics.json" \
      "$out"/pt_m*_g0*
    for g in 022 030; do
      run analyze_coupled --output "$out/local_g${g}_diagnostics.json" \
        "$out/local_g$g"
    done
    run block_comparison --output "$out/block_comparison.json" \
      "$out/local_g022" "$out/local_g030"
    ;;
  witness)
    for model_seed in 127593883 271108509; do
      case "$model_seed" in
        127593883) seed=172654514 ;;
        271108509) seed=316169140 ;;
      esac
      run heterogeneous --species 16 --model-seed "$model_seed" \
        --rate-seed 895616273 --seed "$seed" --coupling .85 \
        --triad-strength .45 --epsilon .085 --replicas 36 --draws 10000 \
        --stride 8 --workers 1 --windows 4 --window 350 --calibration 1600 \
        --settle 1000 --pilot-draws 768 --output "$out/hetero_$model_seed"
    done
    run heterogeneous_witness "$out/hetero_271108509" "$out/hetero_127593883" \
      --output "$out/witnesses.json"
    ;;
  *)
    printf 'Unknown ecology case: %s\n' "$case_name" >&2
    exit 2
    ;;
esac
