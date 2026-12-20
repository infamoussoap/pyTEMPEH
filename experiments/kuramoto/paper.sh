#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
  printf 'Usage: %s {paired|mesh|warm|noise|stable} output\n' "$0" >&2
  exit 2
fi

case_name=$1
out=$2
python=${PYTHON:-python}
workers=${WORKERS:-4}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p "$out"

run() {
  module=$1
  shift
  "$python" -m "experiments.kuramoto.$module" "$@"
}

case "$case_name" in
  paired)
    run reference_pair --output "$out/pair_reference.npz"
    run run_unicycle --workers "$workers" --output "$out/physical_pair"
    run analyze_unicycle --input "$out/physical_pair" \
      --reference "$out/pair_reference.npz" --output "$out/winding.json"
    ;;
  mesh)
    run run_graphs --nodes 25 --epsilon .08 .15 \
      --seed 8745339 57321919 22804111 18394724 57904042 11182970 \
             54071017 74234099 3515671 18824675 32187020 28844841 \
      --draws 35000 --replicas 42 --workers "$workers" \
      --window 900 --calibration 5400 --settle 1800 --output "$out/mesh25"
    run run_graphs --nodes 41 --epsilon .10 .18 \
      --seed 34087613 35170661 72214903 39660813 \
      --draws 50000 --replicas 52 --workers "$workers" \
      --window 1500 --calibration 9000 --settle 3000 --output "$out/mesh41"
    run analyze_mesh --input "$out/mesh25" "$out/mesh41" \
      --output "$out/mesh_analysis.json"
    ;;
  warm)
    run run_graphs --nodes 25 --epsilon .4 .6 --seed 8745339 57321919 \
      --draws 45000 --replicas 40 --workers "$workers" \
      --window 900 --calibration 5400 --settle 1800 --output "$out/warm25"
    run run_graphs --nodes 41 --epsilon .6 --seed 34087613 \
      --draws 60000 --replicas 48 --workers "$workers" \
      --window 1200 --calibration 7200 --settle 2400 --output "$out/warm41"
    run run_graphs --nodes 25 --epsilon .08 --seed 8745339 57321919 \
      --draws 120000 --replicas 64 --workers "$workers" --repin \
      --window 1400 --calibration 8400 --settle 2800 --output "$out/alternate"
    run tree_importance --nodes 25 --epsilon .15 .20 .30 .40 .60 \
      --seed 8745339 57321919 22804111 18394724 --output "$out/tree25"
    run tree_importance --nodes 41 --epsilon .30 .40 .60 \
      --seed 34087613 35170661 --output "$out/tree41"
    run check_mesh_reference --warm "$out/warm25" "$out/warm41" \
      --envelope "$out/tree25" "$out/tree41" \
      --alternate "$out/alternate" --baseline "$out/mesh25" \
      --output "$out/warm_validation.json"
    ;;
  noise)
    run run_graphs --nodes 25 --seed 8745339 --epsilon .05 .08 .12 .15 .22 \
      --disorder .12 --draws 35000 --replicas 42 --workers "$workers" \
      --observable-stride 70 --output "$out/noise"
    run analyze_mesh --input "$out/noise" --output "$out/noise_series.json"
    ;;
  stable)
    run run_cactus reference --samples 32768 --epsilon .15 --segments 160 \
      --refinement 640 --seed 812281987 --output "$out/cactus_reference"
    for backbone in star path; do
      case "$backbone" in
        star) seed=481214205 ;;
        path) seed=945143707 ;;
      esac
      run run_cactus sampler --backbone "$backbone" --epsilon .15 \
        --seed "$seed" --draws 250000 --replicas 64 --workers "$workers" \
        --window 2000 --calibration 12000 --settle 4000 \
        --output "$out/cactus_$backbone"
    done
    run conditioned_stability "$out/cactus_star" "$out/cactus_path" \
      --reference "$out/cactus_reference/reference.json" \
      --output "$out/stable_counts.json"
    ;;
  *)
    printf 'Unknown Kuramoto case: %s\n' "$case_name" >&2
    exit 2
    ;;
esac
