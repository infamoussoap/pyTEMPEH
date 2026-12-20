"""Calibrate ensemble Student intervals against exact benchmark references."""

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import erf

from pyTEMPEH.bistable_reference import EQUILIBRIA
from pyTEMPEH.experiments import _hot_quad, count_ensemble, interval
from pyTEMPEH.models import bistable
from pyTEMPEH.periodic_chain import (RESIDUAL_RADIUS, coupled_hot_anchor,
                                     field, independent_hot_mass)
from pyTEMPEH.reference import finite_reference
from pyTEMPEH.sampler import (SamplerConfig, initial_ladder, random_starts,
                              sample)


DESIGNS = {"2d005": (2, .05, False), "2d010": (2, .10, False),
           "2d020": (2, .20, False), "2d010eq": (2, .10, True),
           "10d005": (10, .05, False)}


def counts(results, dimension, epsilon, anchor_rng):
    beta = float(results[0]["beta"][-1])
    if dimension == 2:
        hot = np.log(_hot_quad(epsilon, beta)[0])
        return [count_ensemble(r, epsilon, hot)["smoothed_count"]
                for r in results]

    base = independent_hot_mass(epsilon, beta, dimension)
    gaussian = erf(RESIDUAL_RADIUS/(np.sqrt(2)*epsilon))**dimension
    values = []
    for r in results:
        hot, _ = coupled_hot_anchor(anchor_rng, 20000, epsilon, beta, base,
                                    dimension)
        normalizer = count_ensemble(r, epsilon, hot)["smoothed_count"]
        in_cube = np.max(np.abs(field(r["positions"])), axis=-1)
        values.append(normalizer*np.mean(in_cube <= RESIDUAL_RADIUS)/gaussian)

    return values


def run_group(model, dimension, epsilon, equilibrium, seed, group_size):
    starts_seed, native_seed, anchor_seed = seed.spawn(3)
    rng = np.random.default_rng(starts_seed)
    replicas = 8 if dimension == 2 else 16
    if equilibrium:
        one = EQUILIBRIA[[0, 1, 3, 5, 8]]
        centers = np.tile(one, (group_size//5, 1))
        starts = np.repeat(centers[:, None], replicas, axis=1)
    else:
        starts = random_starts(model, (group_size, replicas), rng)

    config = SamplerConfig()
    config.seed = int(native_seed.generate_state(1, dtype=np.uint64)[0])
    config.epsilon = epsilon
    config.draws = 100000 if dimension == 2 else 40000
    config.workers = 1
    config.windows, config.window = 7, 600
    config.calibration, config.settle = 3600, 1200
    beta = initial_ladder(model, epsilon, replicas)

    cpu_start = process_time()
    results = sample(model, starts, beta, config)
    values = counts(results, dimension, epsilon,
                    np.random.default_rng(anchor_seed))
    return dict(counts=values, sampler_seed=config.seed,
                cpu_seconds=process_time()-cpu_start)


def summarize(values, truth, width):
    intervals = [interval(row[i:i+width]) for row in values
                 for i in range(0, len(row), width)]
    count = sum(bool(lo <= truth <= hi)
                for lo, hi in (r["interval_95"] for r in intervals))
    lengths = [np.diff(r["interval_95"])[0]/truth for r in intervals]
    errors = np.array([r["estimate"]/truth-1 for r in intervals])
    return dict(ensembles=width, trials=len(intervals), covered=count,
                relative_median_width=np.median(lengths),
                relative_bias=np.mean(errors),
                relative_rmse=np.sqrt(np.mean(errors**2)))


def experiment(case, destination, seed, groups):
    dimension, epsilon, equilibrium = DESIGNS[case]
    if dimension == 2:
        model = bistable()
        normalizer = finite_reference(epsilon)["normalizers"][1]
        truth = normalizer/(2*np.pi*epsilon**2)
    else:
        model = bistable(dimension=dimension)
        truth = 3**dimension

    destination.mkdir(parents=True, exist_ok=True)
    raw = destination/f"{case}.jsonl"
    lines = raw.read_text().splitlines() if raw.exists() else []
    seen = [json.loads(row) for row in lines]
    if len(seen) > groups or any(row["seed"] != seed for row in seen):
        raise ValueError("Archived groups do not match this configuration")

    family = [seed, list(DESIGNS).index(case)]
    seeds = np.random.SeedSequence(family).spawn(groups)
    with raw.open("a", buffering=1) as stream:
        for index in range(len(seen), groups):
            row = run_group(model, dimension, epsilon, equilibrium,
                            seeds[index], 20)
            row.update(seed=seed, index=index)
            print(json.dumps(row), file=stream)
            seen.append(row)
            if (index+1) % 5 == 0:
                print(f"{case}: {index+1}/{groups} groups", flush=True)

    values = [row["counts"] for row in seen]
    output = dict(case=case, truth=truth, seed=seed,
                  summaries=[summarize(values, truth, width)
                             for width in (5, 20)],
                  cpu_seconds=sum(row["cpu_seconds"] for row in seen))
    (destination/f"{case}.json").write_text(json.dumps(output, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=DESIGNS, required=True)
    parser.add_argument("--groups", type=int, default=50)
    parser.add_argument("--seed", type=int, default=651806429)
    args = parser.parse_args()
    for case in args.cases:
        experiment(case, args.output, args.seed, args.groups)


if __name__ == "__main__":
    main()
