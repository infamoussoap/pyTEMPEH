"""Aggregate matched graph runs with graph-level and sampler uncertainty."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from .run_cactus import write_json


def mean_mcse(samples):
    samples = np.asarray(samples, dtype=float)
    return samples.mean(), samples.std(ddof=1)/np.sqrt(len(samples))


def split_sampling(path, ensembles):
    """Compare stone sums and cold observables across the two stored halves."""
    changes, index_changes = [], []
    with np.load(path) as raw:
        cycle_lengths = np.abs(raw["cycle_basis"]).sum(axis=1).astype(int)
        winding_ok = np.zeros(len(cycle_lengths), dtype=float)
        for i in range(ensembles):
            sums = raw[f"stone_sums_{i}"]
            lengths = raw[f"stone_lengths_{i}"]
            split = len(lengths)//2
            if split:
                early = logsumexp(sums[:split], 0) - np.log(
                    lengths[:split].sum())
                late = logsumexp(sums[split:], 0) - np.log(
                    lengths[split:].sum())
                changes.append((late-early).sum())
            index = raw[f"index_{i}"]
            split = len(index)//2
            if split:
                index_changes.append(index[split:].mean()-index[:split].mean())
            winding_ok += (raw[f"winding_{i}"] != 0).mean(axis=0)/ensembles

    by_length = {}
    for k in np.unique(cycle_lengths):
        selected = cycle_lengths == k
        by_length[int(k)] = dict(cycles=selected.sum(),
                                 nonzero=winding_ok[selected].mean())
    return dict(half_log_count_change=changes,
                half_mean_index_change=index_changes,
                fundamental_winding_by_cycle_length=by_length)


def per_graph(result, path):
    ensembles = result["ensembles"]
    total, mcse = mean_mcse([row["smoothed_count"] for row in ensembles])
    thermodynamic = np.mean([row["count_thermo"] for row in ensembles])
    histogram = np.asarray([row["stability_histogram"] for row in ensembles])
    probability = histogram/histogram.sum(axis=1, keepdims=True)
    index = probability @ np.arange(histogram.shape[1])
    stable_hits = sum(row["stable_seen"] for row in ensembles)
    diagnostic_draws = sum(row["diagnostic_draws"] for row in ensembles)
    counts = [row["counts"] for row in ensembles]
    accepted = sum(row["accepted"][0] for row in counts)
    proposed = sum(row["proposed"][0] for row in counts)
    swaps = np.sum([row["swaps_accepted"] for row in counts], axis=0)
    swap_attempts = np.sum([row["swaps_proposed"] for row in counts], axis=0)
    swap_rates = swaps/swap_attempts

    score_keys = {"scale_score": "scale_score",
                  "frequency_score": "radial_frequency_score"}
    scores = {name: np.mean([row[key] for row in ensembles])
              for name, key in score_keys.items() if key in ensembles[0]}

    return dict(total=total, relative_mcse=mcse/total,
                thermo_log_error=np.log(thermodynamic/total),
                coherence=np.mean([r["mean_coherence"] for r in ensembles]),
                zero_winding=np.mean([
                    r["zero_winding_fraction"] for r in ensembles]),
                instability=index.mean(),
                index_distribution=probability.mean(0),
                stable_hits=stable_hits, diagnostic_draws=diagnostic_draws,
                triangles=result["triangles"],
                cold_acceptance=accepted/proposed,
                swap_rates=[min(swap_rates), np.median(swap_rates),
                            max(swap_rates)],
                round_trips=sum(row["round_trips"] for row in counts),
                minimum_stone_kish=min(r["min_stone_kish"] for r in ensembles),
                seconds=result["total_wall_seconds"], **scores,
                **split_sampling(path, len(ensembles)))


def pair(seed, lattice, regular):
    keywords = ("instability", "coherence", "zero_winding", "scale_score",
                "frequency_score", "triangles")
    contrast = {k: regular[k]-lattice[k] for k in keywords
                if k in regular and k in lattice}
    contrast["log_count"] = np.log(regular["total"]/lattice["total"])
    log_ratio_mcse = np.hypot(regular["relative_mcse"],
                              lattice["relative_mcse"])
    return dict(seed=seed, lattice=lattice, regular=regular, contrast=contrast,
                log_ratio_mcse=log_ratio_mcse)


def bootstrap_mean(values, samples):
    values = np.asarray(values)
    return dict(mean=values.mean(), interval_95=np.quantile(
        values[samples].mean(axis=1), [0.025, 0.975]))


def group(pairs, rng):
    n = len(pairs)
    boot = rng.integers(n, size=(16000, n))
    keys = set.intersection(*(set(row["contrast"]) for row in pairs))
    means = {key: bootstrap_mean([row["contrast"][key] for row in pairs], boot)
             for key in sorted(keys)}
    ratio = means["log_count"]
    return dict(pairs=pairs, n_pairs=n, contrasts=means,
                geometric_count_ratio=dict(
                    mean=np.exp(ratio["mean"]),
                    interval_95=np.exp(ratio["interval_95"])),
                positive_pairs=sum(row["contrast"]["log_count"] > 0
                                   for row in pairs),
                conditional_log_ratio_mcse=np.sqrt(sum(
                    row["log_ratio_mcse"]**2 for row in pairs))/n)


def collect(paths):
    results = defaultdict(dict)
    for directory in paths:
        for path in sorted(directory.glob("*/sampler.json")):
            seed = int(path.parent.name.split("_", 1)[0])
            result = json.loads(path.read_text())
            key = result["nodes"], result["config"]["epsilon"], seed
            results[key][result["model"]] = per_graph(
                result, path.with_name("observables.npz"))

    pairs = defaultdict(list)
    for (nodes, epsilon, seed), graphs in sorted(results.items()):
        if set(graphs) == {"lattice", "regular"}:
            pairs[nodes, epsilon].append(pair(seed, **graphs))
    return pairs


def scale_checks(pairs):
    """Compare count differences to a two-endpoint score quadrature."""
    by_pair = defaultdict(list)
    for (nodes, epsilon), rows in sorted(pairs.items()):
        for row in rows:
            by_pair[nodes, row["seed"]].append((epsilon, row))

    checks = []
    for (nodes, seed), rows in sorted(by_pair.items()):
        for (low, first), (high, second) in zip(rows, rows[1:]):
            a, b = first["contrast"], second["contrast"]
            if "scale_score" not in a or "scale_score" not in b:
                continue

            log_interval = np.log(high/low)
            checks.append(dict(
                nodes=nodes, seed=seed, interval=(low, high),
                log_ratio_change=b["log_count"]-a["log_count"],
                two_point_score_integral=(a["scale_score"]+b["scale_score"])
                * log_interval/2))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = collect(args.input)
    rng = np.random.default_rng(7303371)
    groups = [dict(nodes=nodes, epsilon=epsilon, **group(rows, rng))
              for (nodes, epsilon), rows in sorted(pairs.items())]
    write_json(args.output, dict(groups=groups, checks=scale_checks(pairs)))
    for row in groups:
        print(row["nodes"], row["epsilon"], row["n_pairs"],
              row["geometric_count_ratio"], row["positive_pairs"])


if __name__ == "__main__":
    main()
