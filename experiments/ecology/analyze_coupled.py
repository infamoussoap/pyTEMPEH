"""Summarize equilibrium marks and convergence for archived coupled runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from pyTEMPEH.experiments import _ess, interval

from .storage import save_json


PATTERNS = ("uniform", "within", "across")


def ensemble_marks(index, correction, count, low):
    n = len(index)
    total = logsumexp(correction)
    probability = np.exp(correction-total)
    count *= np.exp(total-np.log(n))
    regular, stable = index >= 0, index == 0
    low_index = regular & (index <= low)
    index_mass = np.bincount(index[regular], weights=probability[regular])
    fraction = probability[stable].sum()
    stable_weights = correction[stable]
    if len(stable_weights):
        stable_ess = np.exp(2*logsumexp(stable_weights)
                            - logsumexp(2*stable_weights))
    else:
        stable_ess = 0.

    mean_index = None
    if index_mass.sum() > 0:
        mean_index = index_mass @ np.arange(len(index_mass))/index_mass.sum()

    return dict(count=count, mean_index=mean_index,
                unclassified=probability[~regular].sum(),
                low_index_fraction=probability[low_index].sum(),
                stable_fraction=fraction, stable_count=fraction*count,
                stable_weight_ess=stable_ess, stable_hits=stable.sum(),
                index_probabilities=index_mass)


def summarize_index(samples, rows, name, low, penalty):
    marked, series = [], []
    for e, row in enumerate(rows):
        index = samples[f"index_{name}_{e}"]
        correction = (penalty*samples[f"central_{e}"] if penalty
                      else np.zeros(len(index)))
        marked.append(ensemble_marks(index, correction,
                                     row["smoothed_count"], low))
        series.append(index)

    indices = np.stack(series)
    keys = ("count", "mean_index", "stable_fraction", "stable_count",
            "low_index_fraction", "unclassified")
    reduced = {}
    for key in keys:
        values = [r[key] for r in marked if r[key] is not None]
        reduced[key] = interval(values) if values else None

    minimum = min(r["stable_weight_ess"] for r in marked)
    return dict(by_ensemble=marked, summary=reduced, low_index_limit=low,
                raw_index_ess=_ess(indices), raw_stable_ess=_ess(indices == 0),
                min_stable_weight_ess=minimum)


def block_fractions(correction, affected, blocks):
    fractions = []
    for part, marks in zip(np.array_split(correction, blocks),
                           np.array_split(affected, blocks)):
        mass = (None if not len(part) else
                np.exp(logsumexp(part[marks])-logsumexp(part)))
        fractions.append(mass)

    return fractions


def analyze(path):
    archive = json.loads((path/"sampler.json").read_text())
    config = archive["config"]
    if config["family"] != "coupled":
        raise ValueError("Coupled-network archives only")

    low = config["modules"]//4
    penalty = config["contrast_penalty"]
    rows = archive["ensembles"]
    halves, bridges = [], []
    for row in rows:
        first, second = row["half_log_count"]
        halves.append(second-first)
        bridge = row.get("bridge_log_count")
        bridges.append(None if bridge is None
                       else bridge-np.log(row["smoothed_count"]))

    elapsed = archive.get("total_wall_seconds", archive["elapsed"])
    output = dict(label=path.name, config=config, n_rows=len(rows),
                  elapsed=elapsed, rounds=archive["round_trips"],
                  acceptance=archive["cold_acceptance"],
                  swap=np.quantile(archive["swap_acceptance"], [0, .5, 1]),
                  min_stone_kish=min(r["min_stone_kish"] for r in rows),
                  log_half_ratio=halves, bridge_log_ratio=bridges,
                  tilted_count=archive["smoothed_count"])
    with np.load(path/"observables.npz") as samples:
        output["indexed"] = {
            name: summarize_index(samples, rows, name, low, penalty)
            for name in PATTERNS}
        changes, counts, directions, indicators = [], [], [], []
        unresolved = []
        central_histograms, contrast_energy = [], []
        affected_histograms, affected_rarity, affected_signs = [], [], []
        split_change, quarter_change = [], []
        affected_steps, change_hits = [], []
        parity = 0
        for e in range(len(rows)):
            within = samples[f"index_within_{e}"]
            across = samples[f"index_across_{e}"]
            correction = (penalty*samples[f"central_{e}"] if penalty
                          else np.zeros(len(within)))
            log_total = logsumexp(correction)
            weights = np.exp(correction-log_total)
            central = samples[f"central_{e}"]
            histogram = np.bincount(central, weights=weights,
                                    minlength=config["modules"]+1)
            central_histograms.append(histogram)
            contrast = samples[f"contrast_{e}"]
            contrast_energy.append(weights @ np.mean(contrast**2, axis=1))
            valid = (within >= 0) & (across >= 0)
            unresolved.append(weights[~valid].sum())
            delta = within-across
            affected = valid & (delta != 0)
            fraction = weights[affected].sum()
            change_hits.append(affected.sum())
            step_histogram = np.bincount(abs(delta[affected]),
                                         weights=weights[affected],
                                         minlength=2*config["modules"]+1)
            affected_steps.append(step_histogram)
            split_change.append(block_fractions(correction, affected, 2))
            quarter_change.append(block_fractions(correction, affected, 4))
            affected_histograms.append(np.bincount(
                central[affected], weights=weights[affected],
                minlength=config["modules"]+1))
            affected_signs.append([weights[valid & (delta > 0)].sum(),
                                   weights[valid & (delta < 0)].sum()])
            if fraction > 0:
                total = samples[f"total_{e}"]
                minimum = np.min((total-abs(contrast))/2, axis=1)
                relative = weights[affected]/fraction
                affected_rarity.append([relative @ minimum[affected],
                                        weights @ minimum])
            else:
                affected_rarity.append(None)

            normalizer = rows[e]["smoothed_count"]*np.exp(
                log_total-np.log(len(within)))
            changes.append(fraction)
            counts.append(normalizer*fraction)
            directions.append(weights[valid] @ delta[valid])
            indicators.append(affected)
            parity += np.count_nonzero(delta[valid] % 2)

    output["within_across_index_change"] = interval(changes)
    output["within_across_index_change_count"] = interval(counts)
    output["index_change_fraction_by_ensemble"] = changes
    output["index_change_count_by_ensemble"] = counts
    output["within_minus_across_mean_index"] = interval(directions)
    output["within_across_odd_differences"] = parity
    output["raw_change_indicator_ess"] = _ess(np.stack(indicators))
    output["central_histograms"] = central_histograms
    output["index_change_by_central_count"] = affected_histograms
    output["index_change_by_direction"] = affected_signs
    output["index_change_by_magnitude"] = affected_steps
    output["index_change_hits_by_ensemble"] = change_hits
    output["index_change_by_half"] = split_change
    output["index_change_by_quarter"] = quarter_change
    output["index_change_unresolved_fraction"] = interval(unresolved)
    output["affected_vs_full_minimum_abundance"] = affected_rarity
    output["mean_squared_contrast"] = interval(contrast_energy)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    output = [analyze(path) for path in args.runs]
    save_json(args.output, dict(results=output))


if __name__ == "__main__":
    main()
