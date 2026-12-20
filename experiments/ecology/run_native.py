"""Archive native ecological counting runs and finite-scale diagnostics."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp

from pyTEMPEH.equilibrium_counting import stepping_stones
from pyTEMPEH.experiments import _rates, count_ensemble, interval
from pyTEMPEH.models import ecology
from pyTEMPEH.sampler import (SamplerConfig, print_progress, random_starts,
                              sample)

from .coupled_modules import CoupledModules
from .reference_mixture import GaussianPairMixture, module_reference
from .storage import save_json


def robust_ladder(model, epsilon, replicas, rng, pilot, target,
                  reference=None):
    """Choose the first rung by base-to-first importance overlap."""
    starts = (random_starts(model, (pilot,), rng) if reference is None else
              reference.draw((pilot,), rng))
    energies = np.array([model.target_energy(y, epsilon) for y in starts])
    finite = np.isfinite(energies)
    if finite.sum() < 2:
        raise ValueError("The base pilot has fewer than two valid energies")
    shifted = energies[finite]-energies[finite].min()

    def overlap(log_beta):
        weights = -np.exp(log_beta)*shifted
        return np.exp(2*logsumexp(weights)-logsumexp(2*weights)-np.log(pilot))

    low, high = -700., np.log(.2)
    if overlap(low) < target:
        raise ValueError("The base pilot has too many invalid points")
    first = high if overlap(high) >= target else brentq(
        lambda log_beta: overlap(log_beta)-target, low, high)
    beta = np.r_[np.geomspace(1, np.exp(first), replicas-1), 0.]
    return beta, dict(finite_fraction=finite.mean(), first_kish=overlap(first),
                      quantile_energy=np.quantile(energies[finite],
                                                [.1, .5, .9, .99]))


def half_counts(result, log_anchor, residual_volume):
    reversed_beta = result["beta"][::-1]
    energies = result["energies"][:, ::-1]
    cut = len(energies)//2
    groups = (energies[:cut], energies[cut:])
    return [float(log_anchor+stepping_stones(reversed_beta, rows)[0].sum()
                  - residual_volume) for rows in groups]


def bridge_ratios(result, forward):
    """Check adjacent normalizers with a bidirectional bridge estimate."""
    energies = result["energies"][:, ::-1]
    differences = np.diff(result["beta"][::-1])
    ratios, overlap = [], []
    for j, difference in enumerate(differences):
        hot = -difference*energies[:, j]
        cold = -difference*energies[:, j+1]

        def bridge(value):
            left = logsumexp(-np.logaddexp(0., value-hot))
            right = logsumexp(-np.logaddexp(0., cold-value))
            return left-right

        center = forward[j]
        width = 1.
        value = None
        if np.isfinite(center):
            for _ in range(20):
                lower, upper = center-width, center+width
                if bridge(lower) >= 0 >= bridge(upper):
                    value = brentq(bridge, lower, upper)
                    break
                width *= 2

        ratios.append(value)
        overlap.append(None if value is None else 2*expit(hot-value).mean())

    return ratios, overlap


def coupled_marks(model, x, turnover, batch=120):
    """Classify each physical residual sample under paired rate patterns."""
    rates = model.rate_patterns(turnover)
    names = tuple(rates)
    mark = {name: [] for name in names}
    for lo in range(0, len(x), batch):
        chunk = model.mark(x[lo:lo+batch], rates)
        for name in names:
            mark[name].append(chunk[name])

    return {name: np.concatenate(mark[name]) for name in names}


def reweight(log_weights, mask):
    """Return the absolute weight mean and within-ensemble Kish fraction."""
    values = log_weights[mask]
    if not len(values):
        return 0., 0.
    total = logsumexp(values)
    fraction = np.exp(2*total-logsumexp(2*values)-np.log(len(mask)))
    return np.exp(total-np.log(len(mask))), fraction


def run(args):
    cpu_start = process_time()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    marker = output / "sampler.json"
    _, ladder, starts, native = np.random.SeedSequence(args.seed).spawn(4)
    instance = CoupledModules(args.modules, args.coupling, args.reciprocity,
                              args.graph_seed, args.layout, args.mean_total,
                              args.shared_edge_signs)
    powers, coefficients = instance.coefficients()
    model = ecology(powers, coefficients, residual="growth")
    d = model.dimension
    epsilon = args.epsilon
    if args.paired_reference is None:
        reference = module_reference(instance, epsilon, 0., args.spread,
                                     pressure_matched=args.anchor_profile
                                     == "pressure")
    else:
        with np.load(args.paired_reference) as stored:
            reference = GaussianPairMixture(stored["means"], stored["factors"],
                                            stored["weights"])
        if reference.modules != instance.m:
            raise ValueError("Pair reference and model dimensions differ")

    model = reference.bind(model)
    log_anchor = 0.
    log_residual = d*np.log(np.sqrt(2*np.pi)*epsilon)
    beta, pilot = robust_ladder(model, epsilon, args.replicas,
                               np.random.default_rng(ladder), args.pilot_draws,
                               args.first_kish, reference)
    rng = np.random.default_rng(starts)
    y0 = reference.draw((5, len(beta)), rng)
    cfg = SamplerConfig()
    cfg.seed = int(native.generate_state(1)[0])
    cfg.workers, cfg.draws, cfg.epsilon = args.workers, args.draws, epsilon
    cfg.windows, cfg.window = args.windows, args.window
    cfg.calibration, cfg.settle = args.calibration, args.settle
    if args.anchor_jump_interval:
        cfg.anchor_jump_interval = args.anchor_jump_interval
    if args.metric_block:
        cfg.metric_block = args.metric_block
    start, cpu_sampler_start = perf_counter(), process_time()
    results = sample(model, y0, beta, cfg, progress=print_progress,
                     interval=20)
    elapsed = perf_counter()-start
    cpu_sampler_elapsed = process_time()-cpu_sampler_start
    arrays = dict(powers=powers, coefficients=coefficients, starts=y0,
                  initial_beta=beta, adjacency=instance.A,
                  contrast_interactions=instance.W, total_targets=instance.s0,
                  growth_asymmetry=instance.h, anchor_means=reference.means,
                  anchor_factors=reference.factors,
                  anchor_weights=reference.weights)
    rates = instance.rate_patterns(args.turnover)
    arrays.update({f"turnover_{name}": speed for name, speed in rates.items()})
    summaries = []
    for i, result in enumerate(results):
        row = count_ensemble(result, epsilon, log_anchor)
        half = half_counts(result, log_anchor, log_residual)
        ratios, overlap = bridge_ratios(result, row["log_stone_ratios"])
        bridge_count = (log_anchor+sum(ratios)-log_residual
                        if None not in ratios else None)
        row.update(beta=result["beta"], step=result["step"],
                   counts=result["counts"], seconds=result["seconds"],
                   half_log_count=half, bridge_ratios=ratios,
                   bridge_overlap=overlap,
                   bridge_log_count=bridge_count)
        z = result["positions"][::args.stride]
        arrays[f"z_{i}"] = z
        energies = result["energies"][::args.stride]
        arrays[f"cold_energy_{i}"] = energies[:, 0]
        arrays[f"rung_energies_{i}"] = energies
        row["minimum_z0"] = (1-z.sum(axis=1)).min()
        log_weights = np.zeros(len(z))
        x = z/(1-z.sum(axis=1, keepdims=True))
        s = x[:, ::2]+x[:, 1::2]
        contrast = x[:, ::2]-x[:, 1::2]
        marks = coupled_marks(instance, x, args.turnover)
        index = marks["uniform"]
        arrays[f"central_{i}"] = (abs(contrast) < 1/np.sqrt(3)).sum(axis=1)
        for name, marked in marks.items():
            arrays[f"index_{name}_{i}"] = marked
            mass, kish = reweight(log_weights, marked == 0)
            row[f"stable_count_{name}"] = mass*row["smoothed_count"]
            row[f"stable_kish_{name}"] = kish

        arrays[f"total_{i}"] = s
        arrays[f"contrast_{i}"] = contrast
        arrays[f"index_{i}"] = index
        mass, kish = reweight(log_weights, index == 0)
        row["direct_stable_count"] = mass*row["smoothed_count"]
        row["direct_stable_kish"] = kish
        row["direct_stable_hits"] = int(np.sum(index == 0))
        row["unclassified"] = int(np.sum(index < 0))
        row["checked"] = len(index)
        summaries.append(row)

    keys = ("smoothed_count", "direct_stable_count", "stable_count_uniform",
            "stable_count_within", "stable_count_across")
    combined = {k: interval([r[k] for r in summaries]) for k in keys
                if k in summaries[0]}
    with (output/"observables.npz").open("xb") as out:
        np.savez_compressed(out, **arrays)
    save_json(marker, dict(config=vars(args), dimension=d, elapsed=elapsed,
                            total_wall_seconds=perf_counter()-start,
                            total_cpu_seconds=process_time()-cpu_start,
                            sampler_cpu_seconds=cpu_sampler_elapsed,
                            native_seed=cfg.seed, pilot=pilot, exact=None,
                           **combined, **_rates(results), ensembles=summaries))
    print(combined, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epsilon", type=float, default=.04)
    parser.add_argument("--replicas", type=int, default=40)
    parser.add_argument("--seed", type=int, default=81230719)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--draws", type=int, default=40000)
    parser.add_argument("--windows", type=int, default=7)
    parser.add_argument("--window", type=int, default=1000)
    parser.add_argument("--calibration", type=int, default=6000)
    parser.add_argument("--settle", type=int, default=2000)
    parser.add_argument("--pilot-draws", type=int, default=1024)
    parser.add_argument("--first-kish", type=float, default=.72)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--modules", type=int, default=8)
    parser.add_argument("--layout", default="ring",
                        choices=("ring", "assortative", "disassortative",
                                 "local3", "mixed3"))
    parser.add_argument("--coupling", type=float, default=.4)
    parser.add_argument("--turnover", type=float, default=1.5)
    parser.add_argument("--reciprocity", default="circulating",
                        choices=("reciprocal", "circulating"))
    parser.add_argument("--graph-seed", type=int, default=83120719)
    parser.add_argument("--shared-edge-signs", action="store_true")
    parser.add_argument("--mean-total", type=float, default=1.10)
    parser.add_argument("--paired-reference", type=Path)
    parser.add_argument("--anchor-profile", default="legacy",
                        choices=("legacy", "pressure"))
    parser.add_argument("--anchor-jump-interval", type=int, default=0)
    parser.add_argument("--metric-block", type=int, default=0)
    parser.add_argument("--spread", type=float, default=1.0)
    parser.set_defaults(family="coupled", residual="growth", anchor="paired",
                        correlation=0., penalty=0., contrast_penalty=0.)
    args = parser.parse_args()
    if args.replicas < 3 or args.epsilon <= 0 or args.draws < 4:
        parser.error("Use positive epsilon, at least 3 replicas and 4 draws")
    if min(args.stride, args.workers) < 1 or args.modules < 2:
        parser.error("Use positive stride and workers and at least two modules")
    if min(args.anchor_jump_interval, args.metric_block) < 0:
        parser.error("Jump interval and metric block must be nonnegative")
    if args.layout != "ring" and args.modules % 4:
        parser.error("Degree-matched layouts need a multiple of four modules")
    run(args)


if __name__ == "__main__":
    main()
