"""Native periodic-chain scaling, stability, and rung experiments."""

import argparse
import json
from math import comb
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import erf, logsumexp

from pyTEMPEH.equilibrium_counting import stepping_stones
from pyTEMPEH.cli import _json_default
from pyTEMPEH.experiments import _rates, interval
from pyTEMPEH.models import bistable
from pyTEMPEH.periodic_chain import (
    RESIDUAL_RADIUS, field, independent_hot_mass, independent_log_density,
    jacobian, sample_independent_hot,
)
from pyTEMPEH.sampler import (SamplerConfig, initial_ladder, print_progress,
                              random_starts, sample)


def write(path, obj):
    """Write a checkpoint by replacing it only after serialization."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, default=_json_default, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def indices(x):
    """Classify only the positions in the certified residual cube."""
    valid = np.max(np.abs(field(x)), axis=-1) <= RESIDUAL_RADIUS
    local = np.abs(x[valid])
    in_box = (local <= .5) | ((local >= .6) & (local <= 1.15))
    if not in_box.all():
        raise ValueError("A certified draw is outside the branch boxes")

    result = np.full(valid.shape, 255, dtype=np.uint8)
    result[valid] = np.sum(local <= .5, axis=-1)
    return result


def native_config(args, rng):
    config = SamplerConfig()
    for key in ("draws", "workers", "epsilon", "metric_block", "save_stride"):
        setattr(config, key, getattr(args, key))
    config.windows = 7
    config.window = 600
    config.seed = int(rng.integers(0, 2**63, dtype=np.int64))
    config.save_rung_positions = args.kind == "rungs"
    return config


def bridge(model, rng, size, epsilon, beta):
    dimension = model.dimension
    log_base = independent_hot_mass(epsilon, beta, dimension)
    x = sample_independent_hot(rng, size, epsilon, beta, dimension)
    energy, _, log_det, _ = model.evaluate_batch(x, epsilon)
    independent = independent_log_density(x, epsilon, beta).sum(axis=1)
    log_weights = beta*(log_det-energy) - independent
    total = logsumexp(log_weights)
    log_n = np.log(size)
    fraction = np.exp(min(0, 2*total-logsumexp(2*log_weights)-log_n))
    return log_base+total-log_n, fraction


def count(result, model, args, rng, sweeps=None, hot=None):
    beta = result["beta"][::-1]
    retained = slice(None) if sweeps is None else slice(
        (sweeps-1)//args.save_stride+1)
    energies = result["energies"][retained, ::-1]
    ratios, overlaps = stepping_stones(beta, energies)
    if hot is None:
        hot = bridge(model, rng, args.anchor_draws, args.epsilon, beta[0])

    anchor, anchor_kish = hot
    marked = indices(result["positions"][retained])
    valid = marked != 255
    hist = np.bincount(marked[valid], minlength=model.dimension+1)
    if not np.any(valid):
        raise ValueError("No certified visits in the cold chain")

    d = model.dimension
    log_ref = d*np.log(3*np.sqrt(2*np.pi)*args.epsilon)
    log_count_ratio = anchor + ratios.sum() - log_ref
    gaussian_cube = erf(RESIDUAL_RADIUS/(np.sqrt(2)*args.epsilon))**d
    log_corrected = log_count_ratio + np.log(valid.mean()/gaussian_cube)
    midpoint = len(energies)//2
    halves = [stepping_stones(beta, values)[0].sum()
              for values in (energies[:midpoint], energies[midpoint:])]
    return dict(log_smoothed_ratio=log_count_ratio,
                log_certified_ratio=log_corrected, anchor_kish=anchor_kish,
                min_stone_kish=overlaps.min(), stone_kish=overlaps,
                log_stone_ratios=ratios, log_half_gap=halves[1]-halves[0],
                gaussian_cube=gaussian_cube, index_hist=hist,
                certified_fraction=valid.mean())


def combine_checkpoints(checkpoints, fits):
    rows = []
    for sweeps in checkpoints:
        estimates = np.exp([row[sweeps]["log_certified_ratio"] for row in fits])
        half = np.exp([row[sweeps//2]["log_certified_ratio"] for row in fits])
        estimate = interval(estimates)
        mean = estimate["estimate"]
        low, high = estimate["interval_95"]
        rows.append(dict(sweeps=sweeps, half_sweeps=sweeps//2,
                         certified_ratio=estimate, ensemble_ratios=estimates,
                         half_budget_ratio=half.mean(),
                         relative_change=abs(mean-half.mean())/mean,
                         relative_interval_width=(high-low)/mean))

    return rows


def run_scale(args):
    rng = np.random.default_rng(args.seed)
    model = bistable(args.dimension)
    config = native_config(args, rng)
    beta = initial_ladder(model, args.epsilon, args.rungs)
    starts = random_starts(model, (args.ensembles, len(beta)), rng)
    begin, cpu = perf_counter(), process_time()
    runs = sample(model, starts, beta, config, progress=print_progress,
                  interval=15)
    wall, sampler_cpu = perf_counter()-begin, process_time()-cpu

    checkpoints = sorted(set(args.checkpoints or []))
    prefixes = sorted(set(checkpoints) | {n//2 for n in checkpoints})
    rows, fits = [], []
    for result in runs:
        hot = bridge(model, rng, args.anchor_draws, args.epsilon,
                     result["beta"][-1])
        prefix = {n: count(result, model, args, rng, n, hot) for n in prefixes}
        fits.append(prefix)
        row = prefix.get(args.draws)
        if row is None:
            row = count(result, model, args, rng, hot=hot)

        rows.append(dict(**row, beta=result["beta"], step=result["step"],
                         seconds=result["seconds"], counts=result["counts"]))

    reference = 3**args.dimension
    ratios = np.exp([row["log_certified_ratio"] for row in rows])
    smooth = np.exp([row["log_smoothed_ratio"] for row in rows])
    summary = dict(config=vars(args), sampler_seed=config.seed,
                   sampler_wall_seconds=wall, sampler_cpu_seconds=sampler_cpu,
                   reference_count=reference, certified_ratio=interval(ratios),
                   smoothed_ratio=interval(smooth), ensembles=rows,
                   **_rates(runs))
    if checkpoints:
        summary["checkpoints"] = combine_checkpoints(checkpoints, fits)

    summary["total_cpu_seconds"] = process_time()-cpu
    return summary


def stable_summary(rows, budgets):
    result = []
    for i, budget in enumerate(budgets):
        rates = [row["prefixes"][i]["fraction"] for row in rows]
        stable = sum(row["prefixes"][i]["stable"] for row in rows)
        n = sum(row["prefixes"][i]["certified"] for row in rows)
        result.append(dict(sweeps=budget, stable=stable, certified=n,
                           fraction=interval(rates)))

    return result


def run_stable(args):
    rng = np.random.default_rng(args.seed)
    model = bistable(args.dimension)
    beta = initial_ladder(model, args.epsilon, args.rungs)
    payload = dict(config=vars(args), exact_fraction=(2/3)**args.dimension,
                   ensembles=[])
    budgets = sorted(set([min(n, args.draws)
                          for n in (160_000, 1_600_000, args.draws)]))
    for i in range(args.ensembles):
        config = native_config(args, rng)
        starts = random_starts(model, (1, len(beta)), rng)
        wall, cpu = perf_counter(), process_time()
        print(f"Stable ensemble {i+1}/{args.ensembles}", flush=True)
        result, = sample(model, starts, beta, config, progress=print_progress,
                         interval=20)

        marked = indices(result["positions"])
        prefixes = []
        for n in budgets:
            subset = marked[:(n-1)//args.save_stride+1]
            stable = np.count_nonzero(subset == 0)
            certified = np.count_nonzero(subset != 255)
            prefixes.append(dict(stable=stable, certified=certified,
                                 fraction=stable/certified))

        packed = dict(indices=marked,
                      beta=result["beta"], steps=result["step"], starts=starts)
        np.savez_compressed(args.output/f"stable_{i:02}.npz", **packed)

        row = dict(sampler_seed=config.seed, beta=result["beta"],
                   step=result["step"], sampling_seconds=result["seconds"],
                   process_seconds=process_time()-cpu,
                   wall_seconds=perf_counter()-wall,
                   counts=result["counts"], prefixes=prefixes)
        payload["ensembles"].append(row)
        payload["prefix_summary"] = stable_summary(payload["ensembles"],
                                                   budgets)
        write(args.output/"summary.json", payload)

    return payload


def sample_nominal(d, seed, sample_size):
    """Sample nominal determinants separately within each index stratum."""
    from .determinants import nominal_logdet

    rng = np.random.default_rng(seed)
    reference = np.array([comb(d, i)*2**(d-i) for i in range(d+1)])/float(3**d)
    log_det = np.empty((d+1, sample_size))
    for i in range(d+1):
        center = rng.random((sample_size, d)).argsort(axis=1)[:, :i]
        branches = 2*rng.integers(2, size=(sample_size, d))
        branches[np.arange(sample_size)[:, None], center] = 1
        log_det[i] = nominal_logdet(branches)

    return log_det, np.log(reference)


def nominal_prediction(beta, log_det, log_reference):
    """Evaluate small-noise determinant weighting by the nominal index."""
    log_weight = ((beta[:, None, None]-1)*log_det
                  + log_reference[None, :, None])
    index_marginal = logsumexp(log_weight, axis=-1)
    return np.exp(index_marginal-logsumexp(index_marginal, axis=-1,
                                          keepdims=True))


def rung_diagnostics(positions, d):
    """Distinguish the cube index from instantaneous Jacobian inertia."""
    cube = indices(positions)
    instantaneous = np.empty(cube.shape, dtype=np.uint8)
    for k in range(positions.shape[1]):
        values = np.linalg.eigvalsh(jacobian(positions[:, k]))
        instantaneous[:, k] = np.count_nonzero(values > 0, axis=1)

    def hist(labels, valid):
        return np.stack([np.bincount(col[keep], minlength=d+1)
                         for col, keep in zip(labels.T, valid.T)])

    return dict(cube_index=cube, instantaneous_index=instantaneous,
                cube_hist=hist(cube, cube != 255),
                instantaneous_hist=hist(instantaneous, instantaneous != 255))


def run_rungs(args):
    rng = np.random.default_rng(args.seed)
    model = bistable(args.dimension)
    beta = initial_ladder(model, args.epsilon, args.rungs)
    log_det, log_reference = sample_nominal(args.dimension, 650323, 512)
    anchor_rng = np.random.default_rng(args.seed + 193820)
    payload = dict(config=vars(args), ensembles=[])
    for i in range(args.ensembles):
        config = native_config(args, rng)
        starts = random_starts(model, (1, len(beta)), rng)
        print(f"Rung ensemble {i+1}/{args.ensembles}", flush=True)
        cpu, wall = process_time(), perf_counter()
        result, = sample(model, starts, beta, config)
        timed = perf_counter()-wall
        positions = result["rung_positions"][::args.analysis_stride]
        diagnostic = rung_diagnostics(positions, args.dimension)
        prediction = nominal_prediction(result["beta"], log_det, log_reference)
        estimate = count(result, model, args, anchor_rng)
        np.savez_compressed(args.output/f"rungs_{i:02}.npz",
                            beta=result["beta"], prediction=prediction,
                            starts=starts, **diagnostic)

        row = dict(**estimate, sampler_seed=config.seed, beta=result["beta"],
                   sampling_seconds=result["seconds"],
                   process_seconds=process_time()-cpu,
                   wall_seconds=perf_counter()-wall,
                   sampler_wall_seconds=timed,
                   counts=result["counts"], prediction=prediction,
                   cube_hist=diagnostic["cube_hist"],
                   instantaneous_hist=diagnostic["instantaneous_hist"])
        payload["ensembles"].append(row)
        ratios = [np.exp(r["log_certified_ratio"])
                  for r in payload["ensembles"]]
        payload["certified_ratio"] = interval(ratios)
        write(args.output/"summary.json", payload)

    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("scale", "stable", "rungs"))
    parser.add_argument("--dimension", type=int, required=True)
    parser.add_argument("--draws", type=int, required=True)
    parser.add_argument("--rungs", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ensembles", type=int, default=5)
    parser.add_argument("--epsilon", type=float, default=.05)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--save-stride", type=int, default=1)
    parser.add_argument("--analysis-stride", type=int, default=17)
    parser.add_argument("--metric-block", type=int, default=0)
    parser.add_argument("--anchor-draws", type=int, default=20000)
    parser.add_argument("--checkpoints", type=int, nargs="+")
    args = parser.parse_args()
    if not 3 <= args.dimension <= 254:
        parser.error("The byte-encoded index recorder supports 3 <= d <= 254")
    if min(args.save_stride, args.analysis_stride) < 1:
        parser.error("Recording and analysis strides must be positive")
    if args.draws <= args.save_stride:
        parser.error("Use at least two retained states")
    if args.checkpoints and (args.kind != "scale" or args.ensembles < 2
                             or min(args.checkpoints)//2 <= args.save_stride
                             or max(args.checkpoints) > args.draws):
        parser.error("Checkpoints require a scale run, two ensembles and at "
                     "least two retained states at each half budget")

    args.output.mkdir(parents=True)
    run = {"scale": run_scale, "stable": run_stable, "rungs": run_rungs}
    summary = run[args.kind](args)
    write(args.output/"summary.json", summary)


if __name__ == "__main__":
    main()
