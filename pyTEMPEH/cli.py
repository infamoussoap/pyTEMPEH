"""Run the native equilibrium experiments from Python or the command line."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from .bistable_reference import EQUILIBRIA
from .experiments import (bistable_summary, ecology_summary, kuramoto_summary,
                          periodic_summary)
from .models import (bistable, ecology, kostlan_polynomials, kuramoto,
                     network_instance, separable_polynomials)
from .sampler import (DEFAULT_ENSEMBLES, SamplerConfig, default_workers,
                      initial_ladder, print_progress, random_starts, sample)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _model_and_analysis(args, rng):
    if args.command == "bistable":
        return bistable(), bistable_summary, {}

    if args.command == "periodic":
        model = bistable(dimension=args.dimension)

        def analyze(results, epsilon):
            return periodic_summary(results, epsilon, rng, args.anchor_draws)

        return model, analyze, {}

    if args.command == "kuramoto":
        frequencies, edges, weights = network_instance(
            args.nodes, args.topology, args.coupling, rng, degree=args.degree,
            rewire=args.rewire, disorder=args.disorder,
            extra_edges=args.extra_edges)
        model = kuramoto(frequencies, edges, weights,
                         orthonormal=args.orthonormal)

        def analyze(results, epsilon):
            return kuramoto_summary(results, epsilon, model, frequencies,
                                    edges, weights, args.polish_stride,
                                    orthonormal=args.orthonormal, rng=rng)

        return model, analyze, dict(frequencies=frequencies, edges=edges,
                                    weights=weights)

    if args.family == "kostlan":
        exponents, coefficients = kostlan_polynomials(
            args.species, args.degree, rng)
    else:
        exponents, coefficients = separable_polynomials(
            args.species, args.degree)
    model = ecology(exponents, coefficients)

    def analyze(results, epsilon):
        return ecology_summary(results, epsilon, model, args.degree,
                               args.family, args.polish_stride)

    return model, analyze, dict(exponents=exponents, coefficients=coefficients)


def _run(args, seed):
    rng = np.random.default_rng(seed)
    model, analyze, parameters = _model_and_analysis(args, rng)
    config = SamplerConfig()
    settings = ("epsilon", "draws", "swap_interval", "windows", "window",
                "calibration", "settle", "momentum_retention")
    for key in settings:
        setattr(config, key, getattr(args, key))
    config.seed = int(rng.integers(0, 2**63, dtype=np.int64))
    beta = initial_ladder(model, args.epsilon, args.replicas, seed=config.seed)
    starts = random_starts(model, (args.ensembles, args.replicas), rng)
    if getattr(args, "equilibrium_starts", False):
        starts = np.concatenate((starts, np.repeat(
            EQUILIBRIA[:, None], args.replicas, axis=1)))
    config.workers = args.workers or default_workers(len(starts))

    reporter = None if args.quiet else print_progress
    start = monotonic()
    results = sample(model, starts, beta, config, progress=reporter,
                     interval=args.progress_interval)
    elapsed = monotonic()-start

    if args.command == "bistable":
        summary = analyze(results, args.epsilon, sampling_wall_time=elapsed)
    else:
        summary = analyze(results, args.epsilon)
    for row, result in zip(summary["ensembles"], results):
        row.update(beta=result["beta"], step=result["step"],
                   factor=result["factor"], sampler_seconds=result["seconds"],
                   counts=result["counts"])
    summary.update(sampling_and_warmup_wall_seconds=elapsed,
                   worker_limit=config.workers, sampler_seed=config.seed,
                   config=vars(args), initial_beta=beta,
                   momentum_retention=config.momentum_retention,
                   target_acceptance=config.acceptance_target)
    return summary, results, parameters


def _save(directory, summary, results, parameters, keep_samples):
    directory.mkdir(parents=True, exist_ok=True)
    report = json.dumps(summary, default=_json_default, indent=2,
                        allow_nan=False)
    (directory / "summary.json").write_text(report + "\n")
    if parameters:
        np.savez_compressed(directory / "model.npz", **parameters)
    if keep_samples:
        # Save separate arrays so a writer need not stack an extra full copy.
        arrays = {f"{key}_{i}": result[key] for i, result in enumerate(results)
                  for key in ("positions", "energies", "beta")}
        np.savez_compressed(directory / "samples.npz", **arrays)


def _print_summary(summary):
    count = summary["smoothed_count"]["estimate"]
    line = f"Smoothed count {count:,.4g}"
    if summary.get("finite_reference") is not None:
        line += f" | finite-scale reference {summary['finite_reference']:.4g}"
    if summary["exact_count"] is not None:
        line += f" | exact roots {summary['exact_count']:,}"
    corrected = summary.get("certified_count")
    if corrected is not None:
        line += f" | certified count {corrected['estimate']:,.4g}"
    if "mode_mass_tv" in summary:
        line += f" | mode TV {summary['mode_mass_tv']:.3f}"
    print(line, flush=True)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--draws", type=int, default=20000)
    common.add_argument("--ensembles", type=int, default=DEFAULT_ENSEMBLES)
    common.add_argument("--replicas", type=int)
    common.add_argument("--workers", type=int)
    common.add_argument("--seed", type=int, default=4159)
    common.add_argument("--epsilon", type=float)
    common.add_argument("--swap-interval", type=int, default=10)
    common.add_argument("--windows", type=int, default=8)
    common.add_argument("--window", type=int, default=600)
    common.add_argument("--calibration", type=int, default=3600)
    common.add_argument("--settle", type=int, default=1200)
    common.add_argument("--momentum-retention", type=float,
                        default=np.exp(-1/6))
    common.add_argument("--output", type=Path)
    common.add_argument("--save-samples", action="store_true")
    common.add_argument("--progress-interval", type=float, default=1.0)
    common.add_argument("--quiet", action="store_true")
    runs = parser.add_subparsers(dest="command", required=True)

    small = runs.add_parser("bistable", parents=[common], help="2D benchmark")
    small.add_argument("--equilibrium-starts", action="store_true")
    periodic = runs.add_parser("periodic", parents=[common],
                               help="10D/20D counts")
    periodic.add_argument("--dimension", type=int, choices=(10, 20),
                          default=10)
    periodic.add_argument("--anchor-draws", type=int, default=20000)

    oscillator = runs.add_parser("kuramoto", parents=[common],
                                 help="phase-locked equilibria")
    oscillator.add_argument("--nodes", type=int, default=21)
    oscillator.add_argument(
        "--topology", choices=("tree", "path", "ring", "grid", "regular",
                               "small-world"), default="tree")
    oscillator.add_argument("--coupling", type=float, default=1.0)
    oscillator.add_argument("--disorder", type=float, default=0.35)
    oscillator.add_argument("--extra-edges", type=int, default=0)
    oscillator.add_argument("--degree", type=int, default=4)
    oscillator.add_argument("--rewire", type=float, default=0.15)
    oscillator.add_argument("--orthonormal", action="store_true")
    oscillator.add_argument("--polish-stride", type=int, default=10)

    ecological = runs.add_parser("ecology", parents=[common],
                                  help="positive polynomial equilibria")
    ecological.add_argument("--species", type=int, default=3)
    ecological.add_argument("--degree", type=int, default=2)
    ecological.add_argument("--family", choices=("kostlan", "separable"),
                            default="kostlan")
    ecological.add_argument("--realizations", type=int, default=1)
    ecological.add_argument("--polish-stride", type=int, default=10)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    defaults = dict(bistable=(8, 0.10), periodic=(24, 0.05),
                    kuramoto=(24, 0.08), ecology=(24, 0.015))
    replicas, epsilon = defaults[args.command]
    if args.replicas is None:
        args.replicas = replicas
    if args.epsilon is None:
        args.epsilon = epsilon
    if args.ensembles < 1 or (args.workers is not None and args.workers < 1):
        parser.error("Ensembles and workers must be positive")
    if args.command == "periodic" and args.anchor_draws < 1:
        parser.error("Use at least one hot-bridge draw")
    if args.save_samples and args.output is None:
        parser.error("--save-samples requires --output")
    repetitions = getattr(args, "realizations", 1)
    if repetitions < 1 or getattr(args, "polish_stride", 1) < 1:
        parser.error("Realizations and polishing stride must be positive")

    counts, detected, stable_detected = [], [], []
    sequence = np.random.SeedSequence(args.seed)
    seeds = [args.seed] if repetitions == 1 else sequence.spawn(repetitions)
    for i, seed in enumerate(seeds):
        if repetitions > 1:
            print(f"Realization {i+1}/{repetitions}", flush=True)
        summary, results, parameters = _run(args, seed)
        _print_summary(summary)
        if args.output:
            directory = args.output
            if repetitions > 1:
                directory = directory / f"realization_{i+1:04d}"
            _save(directory, summary, results, parameters, args.save_samples)
        if repetitions > 1:
            counts.append(summary["smoothed_count"]["estimate"])
            detected.append(summary["distinct_roots"] > 0)
            stable_detected.append(summary["index_histogram"][0] > 0)

    if repetitions > 1:
        expected = summary["kostlan_expected_positive_count"]
        aggregate = dict(realizations=repetitions, mean_smoothed_count=np.mean(
            counts), median_smoothed_count=np.median(counts),
            positive_root_detection_rate=np.mean(detected),
            stable_root_detection_rate=np.mean(stable_detected),
            kostlan_expected_positive_count=expected)
        report = json.dumps(aggregate, default=_json_default, indent=2)
        print(report, flush=True)
        if args.output:
            (args.output / "realizations.json").write_text(report + "\n")


if __name__ == "__main__":
    main()
