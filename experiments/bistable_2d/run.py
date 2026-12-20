"""Run the nine-equilibrium benchmark with C++ surrogate PT-MAKLA."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from pyTEMPEH.bistable_reference import EQUILIBRIA, MODES, residual
from pyTEMPEH.cli import _save
from pyTEMPEH.experiments import bistable_summary
from pyTEMPEH.models import bistable
from pyTEMPEH.reference import tempered_normalizer
from pyTEMPEH.sampler import (SamplerConfig, initial_ladder, print_progress,
                              random_starts, sample)


def run_case(output, epsilon, draws, cohort, seed, workers, keep_samples):
    model = bistable()
    rng = np.random.default_rng(seed)
    cfg = SamplerConfig()
    cfg.epsilon, cfg.draws, cfg.workers = epsilon, draws, workers
    cfg.windows, cfg.window = 7, 600
    cfg.calibration, cfg.settle = 3600, 1200
    cfg.momentum_retention = np.exp(-1/6)

    beta = initial_ladder(model, epsilon, 8)
    root_indices = [0, 1, 3, 5, 8]
    if cohort == "equilibrium":
        starts = np.repeat(EQUILIBRIA[root_indices, None], len(beta), axis=1)
    else:
        starts = random_starts(model, (5, len(beta)), rng)

    cfg.seed = int(rng.integers(2**63, dtype=np.int64))
    start = monotonic()
    results = sample(model, starts, beta, cfg, progress=print_progress)
    elapsed = monotonic()-start
    summary = bistable_summary(results, epsilon, sampling_wall_time=elapsed)
    for row, result in zip(summary["ensembles"], results):
        row.update(beta=result["beta"], step=result["step"],
                   factor=result["factor"], sampler_seconds=result["seconds"],
                   counts=result["counts"])

    settings = {key: getattr(cfg, key) for key in (
        "epsilon", "draws", "workers", "swap_interval", "windows", "window",
        "calibration", "settle", "momentum_retention",
    )}
    settings.update(cohort=cohort, seed=seed, replicas=len(beta),
                    ensembles=len(starts))
    roots = ([MODES[i] for i in root_indices]
             if cohort == "equilibrium" else None)
    summary.update(config=settings, sampler_seed=cfg.seed, initial_beta=beta,
                   start_roots=roots, sampling_and_warmup_wall_seconds=elapsed)
    _save(output, summary, results, dict(starts=starts), keep_samples)

    count = summary["smoothed_count"]["estimate"]
    reference = summary["finite_reference"]
    distance = summary["mode_mass_tv"]
    print(f"{output.name}: count {count:.6f}, quadrature {reference:.6f}, "
          f"mode TV {distance:.4f}", flush=True)
    return summary


def check_benchmark(summary):
    np.testing.assert_allclose(residual(EQUILIBRIA), 0, atol=1e-14)
    if summary["exact_count"] != 9 or len(set(map(tuple, EQUILIBRIA))) != 9:
        raise AssertionError("Expected nine distinct analytic equilibria")
    if not all(mass > 0 for mass in summary["modes"].values()):
        raise AssertionError("The chains did not visit all nine basins")

    epsilon = summary["config"]["epsilon"]
    cold, _ = tempered_normalizer(epsilon, beta=1.0)
    np.testing.assert_allclose(cold/(2*np.pi*epsilon**2),
                               summary["finite_reference"], rtol=2e-7)
    np.testing.assert_allclose(summary["smoothed_count"]["estimate"],
                               summary["finite_reference"], rtol=0.05)
    if summary["mode_mass_tv"] > 0.035:
        raise AssertionError("Mode probabilities differ from quadrature")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=("check", "paper"), default="check")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--save-samples", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    if args.case == "check":
        summary = run_case(args.output, .05, 20000, "random", 4023013,
                           args.workers, args.save_samples)
        check_benchmark(summary)
        return

    for digits in ("005", "010", "020"):
        for size, draws in (("long", 100000), ("short", 20000)):
            for offset, cohort in enumerate(("random", "equilibrium")):
                label = f"bistable_e{digits}_{cohort}_{size}"
                seed = 4020513 + 500*int(digits) + offset
                run_case(args.output / label, int(digits)/100, draws, cohort,
                         seed, args.workers, args.save_samples)


if __name__ == "__main__":
    main()
