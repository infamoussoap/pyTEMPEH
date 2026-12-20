"""Python interface to independent native PT-MAKLA ensembles."""

import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from time import monotonic

import numpy as np

from . import _native


SamplerConfig = _native.Config
DEFAULT_ENSEMBLES = 5


def default_workers(ensembles):
    """Choose a worker count within the available CPU quota."""
    if hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0))
    else:
        available = os.cpu_count() or 1
    return min(available, ensembles)


def initial_ladder(model, epsilon, replicas, *, seed=0, pilot_draws=256):
    """Construct the initial descending inverse-temperature ladder.

    Parameters
    ----------
    model : _native.Model
        Compiled residual and domain.
    epsilon : float
        Cold residual scale.
    replicas : int
        Size of the replica ladder.
    seed, pilot_draws : int
        Seed and draw count for the compact-domain uniform pilot.

    Returns
    -------
    beta : (replicas,) np.ndarray
        Initial ladder with a fixed hot endpoint.
    """
    if not np.isfinite(epsilon) or epsilon <= 0 or replicas < 2:
        raise ValueError("Use a positive epsilon and at least two replicas")

    if model.domain == "euclidean":
        hot = 1 / max(2, (0.5 / epsilon)**2)
        return np.geomspace(1, hot, replicas)
    if replicas < 3 or pilot_draws < 2:
        raise ValueError("A compact-domain pilot needs 3 rungs and 2 draws")

    rng = np.random.default_rng(seed)
    starts = random_starts(model, (pilot_draws,), rng)
    energy = np.array([_energy(model, x, epsilon) for x in starts])
    energy = energy[np.isfinite(energy)]
    if energy.size < 2:
        raise ValueError("Uniform pilot did not find regular model positions")

    spread = energy.std(ddof=1)
    first_beta = min(0.2, 0.7 / spread) if spread > 0 else 0.2
    if not np.isfinite(first_beta) or first_beta <= 0:
        raise ValueError("Uniform pilot energies have unusable scale")
    return np.r_[np.geomspace(1, first_beta, replicas - 1), 0.0]


def _energy(model, x, epsilon):
    return model.target_energy(x, epsilon)


def random_starts(model, shape, rng):
    """Draw starting positions in the sampler's coordinate chart.

    Parameters
    ----------
    model : _native.Model
        Compiled residual and domain.
    shape : tuple
        Leading dimensions of the desired array.
    rng : np.random.Generator
        Generator for starting values.

    Returns
    -------
    starts : np.ndarray
        Coordinates with shape (*shape, model.dimension).
    """
    d = model.dimension
    if model.domain == "torus":
        return rng.uniform(-np.pi, np.pi, (*shape, d))
    if model.domain == "simplex":
        logs = np.log(rng.exponential(size=(*shape, d + 1)))
        return logs[..., 1:] - logs[..., :1]
    return rng.uniform(-1.25, 1.25, (*shape, d))


def _progress(snapshots, elapsed, remaining, draws, warmup):
    accepted = sum(row["counts"]["accepted"][0] for row in snapshots)
    proposals = sum(row["counts"]["proposed"][0] for row in snapshots)
    swaps = np.sum([row["counts"]["swaps_accepted"] for row in snapshots],
                   axis=0)
    attempts = np.sum([row["counts"]["swaps_proposed"] for row in snapshots],
                      axis=0)
    rates = swaps[attempts > 0] / attempts[attempts > 0]
    swap_rates = None
    if rates.size:
        swap_rates = (float(rates.min()), float(np.median(rates)),
                      float(rates.max()))

    return dict(draws=sum(row["draws"] for row in snapshots),
                total_draws=draws * len(snapshots),
                warmup=sum(row["warmup"] for row in snapshots),
                total_warmup=warmup * len(snapshots),
                sampling_ensembles=sum(row["phase"] >= 2 for row in snapshots),
                completed=sum(row["phase"] == 3 for row in snapshots),
                ensembles=len(snapshots), elapsed=elapsed, remaining=remaining,
                cold_acceptance=accepted / proposals if proposals else None,
                swap_rates=swap_rates,
                round_trips=sum(row["counts"]["round_trips"]
                                for row in snapshots))


def _duration(seconds):
    if seconds is None:
        return "--:--"
    if 0 < seconds < 1:
        return f"{seconds:.2f}s"
    minutes, seconds = divmod(round(max(0, seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def print_progress(status):
    """Print a sampling snapshot in a terminal or notebook."""
    if status["sampling_ensembles"]:
        fraction = status["draws"] / status["total_draws"]
        phase = f"Sampling {fraction:6.1%}"
    else:
        phase = f"Warmup {status['warmup']}/{status['total_warmup']} sweeps"

    line = (f"{phase} | ensembles {status['completed']}/{status['ensembles']}"
            f" | elapsed {_duration(status['elapsed'])}"
            f" | ETA {_duration(status['remaining'])}")
    if status["cold_acceptance"] is not None:
        line += f" | cold accept {status['cold_acceptance']:.1%}"
    if status["swap_rates"] is not None:
        swaps = "/".join(f"{rate:.1%}" for rate in status["swap_rates"])
        line += f" | swap min/med/max {swaps} | trips {status['round_trips']}"
    print(line, flush=True)


def sample(model, starts, beta, config=None, *, progress=None, interval=1.0):
    """Run independent surrogate PT-MAKLA ensembles on native CPU workers.

    Parameters
    ----------
    model : _native.Model
        Compiled model to evaluate on each worker.
    starts : (ensembles, replicas, dimension) np.ndarray
        Positions in sampler coordinates. Ecology uses log ratios.
    beta : (replicas,) np.ndarray
        Decreasing inverse temperatures with a cold endpoint of one.
    config : SamplerConfig or None
        Sampling and warmup settings. None uses an available worker per
        ensemble up to the CPU limit. A save stride greater than one
        retains the first draw and every stride-th draw thereafter.
    progress : callable or None
        Receives status dictionaries on the calling Python thread.
    interval : float
        Maximum usual interval between progress reports, in seconds.

    Returns
    -------
    ensembles : list of dict
        Cold positions in native model coordinates, untempered energies
        ordered cold to hot, fitted tuning, timings, and full-sweep counters.
        If requested, rung_positions has shape (retained, rungs, dimension)
        and uses the same coordinate representation as the cold positions.
    """
    starts = np.asarray(starts, dtype=float)
    if starts.ndim != 3 or not len(starts):
        raise ValueError("Use starts with shape (ensembles, replicas, d)")
    if not np.isfinite(interval) or interval <= 0:
        raise ValueError("Progress interval must be positive")
    if config is None:
        config = SamplerConfig()
        config.workers = default_workers(len(starts))

    run = _native.Run(model, config, beta, starts)
    warmup = run.warmup_sweeps
    draws = config.draws
    begin = monotonic()
    last_report = begin
    last_time, last_work, speed = begin, 0, None
    previous = (0, 0, 0)
    if progress is not None:
        progress(_progress(run.progress(), 0.0, None, draws, warmup))
    with ThreadPoolExecutor(max_workers=1) as launcher:
        future = launcher.submit(run.execute)
        try:
            while True:
                try:
                    result = future.result(timeout=min(interval, 0.2))
                except TimeoutError:
                    if future.done():
                        raise
                    result = None

                if progress is not None:
                    snapshots = run.progress()
                    now = monotonic()
                    elapsed = now - begin
                    work = sum(row["warmup"] + row["draws"]
                               for row in snapshots)
                    total = len(starts) * (warmup + draws)
                    if work > last_work and now > last_time:
                        throughput = (work - last_work) / (now - last_time)
                        speed = (throughput if speed is None else
                                 0.35*throughput + 0.65*speed)
                        last_time, last_work = now, work
                    remaining = (total - work) / speed if speed else None
                    status = _progress(snapshots, elapsed, remaining,
                                       draws, warmup)
                    milestone = (status["sampling_ensembles"] > 0,
                                 status["completed"],
                                 4*status["draws"] // status["total_draws"])
                    if (result is not None or milestone != previous
                            or now - last_report >= interval):
                        progress(status)
                        previous, last_report = milestone, now

                if result is not None:
                    return result
        except BaseException:
            run.cancel()
            raise
