"""Extend the archived 12-species PT design to longer budgets."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from pyTEMPEH.equilibrium_counting import stepping_stones
from pyTEMPEH.models import ecology
from pyTEMPEH.sampler import SamplerConfig, print_progress, sample
from .coupled_modules import CoupledModules
from .reference_mixture import GaussianPairMixture
from .storage import save_json


REPETITIONS = (1, 4, 16, 64)
SEED_INCREMENT = 0x9E3779B97F4A7C15
UINT64 = 1 << 64


def model_and_starts(path, ensemble, multiplier):
    archive = json.loads((path/"sampler.json").read_text())
    settings = archive["config"]
    if (settings["family"] != "coupled" or settings["residual"] != "growth"
            or settings["anchor"] != "paired"
            or any(settings[key] for key in ("penalty", "contrast_penalty",
                                              "correlation"))
            or settings["draws"] % settings["stride"]):
        raise ValueError("Use an untilted paired control with aligned strides")

    system = CoupledModules(settings["modules"], settings["coupling"],
                            settings["reciprocity"], settings["graph_seed"],
                            settings["layout"], settings["mean_total"],
                            settings["shared_edge_signs"])
    with np.load(path/"observables.npz") as data:
        reference = GaussianPairMixture(data["anchor_means"],
                                        data["anchor_factors"],
                                        data["anchor_weights"])
        model = reference.bind(ecology(data["powers"], data["coefficients"],
                                       residual=settings["residual"]))
        beta = data["initial_beta"]
        if ensemble < len(data["starts"]):
            starts = data["starts"][ensemble:ensemble+1]
        else:
            seed = np.random.SeedSequence(settings["seed"],
                                          spawn_key=(2, ensemble))
            rng = np.random.default_rng(seed)
            starts = reference.draw((1, len(beta)), rng)

    config = SamplerConfig()
    for name in ("epsilon", "windows", "window", "calibration", "settle",
                 "anchor_jump_interval", "metric_block"):
        setattr(config, name, settings[name])
    config.draws = settings["draws"]*multiplier
    config.workers = 1
    config.swap_interval = 10
    # The native stream hashes seed + increment*(index + 1). Running one
    # chain at index zero with this shifted seed preserves the exact stream.
    config.seed = (archive["native_seed"]+SEED_INCREMENT*ensemble) % UINT64
    return archive, config, system, model, starts, beta


def marks(system, z, rates):
    indices = []
    for lo in range(0, len(z), 1024):
        rows = z[lo:lo+1024]
        x = rows/(1-rows.sum(axis=1, keepdims=True))
        index = system.mark(x, rates)
        rows = [index[name] for name in rates]
        indices.append(np.array(rows, dtype=np.int8))

    return np.concatenate(indices, axis=1)


def prefixes(data, system, settings):
    beta = data["beta"][::-1]
    energies = data["energies"][:, ::-1]
    stride = settings["stride"]
    length = settings["draws"]
    speeds = system.rate_patterns(settings["turnover"])
    rates = {key: speeds[key] for key in ("within", "across")}
    scale = np.sqrt(2*np.pi)*settings["epsilon"]
    log_volume = data["positions"].shape[1]*np.log(scale)
    log_counts, log_squares = -np.inf, -np.inf
    recorded, history = [], []
    total_affected = total_unknown = 0
    for lo in range(0, len(energies), length):
        hi = min(lo+length, len(energies))
        n = hi-lo
        ratios, kish = stepping_stones(beta, energies[lo:hi])
        first = ratios+np.log(n)
        second = 2*first-np.log(n*kish)
        log_counts = np.logaddexp(log_counts, first)
        log_squares = np.logaddexp(log_squares, second)

        index = marks(system, data["positions"][lo:hi:stride], rates)
        valid = (index >= 0).all(axis=0)
        hits = int(np.count_nonzero(valid & (index[0] != index[1])))
        unknown = int(np.count_nonzero(~valid))
        total_affected += hits
        total_unknown += unknown
        recorded.append(index)

        log_ratios = log_counts-np.log(hi)
        mass = np.exp(log_ratios.sum()-log_volume)
        checked = hi//stride
        overlap = np.exp(2*log_counts-log_squares-np.log(hi))
        segment_mass = np.exp(ratios.sum()-log_volume)
        history.append(dict(sweeps=hi, observed=checked,
                            affected=total_affected, unresolved=total_unknown,
                            count=mass, affected_count=mass*total_affected
                            / checked, min_rung_kish=overlap.min(),
                            segment_count=segment_mass, segment_affected=hits,
                            segment_unresolved=unknown))

    return history, np.concatenate(recorded, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ensemble", type=int, required=True,
                        choices=range(20))
    parser.add_argument("--multiplier", type=int, default=64,
                        choices=REPETITIONS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    scheme = model_and_starts(args.source, args.ensemble, args.multiplier)
    archive, config, system, model, starts, beta = scheme

    start, cpu = perf_counter(), process_time()
    data, = sample(model, starts, beta, config, progress=print_progress,
                   interval=60)
    sampler_time, sampler_cpu = perf_counter()-start, process_time()-cpu
    settings = archive["config"]
    history, index = prefixes(data, system, settings)

    if args.ensemble < len(archive["ensembles"]):
        expected = archive["ensembles"][args.ensemble]["smoothed_count"]
        if not np.isclose(history[0]["count"], expected, rtol=3e-12):
            raise RuntimeError("Initial count differs from the archive")

        n, stride = settings["draws"], settings["stride"]
        with np.load(args.source/"observables.npz") as saved:
            np.testing.assert_array_equal(data["positions"][:n:stride],
                                          saved[f"z_{args.ensemble}"])
            for k, name in enumerate(("within", "across")):
                reference = saved[f"index_{name}_{args.ensemble}"]
                np.testing.assert_array_equal(index[k, :n//stride], reference)

    sample_stride = 128
    with (args.output/"marks.npz").open("xb") as file:
        np.savez_compressed(file, indices=index, stride=settings["stride"],
                            coordinate_stride=sample_stride,
                            coordinates=data["positions"][::sample_stride],
                            rung_energies=data["energies"][::sample_stride])

    save_json(args.output/"summary.json", dict(
        source=args.source, ensemble=args.ensemble,
        sampler_seed=config.seed, sweeps=config.draws,
        warmup=(settings["windows"]-1)*settings["window"]
        + settings["calibration"]+settings["settle"],
        sampler_elapsed=sampler_time, sampler_cpu=sampler_cpu,
        elapsed=perf_counter()-start, cpu=process_time()-cpu, history=history,
        counters=data["counts"], beta=data["beta"], steps=data["step"]))
    print(history[-1], flush=True)


if __name__ == "__main__":
    main()
