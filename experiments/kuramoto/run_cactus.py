"""Reproduce independent cactus references and native PT-MAKLA estimates."""

import argparse
import json
from math import log
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom

from pyTEMPEH import _native
from pyTEMPEH.equilibrium_counting import stepping_stones
from pyTEMPEH.cli import _json_default
from pyTEMPEH.experiments import count_ensemble, interval
from pyTEMPEH.models import kuramoto
from pyTEMPEH.models import incidence
from pyTEMPEH.sampler import (SamplerConfig, initial_ladder, print_progress,
                               random_starts, sample)

from .cycle_reference import compare_backbones
from .structure import (bouquet, phase_observables, pins_check,
                         zero_cycle_histogram)
from .volume import point_scores


RESEARCH = Path(__file__).resolve().parents[1]


def write_json(path, content):
    temporary = path.with_name(path.name+".partial")
    formatted = json.dumps(content, indent=2, default=_json_default,
                           allow_nan=False)
    temporary.write_text(formatted+"\n")
    temporary.replace(path)


def run_reference(args):
    tag, raw_name = "reference.json", "residual_draws.npz"
    out = args.output
    if (out/tag).exists():
        raise FileExistsError(out/tag)
    out.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    rows, raw, tags, n = compare_backbones(
        args.cycles, args.length, args.bridges, args.epsilon, args.convention,
        args.samples, args.seed, args.segments, args.refinement)
    expected, _ = zero_cycle_histogram(args.length)
    raw.update(epsilon=np.asarray(args.epsilon), networks=np.asarray(tags))
    np.savez_compressed(out/raw_name, **raw)
    write_json(out/tag, dict(config=vars(args), nodes=n, networks=tags,
                            nominal_count=int(expected.sum())**args.cycles
                            * 2**args.bridges,
                            nominal_stable=int(expected[0])**args.cycles,
                            rows=rows, wall_seconds=monotonic()-start))
    for row in rows:
        print(row["epsilon"], row["count"]["mean"], row["stable"]["mean"],
              row["changed_counts"], flush=True)


def sampling_configs(args, model, epsilon, seed):
    cfg = SamplerConfig()
    cfg.draws = args.draws
    cfg.seed = seed
    cfg.workers = min(args.workers, 5)
    cfg.epsilon = epsilon
    cfg.swap_interval = args.swap_interval
    cfg.window = args.window
    cfg.calibration = args.calibration
    cfg.settle = args.settle
    beta = initial_ladder(model, epsilon, args.replicas, seed=seed)
    return cfg, beta


def stone_blocks(beta, energies, batch=5000):
    """Keep sufficient block statistics for normalizer uncertainty checks."""
    samples = energies.shape[0]
    gaps = np.diff(beta[::-1])
    sums, squares, lengths = [], [], []
    for i in range(0, samples, batch):
        block = energies[i:i+batch, :][:, ::-1]
        weight = -block[:, :-1]*gaps
        sums.append(logsumexp(weight, axis=0))
        squares.append(logsumexp(2*weight, axis=0))
        lengths.append(len(block))
    return np.array(sums), np.array(squares), np.array(lengths)


def one_result(args, edges, result, raw, index):
    d = result["positions"].shape[1]
    row = count_ensemble(result, args.epsilon, d*log(2*np.pi))
    target_p = 0.5
    cyclic, bridges, winding, indices = phase_observables(
        result["positions"], edges, args.cycles, args.length)
    hist = np.bincount(bridges, minlength=args.bridges+1)/len(bridges)
    bridge_ref = binom.pmf(np.arange(args.bridges+1), args.bridges, target_p)
    stable = cyclic & (bridges == 0)
    count = row["smoothed_count"]
    q = np.arange(-args.length, args.length+1)
    winding_mass = (winding[:, 0, None] == q).mean(axis=0)
    slopes = np.bincount(indices.ravel(), minlength=args.length)
    raw[f"cyclic_stable_{index}"] = cyclic
    raw[f"bridge_negative_{index}"] = bridges.astype(np.uint16)
    raw[f"winding_{index}"] = winding.astype(np.int8)
    raw[f"cyclic_index_{index}"] = indices.astype(np.int8)
    raw[f"phase_stride_200_{index}"] = result["positions"][::200].astype("f4")
    sums, squares, lengths = stone_blocks(result["beta"], result["energies"])
    raw[f"stone_sums_{index}"] = sums
    raw[f"stone_squares_{index}"] = squares
    raw[f"stone_lengths_{index}"] = lengths
    trace = result["positions"]
    B = incidence(d+1, edges)
    frequency = np.zeros(d+1)
    score, _ = point_scores(trace, B, frequency, 1.0, args.epsilon,
                            orthonormal=args.convention == "isotropic")
    row.update(beta=result["beta"], step=result["step"],
               counts=result["counts"],
               bridge_negative_histogram=hist,
               bridge_histogram_tv=0.5*np.abs(hist-bridge_ref).sum(),
               mean_negative_bridge_count=bridges.mean(),
               direct_stable_visits=stable.sum(),
               conditioned_stable_visits=cyclic.sum(),
               stable_count_direct=count*stable.mean(),
               stable_count_rb=count*cyclic.mean()/2**args.bridges,
               scale_score=score.mean(),
               cyclic_index_histogram=slopes,
               winding_first_cycle=winding_mass,
               ensemble_sampling_seconds=result["seconds"])
    return row


def run_sampler(args):
    out = args.output
    if (out/"sampler.json").exists():
        raise FileExistsError(out/"sampler.json")
    out.mkdir(parents=True, exist_ok=True)
    edges, n = bouquet(args.cycles, args.length, args.bridges, args.backbone)
    omega = np.zeros(n)
    rng = np.random.default_rng(args.seed)
    permutation = rng.permutation(n) if args.repin else np.arange(n)
    edges = np.argsort(permutation)[edges]
    orthonormal = args.convention == "isotropic"
    if args.stability_penalty:
        indices = np.arange(args.cycles*args.length).reshape(args.cycles,
                                                            args.length)
        model = _native.kuramoto_cycle_tilt(
            omega, edges, np.ones(len(edges)), orthonormal, indices,
            args.stability_penalty)
    else:
        model = kuramoto(omega, edges, 1.0, orthonormal=orthonormal)
    cfg, beta = sampling_configs(args, model, args.epsilon, args.seed)
    starts = random_starts(model, (5, len(beta)), rng)

    start = monotonic()
    results = sample(model, starts, beta, cfg, progress=print_progress,
                     interval=20)
    sampling_seconds = monotonic()-start
    raw = dict(initial_beta=beta, edges=edges, permutation=permutation)
    rows = [one_result(args, edges, result, raw, i)
            for i, result in enumerate(results)]
    np.savez_compressed(out/"sampling_observables.npz", **raw)
    summaries = {k: interval([r[k] for r in rows])
                 for k in ("stable_count_rb", "stable_count_direct")}
    key = "tilted_count" if args.stability_penalty else "smoothed_count"
    summaries[key] = interval([r["smoothed_count"] for r in rows])
    write_json(out/"sampler.json", dict(
        config=vars(args), nodes=n, sampling_wall_seconds=sampling_seconds,
        assessment_seconds=monotonic()-start-sampling_seconds,
        summaries=summaries, ensembles=rows, warmup_sweeps=(
            (cfg.windows-1)*cfg.window+cfg.calibration+cfg.settle)))
    print(summaries, flush=True)


def run_pin_check(args):
    edges, n = bouquet(args.cycles, args.length, args.bridges, args.backbone)
    rng = np.random.default_rng(args.seed)
    omega = rng.normal(size=n)
    omega -= omega.mean()
    args.output.mkdir(parents=True, exist_ok=True)
    check = pins_check(omega, edges, 1, seed=args.seed)
    write_json(args.output/"pin_check.json", check)
    print(check, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "sampler", "pin"))
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--length", type=int, default=5)
    parser.add_argument("--bridges", type=int, default=38)
    parser.add_argument("--backbone", choices=("star", "binary", "path"),
                        default="star")
    parser.add_argument("--convention", choices=("isotropic", "dropped"),
                        default="isotropic")
    parser.add_argument("--epsilon", type=float, nargs="+", default=[0.15])
    parser.add_argument("--seed", type=int, default=5129504)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--segments", type=int, default=128)
    parser.add_argument("--refinement", type=int, default=512)
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--replicas", type=int, default=40)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--swap-interval", type=int, default=10)
    parser.add_argument("--window", type=int, default=600)
    parser.add_argument("--calibration", type=int, default=3600)
    parser.add_argument("--settle", type=int, default=1200)
    parser.add_argument("--repin", action="store_true")
    parser.add_argument("--stability-penalty", type=float, default=0.0)
    args = parser.parse_args()

    if args.mode == "reference":
        run_reference(args)
    elif args.mode == "sampler":
        if len(args.epsilon) != 1:
            parser.error("Run each sampler scale in a separate directory")
        args.epsilon = args.epsilon[0]
        run_sampler(args)
    else:
        run_pin_check(args)


if __name__ == "__main__":
    main()
