"""Meshed-network stress tests at matched parameters and fixed seeds."""

import argparse
from math import log
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.interpolate import PchipInterpolator

from pyTEMPEH.experiments import count_ensemble, interval
from pyTEMPEH.models import (_neighbour_graph, _regular_graph, cycles,
                            incidence, kuramoto)
from pyTEMPEH.sampler import print_progress, random_starts, sample

from .run_cactus import sampling_configs, stone_blocks, write_json
from .volume import point_scores


def make_pair(n, seed, disorder):
    """Hold frequencies and edge weights fixed across two 4-regular graphs."""
    if n < 7:
        raise ValueError("Use at least seven nodes for distinct 4-regularity")
    omega_rng = np.random.default_rng(np.random.SeedSequence([seed, 17]))
    graph_rng = np.random.default_rng(np.random.SeedSequence([seed, 29]))
    omega = omega_rng.normal(0, disorder, n)
    omega -= omega.mean()
    labels = graph_rng.permutation(n)
    local = np.sort(labels[np.array(_neighbour_graph(n, 4))], axis=1)
    nonlocal_edges = np.array(_regular_graph(n, 4, graph_rng))
    return omega, dict(lattice=local, regular=nonlocal_edges)


def triangle_count(n, edges):
    adjacency = np.zeros((n, n), dtype=int)
    adjacency[edges[:, 0], edges[:, 1]] = 1
    adjacency[edges[:, 1], edges[:, 0]] = 1
    return int((adjacency @ adjacency * adjacency).sum() // 6)


def rechart(omega, edges, order):
    inverse = np.argsort(order)
    return omega[order], inverse[edges]


def thermo_logz(result, log_anchor):
    """Integrate mean energies from the same ladder for a sensitivity check."""
    beta = result["beta"][::-1]
    energy = result["energies"][:, ::-1]
    if not np.isfinite(energy).all():
        return None, None
    mean = energy.mean(axis=0)
    interpolant = PchipInterpolator(beta, mean)
    log_z = log_anchor - interpolant.integrate(0, 1)
    return float(log_z), mean


def meshed_observables(positions, B, basis, coupling, stride):
    """Full stability and phase-order observables on a regular subsample."""
    pos = positions[::stride]
    angle = pos @ B
    cosine = np.cos(angle)
    J = (B[None]*cosine[:, None, :]) @ B.T * coupling
    spectrum = np.linalg.eigvalsh(J)
    index = (spectrum < 0).sum(axis=1)
    margin = np.abs(spectrum).min(axis=1)
    principal = (angle + np.pi) % (2*np.pi) - np.pi
    winding = np.rint(principal @ basis.T/(2*np.pi)).astype(np.int8)
    field = (np.exp(1j*pos).sum(axis=1)+1)/(pos.shape[1]+1)
    phase = np.angle(field)
    neg_cos = (np.cos(pos - phase[:, None]) < 0).sum(axis=1)
    neg_cos += np.cos(phase) < 0
    return dict(index=index.astype(np.uint8), winding=winding,
                stability_margin=margin.astype("f4"),
                coherence=np.abs(field).astype("f4"),
                negative_edge_cos=(cosine < 0).sum(1).astype(np.uint16),
                negative_order_cos=neg_cos.astype(np.uint8))


def one_network(args, label, omega, edges, weight, output, seed, basis=None):
    if (output/"sampler.json").exists():
        print(f"Completed already: {output}", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    n = len(omega)
    order = (np.random.default_rng(seed+800527).permutation(n) if args.repin
             else np.arange(n))
    omega, edges = rechart(omega, edges, order)
    model = kuramoto(omega, edges, weight, orthonormal=True)
    settings, beta = sampling_configs(args, model, args.epsilon, seed)
    rng = np.random.default_rng(seed)
    starts = random_starts(model, (5, len(beta)), rng)
    full_incidence = incidence(n, edges)
    B = full_incidence[:-1]
    if basis is None:
        basis = cycles(n, edges)

    point_scores(starts[0, :1], full_incidence, omega, weight, args.epsilon)
    print(label, n, args.epsilon, seed, flush=True)
    begin = monotonic()
    results = sample(model, starts, beta, settings, progress=print_progress,
                     interval=30)
    duration = monotonic()-begin
    log_anchor = (n-1)*log(2*np.pi)
    volume = (n-1)*log(np.sqrt(2*np.pi)*args.epsilon)
    data = dict(initial_beta=beta, edges=edges, frequencies=omega,
                permutation=order, weight=weight, cycle_basis=basis)
    rows = []
    for i, result in enumerate(results):
        row = count_ensemble(result, args.epsilon, log_anchor)
        thermo, mean_energy = thermo_logz(result, log_anchor)
        observable = meshed_observables(result["positions"], B, basis, weight,
                                       args.observable_stride)
        score, direction = point_scores(
            result["positions"], full_incidence, omega, weight, args.epsilon)
        observable["scale_score_mean_blocks"] = means_by_block(score, 5000)
        observable["radial_frequency_score_mean_blocks"] = means_by_block(
            direction, 5000)
        for key, values in observable.items():
            data[f"{key}_{i}"] = values

        energies = result["energies"]
        sums, squares, lengths = stone_blocks(result["beta"], energies)
        data[f"stone_sums_{i}"] = sums
        data[f"stone_squares_{i}"] = squares
        data[f"stone_lengths_{i}"] = lengths
        hist = np.bincount(observable["index"], minlength=n)
        zero_winding = np.all(observable["winding"] == 0, axis=1).mean()
        stable = np.count_nonzero(observable["index"] == 0)
        row.update(beta=result["beta"], mean_energy=mean_energy,
                   step=result["step"], counts=result["counts"],
                   sampler_seconds=result["seconds"],
                   log_cold_thermo=thermo,
                   count_thermo=None if thermo is None else np.exp(
                       thermo-volume),
                   scale_score=score.mean(),
                   radial_frequency_score=direction.mean(),
                   stability_histogram=hist,
                   zero_winding_fraction=zero_winding, stable_seen=stable,
                   diagnostic_draws=len(observable["index"]),
                   mean_coherence=float(observable["coherence"].mean()))
        rows.append(row)

    np.savez_compressed(output/"observables.npz", **data)
    reference = interval([r["smoothed_count"] for r in rows])
    write_json(output/"sampler.json", dict(
        config=vars(args), model=label, weight=weight, seed=seed, nodes=n,
        edges=len(edges), rank=len(edges)-n+1,
        triangles=triangle_count(n, edges),
        sampling_wall_seconds=duration, total_wall_seconds=monotonic()-begin,
        count=reference, ensembles=rows))
    print(f"{label} finished: {reference}", flush=True)


def means_by_block(values, width):
    return np.array([values[i:i+width].mean()
                     for i in range(0, len(values), width)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=17)
    parser.add_argument("--epsilon", nargs="+", type=float, default=[0.1])
    parser.add_argument("--seed", nargs="+", type=int, default=[5543])
    parser.add_argument("--disorder", type=float, default=0.12)
    parser.add_argument("--observable-stride", type=int, default=100)
    parser.add_argument("--draws", type=int, default=30000)
    parser.add_argument("--replicas", type=int, default=36)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--swap-interval", type=int, default=10)
    parser.add_argument("--window", type=int, default=600)
    parser.add_argument("--calibration", type=int, default=3600)
    parser.add_argument("--settle", type=int, default=1200)
    parser.add_argument("--repin", action="store_true")
    args = parser.parse_args()
    args.design = "matched"
    scales = args.epsilon.copy()
    for data_seed in args.seed:
        omega, cases = make_pair(args.nodes, data_seed, args.disorder)
        for e, epsilon in enumerate(scales):
            args.epsilon = epsilon
            for j, (label, edges) in enumerate(cases.items()):
                keys = [data_seed, 82789, e, j, int(args.repin)]
                seed = int(np.random.SeedSequence(keys).generate_state(1)[0])
                output = args.output/f"{data_seed}_{epsilon:g}_{label}"
                one_network(args, label, omega, edges, .25, output, seed)


if __name__ == "__main__":
    main()
