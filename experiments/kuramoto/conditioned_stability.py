"""Estimate stable cactus counts by integrating over phase fibres."""

import argparse
import json
from pathlib import Path

import numpy as np

from pyTEMPEH.experiments import interval

from .cycle_reference import Grid, classify_cycles
from .run_cactus import write_json


def stability_probability(positions, edges, cycles, length, bridges, segments):
    """Average cycle stability over each fibre and sum out bridge choices."""
    theta = np.pad(positions.astype(float), ((0, 0), (0, 1)))
    left, right = edges[:cycles*length].T
    flows = np.sin(theta[:, left]-theta[:, right])
    flows = flows.reshape(-1, cycles, length)
    differences = flows-flows[..., -1:]
    counts = classify_cycles(differences.reshape(-1, length),
                             Grid(length, segments))
    if np.any(counts["total"] == 0):
        raise ValueError("A sampled cycle frequency has no numerical roots")

    fraction = counts["stable"]/counts["total"]
    return fraction.reshape(len(positions), cycles).prod(axis=1)/2**bridges


def compare(path, reference, segments):
    summary = json.loads((path / "sampler.json").read_text())
    cfg = summary["config"]
    if cfg["stability_penalty"] or cfg["repin"]:
        raise ValueError("Use the untilted, unpermuted cactus runs")

    conditioned, direct = [], 0
    with np.load(path / "sampling_observables.npz") as saved:
        for i, ensemble in enumerate(summary["ensembles"]):
            probability = stability_probability(
                saved[f"phase_stride_200_{i}"], saved["edges"], cfg["cycles"],
                cfg["length"], cfg["bridges"], segments,
            )
            conditioned.append(ensemble["smoothed_count"]*probability.mean())
            direct += ensemble["direct_stable_visits"]

    row = next(row for row in reference["rows"]
               if np.isclose(row["epsilon"], cfg["epsilon"]))
    i = reference["networks"].index(cfg["backbone"])
    return dict(backbone=cfg["backbone"],
                count=summary["summaries"]["smoothed_count"],
                finite_reference=row["count"]["mean"][i],
                stable=interval(conditioned),
                stable_reference=row["stable"]["mean"][i],
                stable_by_ensemble=conditioned, direct_stable_visits=direct)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", type=int, default=160)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    reference = json.loads(args.reference.read_text())
    results = [compare(path, reference, args.segments) for path in args.paths]
    write_json(args.output, dict(results=results))
    for row in results:
        print(row, flush=True)


if __name__ == "__main__":
    main()
