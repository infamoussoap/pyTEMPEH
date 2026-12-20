"""Predict net index-change prevalence for independent copies of a graph."""

import argparse
import json
from pathlib import Path

import numpy as np

from pyTEMPEH.experiments import interval
from .storage import save_json


def convolve_mark(delta, copies, dimension):
    """Convolve the signed mark law and return its mass away from zero."""
    histogram = np.bincount(delta+dimension, minlength=2*dimension+1)
    mass = histogram/histogram.sum()
    product = np.array([1.])
    for _ in range(copies):
        product = np.convolve(product, mass)

    return 1-product[copies*dimension]


def compare(path, copies):
    raw = json.loads((path/"sampler.json").read_text())
    n = raw["dimension"]
    counts = [r["smoothed_count"] for r in raw["ensembles"]]
    delta, missing = [], []
    with np.load(path/"observables.npz") as file:
        for i in range(len(counts)):
            a, b = (file[f"index_{key}_{i}"] for key in ("within", "across"))
            valid = (a >= 0) & (b >= 0)
            delta.append(a[valid]-b[valid])
            missing.append(np.mean(~valid))

    pooled = np.concatenate(delta)
    results = []
    for k in copies:
        summaries = [convolve_mark(group, k, n) for group in delta]
        results.append(dict(species=k*n, copies=k, conditional_share=
                            convolve_mark(pooled, k, n),
                            across_source_ensembles=interval(summaries),
                            log_expected_count=k*np.log(np.mean(counts))))

    return dict(source=str(path), config=raw["config"], missing=missing,
                predictions=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--copies", nargs="+", type=int, default=[1, 2, 4])
    args = parser.parse_args()
    if min(args.copies) < 1:
        parser.error("Use a positive copy count")

    comparisons = [compare(path, args.copies) for path in args.archives]
    save_json(args.output, dict(comparisons=comparisons))


if __name__ == "__main__":
    main()
