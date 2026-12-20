"""Check nominal determinant sizes against native 20D branch occupancy."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from pyTEMPEH.periodic_chain import (branch_symbols, classify_certified, field,
                                     jacobian)


def nominal_logdet(branches):
    """Polish branch centers in parallel with Newton steps, then verify."""
    position = branches.astype(float) - 1
    for _ in range(12):
        value = field(position)
        if np.max(np.abs(value)) <= 5e-13:
            break

        correction = np.linalg.solve(jacobian(position), value[..., None])
        position -= correction[..., 0]

    if (np.max(np.abs(field(position))) > 1e-11
            or not np.array_equal(branch_symbols(position), branches)):
        raise ValueError("Newton refinement did not certify the branch label")

    return np.linalg.slogdet(jacobian(position))[1]


def occupancy(archive, ensembles, dimension):
    draws, entries = Counter(), Counter()
    with np.load(archive) as data:
        for i in range(ensembles):
            x = data[f"positions_{i}"]
            certified, codes, _ = classify_certified(x)
            labels = np.full(len(x), -1, dtype=np.int64)
            labels[certified] = codes
            changed = np.r_[True, labels[1:] != labels[:-1]]
            draws.update(codes.tolist())
            entries.update(labels[changed & certified].tolist())

    labels = np.array(list(draws))
    ternary = labels[:, None]//(3**np.arange(dimension)) % 3
    indices = (ternary == 1).sum(axis=1)
    return dict(log_det=nominal_logdet(ternary), index=indices,
                counts=np.array([draws[k] for k in labels]),
                entries=np.array([entries[k] for k in labels]))


def index_samples(dimension, rng, sample_size):
    summaries = []
    for i in range(dimension+1):
        rows = np.arange(sample_size)[:, None]
        cols = rng.random((sample_size, dimension)).argsort(axis=1)[:, :i]
        branches = 2*rng.integers(2, size=(sample_size, dimension))
        branches[rows, cols] = 1
        values = nominal_logdet(branches)
        quantiles = np.quantile(values, [.025, .975])
        summaries.append(dict(index=i, median=np.median(values),
                              quantiles_025_975=quantiles,
                              range=[values.min(), values.max()]))

    return summaries


def encode(value):
    return value.tolist() if isinstance(value, np.ndarray) else value.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-index", type=int, default=512)
    parser.add_argument("--seed", type=int, default=5112898)
    args = parser.parse_args()
    source = json.loads((args.input/"summary.json").read_text())
    cfg = source["config"]
    measured = occupancy(args.input/"samples.npz", cfg["ensembles"],
                         cfg["dimension"])
    assert len(measured["index"]) == source["distinct_branches"]
    assert measured["counts"].sum() == source["certified_draws"]
    rank = {key: spearmanr(measured["log_det"], measured[key]).statistic
            for key in ("counts", "entries")}
    samples = index_samples(cfg["dimension"], np.random.default_rng(args.seed),
                            args.per_index)

    payload = dict(source=str(args.input), seed=args.seed,
                   draws=args.per_index, nominal_by_index=samples,
                   observed=measured,
                   detected_branch_spearman=rank)
    with args.output.open("x") as file:
        json.dump(payload, file, default=encode, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
