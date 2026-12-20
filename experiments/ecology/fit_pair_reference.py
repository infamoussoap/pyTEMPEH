"""Fit a normalized transferable pair anchor from smaller frozen runs."""

import argparse
from pathlib import Path

import numpy as np

from .coupled_modules import CoupledModules
from .storage import save_json


def archive_pairs(path):
    with np.load(path/"observables.npz") as file:
        totals = file["total_targets"]
        logs, labels = [], []
        for i in range(5):
            s, d = file[f"total_{i}"], file[f"contrast_{i}"]
            x = np.stack((s+d, s-d), axis=-1)/2
            y = np.log(x/totals[None, :, None]).reshape(-1, 2)
            label = np.where(abs(d) < 1/np.sqrt(3), 0, np.sign(d)).ravel()
            logs.extend((y, y[:, ::-1]))
            labels.extend((label, -label))

    return np.concatenate(logs), np.concatenate(labels)


def fit(model, paths, spread):
    data = [archive_pairs(path) for path in paths]
    y, label = [np.concatenate(column) for column in zip(*data)]
    means, factors, counts = [], [], []
    for branch in (-1, 0, 1):
        rows = y[label == branch]
        if len(rows) < 4:
            raise ValueError(f"Too few samples in reference class {branch}")

        means.append(rows.mean(axis=0))
        covariance = np.cov(rows, rowvar=False)+.003**2*np.eye(2)
        factors.append(np.linalg.cholesky(covariance)*spread)
        counts.append(len(rows))

    means.append(np.full(2, -np.log(2)))
    factors.append(.8*np.eye(2))
    defensive = .35/model.m
    weights = np.asarray(counts)/sum(counts)
    weights = .9*weights+.1/3
    weights = np.r_[(1-defensive)*weights, defensive]
    means = np.asarray(means)[None]+np.log(model.s0)[:, None, None]
    factors = np.broadcast_to(factors, (model.m, 4, 2, 2)).copy()
    return means, factors, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modules", type=int, required=True)
    parser.add_argument("--layout", default="local3")
    parser.add_argument("--graph-seed", type=int, default=41607951)
    parser.add_argument("--coupling", type=float, required=True)
    parser.add_argument("--spread", type=float, default=1.20)
    args = parser.parse_args()
    model = CoupledModules(args.modules, args.coupling, "circulating",
                           args.graph_seed, args.layout, 1.25, True)
    means, factors, weights = fit(model, args.sources, args.spread)
    with args.output.open("xb") as file:
        np.savez_compressed(file, means=means, factors=factors,
                            weights=weights)

    save_json(args.output.with_suffix(".json"),
              dict(config=vars(args), weights=weights, means_first=means[0],
                   covariance_first=factors[0] @ factors[0].swapaxes(1, 2)))


if __name__ == "__main__":
    main()
