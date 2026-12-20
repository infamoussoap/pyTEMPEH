"""Certify turnover changes at exact saved heterogeneous equilibrium points."""

import argparse
from fractions import Fraction
import json
from math import prod
from pathlib import Path

from mpmath import iv
import numpy as np

from .interval_spectrum import (
    dyadic, gershgorin_boxes, interval_basis, signed_index,
)
from .storage import save_json


def exact_point(powers, coefficients, position):
    """Return the exact growth displacement and abundance-scaled Jacobian."""
    x = [Fraction(float(value)) for value in position]
    if min(x) <= 0:
        raise ValueError("Use strictly positive witness coordinates")

    n = len(x)
    growth = [Fraction(0)]*n
    jacobian = [[Fraction(0)]*n for _ in x]
    for power, column in zip(powers, coefficients):
        axes = np.flatnonzero(power)
        factors = [x[j]**int(power[j]) for j in axes]
        term = prod(factors)
        derivative = [int(power[j])*term/x[j] for j in axes]
        for i in np.flatnonzero(column):
            coefficient = Fraction(float(column[i]))
            growth[i] += coefficient*term
            for j, partial in zip(axes, derivative):
                jacobian[i][j] += coefficient*partial

    community = [[a*value for value in row]
                 for a, row in zip(x, jacobian)]
    return [-value for value in growth], community


def outer_bounds(value):
    """Return a binary64 interval enclosing the interval argument."""
    return (np.nextafter(float(value.a), -np.inf),
            np.nextafter(float(value.b), np.inf))


def verify_spectrum(community, speed):
    """Use directed interval Gershgorin bounds in a verified similarity."""
    exact = [[a*value for value in row] for a, row in zip(speed, community)]
    center = np.asarray(exact, dtype=float)
    _, basis = np.linalg.eig(center)
    matrix = iv.matrix([[dyadic(value) for value in row] for row in exact])
    _, _, enclosed = interval_basis(matrix, basis, refine=True)
    boxes = gershgorin_boxes(enclosed)
    index = signed_index(boxes)
    real = [outer_bounds(box.real) for box in boxes]
    imag = [outer_bounds(box.imag) for box in boxes]
    margin = min(a if a > 0 else -b for a, b in real)
    return index, real, imag, margin


def examine(powers, coefficients, x, rates, sampled, epsilon):
    shift, base = exact_point(powers, coefficients, x)
    exact_rates = [[Fraction(float(w)) for w in row] for row in rates]
    if sorted(exact_rates[0]) != sorted(exact_rates[1]):
        raise ValueError("The exact endpoint rate multisets differ")

    endpoints = []
    for speed in exact_rates:
        index, real, imag, margin = verify_spectrum(base, speed)
        endpoints.append(dict(index=index, real_boxes=real, imag_boxes=imag,
                              axis_separation_lower_bound=margin))

    certified = [end["index"] for end in endpoints]
    if certified[0] == certified[1]:
        return None

    data = np.asarray(shift, dtype=float)/epsilon
    return dict(
        sampled_indices=sampled, certified_indices=certified,
        x_binary64_hex=[float(value).hex() for value in x],
        growth_shift_exact=list(map(str, shift)),
        turnover_binary64_hex=[[float(w).hex() for w in row] for row in rates],
        exact_rate_ratio=str(max(exact_rates[0])/min(exact_rates[0])),
        marginal_width=epsilon, standardized_shift_norm=np.linalg.norm(data),
        max_absolute_standardized_shift=np.abs(data).max(),
        min_abundance=x.min(), endpoints=endpoints,
    )


def search(source, max_ratio, per_ratio):
    meta = json.loads((source/"summary.json").read_text())
    cfg = meta["config"]
    with np.load(source/"samples.npz") as raw:
        powers, coefficients = raw["powers"], raw["coefficients"]
        stored_indices, rates = raw["index"], raw["rates"]
        positions = raw["positions"]

    guessed = []
    for j, ratio in enumerate(cfg["turnover_ratios"]):
        if not 1 < ratio <= max_ratio:
            continue

        mark = stored_indices[:, :, j, :]
        changed = (mark[..., 0] != mark[..., 1]) & (mark >= 0).all(axis=-1)
        indexes = np.argwhere(changed)
        z = positions[changed]
        x = z/(1-z.sum(axis=1, keepdims=True))
        energy = np.linalg.norm(np.exp(np.log(x) @ powers.T) @ coefficients,
                                axis=1)
        order = np.argsort(energy, kind="stable")

        accepted = 0
        for item in order[:max(12, per_ratio)]:
            ensemble, trial = indexes[item]
            try:
                row = examine(powers, coefficients, x[item], rates[j],
                              mark[ensemble, trial], cfg["epsilon"])
            except (ValueError, np.linalg.LinAlgError):
                continue

            if row is None:
                continue

            row.update(ensemble=ensemble, saved_index=trial,
                       nominal_turnover_ratio=ratio, ratio_column=j)
            guessed.append(row)
            accepted += 1
            if accepted >= per_ratio:
                break

    return dict(source=source, graph_seed=cfg["model_seed"],
                coupling=cfg["coupling"], witnesses=guessed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-ratio", type=float, default=2.)
    parser.add_argument("--per-ratio", type=int, default=1)
    args = parser.parse_args()
    if args.per_ratio < 1 or args.max_ratio <= 1:
        parser.error("Use a positive witness count and ratio greater than one")

    iv.dps = 45
    results = [search(path, args.max_ratio, args.per_ratio)
               for path in args.sources]
    save_json(args.output, dict(directed_interval_precision=iv.dps,
                                archives=results))
    for group in results:
        for row in group["witnesses"]:
            print(group["graph_seed"], row["nominal_turnover_ratio"],
                  row["certified_indices"], row["standardized_shift_norm"])


if __name__ == "__main__":
    main()
