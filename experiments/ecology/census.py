"""Count equilibria of each perturbed six-pair polynomial system."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.spatial import cKDTree

from pyTEMPEH.experiments import interval
from .coupled_modules import CoupledModules
from .reduction import RADIUS, ReducedBatch
from .coupled_spectral_cert import (
    certified_rate_indices, jacobian_boxes,
)
from .storage import save_json


def norm(rows):
    return np.max(abs(rows), axis=-1)


def solve(matrix, rhs):
    return np.linalg.solve(matrix, rhs[..., None])[..., 0]


def homotopy(system, z, t, phase, target):
    start = phase*(z-z**3)
    end = system.value(z)
    match = (1-t[:, None])*start+t[:, None]*end
    jac = t[:, None, None]*system.jacobian(z)
    i = system.axis
    jac[:, i, i] += phase*(1-t[:, None])*(1-3*z**2)
    return match, jac, start-end if target else None


def trace(system, phase, maximum):
    """Track the separable roots to the target using complex continuation."""
    roots = np.array(list(product((-1, 0, 1), repeat=system.m)), complex)
    t = np.zeros(len(roots))
    step = np.full_like(t, maximum)
    for _ in range(900):
        ids = np.flatnonzero((t < 1.) & (step >= 1e-9))
        if not len(ids):
            break

        z, old = roots[ids], t[ids]
        delta = np.minimum(1-old, step[ids])
        new = old+delta
        _, jac, tangent = homotopy(system, z, old, phase, True)
        predicted = z+delta[:, None]*solve(jac, tangent)
        corrected = predicted.copy()
        valid = np.ones(len(ids), dtype=bool)
        active = np.arange(len(ids))
        for _ in range(5):
            if not len(active):
                break

            candidate = corrected[active]
            f, jac, _ = homotopy(system, candidate, new[active], phase, False)
            move = solve(jac, f)
            limit = .07*(1+norm(z[active]))
            accepted = norm(move) < 1e-10
            remain = norm(candidate-move-predicted[active]) <= limit
            valid[active[~remain]] = False
            corrected[active[remain]] -= move[remain]
            active = active[(~accepted) & remain]

        valid[active] = False
        chosen, rejected = ids[valid], ids[~valid]
        roots[chosen] = corrected[valid]
        t[chosen] = new[valid]
        step[chosen] = np.minimum(maximum, 1.25*step[chosen])
        step[rejected] *= .5

    return roots[t == 1.]


def certify_discs(system, z, radius):
    """Check a complex contraction on each candidate root polydisc."""
    jac = system.jacobian(z)
    inverse = np.linalg.inv(jac)
    magnitude = abs(z)
    coefficients = abs(system.cubic)
    inv_abs = abs(inverse)
    g = 1024*(system.m+1)*2.0**-53

    squared = magnitude**2
    value = system.value(z)
    value_error = g*(1+abs(system.h)+magnitude @ abs(system.linear).T
                     +magnitude*(squared @ coefficients.T+squared))
    shift = abs((inverse @ value[..., None])[..., 0])
    shift += g*(1+(inv_abs @ abs(value)[..., None])[..., 0])
    shift += (inv_abs @ value_error[..., None])[..., 0]

    box_delta = radius*(2*magnitude+radius)
    row = magnitude[:, :, None]
    column = magnitude[:, None, :]
    change = 2*coefficients*radius*(row+column+radius)
    error = 1+abs(system.linear)+2*coefficients*row*column
    i = system.axis
    change[:, i, i] += box_delta @ coefficients.T+3*box_delta
    error[:, i, i] += squared @ coefficients.T+3*squared

    product_guard = g*(1+inv_abs @ abs(jac))
    residual = abs(system.eye-inverse @ jac)+product_guard
    residual += inv_abs @ (change+g*error)
    contraction = (1+g)*norm(residual.sum(axis=2))
    movement = (1+g)*norm(shift)
    valid = (contraction < 1) & (contraction*radius+movement < radius)
    return valid, contraction, movement


def distinct_discs(z, radius):
    size = len(z)
    flattened = np.concatenate((z.real, z.imag), axis=1)
    tolerance = 2*radius*np.sqrt(z.shape[1])*1.00001
    overlaps = cKDTree(flattened).query_pairs(tolerance)
    duplicate = {j for i, j in overlaps if norm(z[i]-z[j]) <= 2*radius}
    return np.array([i for i in range(size) if i not in duplicate])


def counts(model, shift, turnover):
    system = ReducedBatch(model, shift)
    if np.max(abs(system.cubic).sum(axis=1)) >= .99:
        raise ValueError("Leading forms require a strict no-infinity margin")

    radius = RADIUS
    targets = 3**model.m
    roots = np.empty((0, model.m), dtype=complex)
    for phase, maximum in ((.731, .04), (-1.386, .025), (2.198, .0125)):
        predicted = trace(system, np.exp(1j*phase), maximum)
        z = np.r_[roots, predicted]
        nearly_real = norm(z.imag) < 1e-10
        z[nearly_real] = z[nearly_real].real
        valid, _, _ = certify_discs(system, z, radius)
        z = z[valid]
        roots = z[distinct_discs(z, radius)]
        if len(roots) == targets:
            break

    if len(roots) > targets:
        raise ArithmeticError("Distinct certificates exceed the degree bound")

    real = norm(roots.imag) == 0
    ambiguous = np.sum(~real & (norm(roots.imag) <= radius))
    points = roots[real].real
    x, dx, _, _ = jacobian_boxes(system, points, None, radius)
    positive = np.all(x-dx[..., None] > 0, axis=(1, 2))
    negative = np.any(x+dx[..., None] < 0, axis=(1, 2))
    marks = certified_rate_indices(system, points[positive], None, turnover)
    known = (marks[:, 1:] >= 0).all(axis=1)
    affected = np.sum(known & (marks[:, 1] != marks[:, 2]))
    uncertain = targets-len(roots)+ambiguous+np.sum(~(positive | negative))
    stats = (len(roots), real.sum(), positive.sum(), positive.sum()+uncertain,
             affected, affected+uncertain+np.sum(~known))
    return stats, roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--seed", type=int, default=753612631)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    model = CoupledModules(6, .22, "circulating", 41607951, "ring", 1.25, True)
    rng = np.random.default_rng(args.seed)
    shifts = .12*rng.normal(size=(args.draws, 2*model.m))

    start, cpu = perf_counter(), process_time()
    result, roots = [], {}
    for i, shift in enumerate(shifts):
        stats, points = counts(model, shift, 2.)
        result.append(stats)
        roots[f"roots_{i:04}"] = points
        if (i+1) % 8 == 0 or i+1 == len(shifts):
            print(i+1, stats, round(perf_counter()-start, 2), flush=True)

    data = np.asarray(result, dtype=int)
    keys = ("certified_complex", "certified_real", "feasible_lower",
            "feasible_upper", "affected_lower", "affected_upper")
    fit = {key: interval(data[:, i]) for i, key in enumerate(keys[2:], 2)}
    fit.update(complete=np.sum(data[:, 0] == 3**model.m),
               feasible_resolved=np.sum(data[:, 2] == data[:, 3]),
               affected_resolved=np.sum(data[:, 4] == data[:, 5]))
    a, b = data[:, 4].mean(), data[:, 2].mean()
    fit["affected_share"] = interval(a/b+(data[:, 4]-a/b*data[:, 2])/b)
    np.savez_compressed(args.output/"fibres.npz", shifts=shifts, counts=data,
                        columns=keys, **roots)
    save_json(args.output/"summary.json", dict(config=vars(args),
              method="homotopy with disjoint complex contraction discs",
              summary=fit, cpu_seconds=process_time()-cpu,
              wall_seconds=perf_counter()-start))


if __name__ == "__main__":
    main()
