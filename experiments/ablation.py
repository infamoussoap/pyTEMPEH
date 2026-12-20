"""Compare three native PT-MAKLA variants and multistart Newton."""

import argparse
import json
from functools import lru_cache
from math import comb
from pathlib import Path
from time import process_time

import numpy as np
from scipy.fft import next_fast_len
from scipy.integrate import quad
from scipy.special import erf, logsumexp

from pyTEMPEH.bistable_reference import (A, EQUILIBRIA, KAPPA, determinant,
                                        residual)
from pyTEMPEH.cli import _json_default
from pyTEMPEH.experiments import _ess, _rates, count_ensemble, interval
from pyTEMPEH.models import bistable
from pyTEMPEH.periodic_chain import (
    HOT_BOX, RESIDUAL_RADIUS, classify_certified, coupled_hot_anchor, field,
    independent_hot_mass, jacobian,
)
from pyTEMPEH.reference import finite_reference, tempered_normalizer
from pyTEMPEH.sampler import (SamplerConfig, initial_ladder, random_starts,
                              sample)


TARGETS = ('surrogate', 'exact', 'residual')
EPSILON = .05


def residual_hot_2d(beta):
    scale = beta/(2*EPSILON**2)

    def integrate_y(x):
        def kernel(y):
            f = residual(np.array([x, y]))
            return np.exp(-scale*np.dot(f, f))

        return quad(kernel, -3, 3, epsabs=1e-11, epsrel=1e-10)[0]

    return np.log(quad(integrate_y, -3, 3, epsabs=1e-11, epsrel=1e-10)[0])


def residual_hot_chain(rng, dimension, beta, size):
    scale = beta/(2*EPSILON**2)
    mass = quad(lambda x: np.exp(-scale*(x-x**3)**2), -HOT_BOX, HOT_BOX,
                epsabs=1e-12, epsrel=1e-10)[0]
    pool = np.empty(size*dimension)
    filled = 0
    while filled < pool.size:
        points = rng.uniform(-HOT_BOX, HOT_BOX, 2*(pool.size-filled))
        keep = np.log(rng.random(len(points))) < -scale*(points-points**3)**2
        values = points[keep][:pool.size-filled]
        pool[filled:filled+len(values)] = values
        filled += len(values)

    x = pool.reshape(size, dimension)
    delta = np.sum(field(x)**2-(x-x**3)**2, axis=1)
    first = logsumexp(-scale*delta)
    kish = np.exp(2*first-logsumexp(-2*scale*delta))/size
    return dimension*np.log(mass) + first - np.log(size), kish


def anchors(dimension, beta, target, seed, ensembles):
    if dimension == 2:
        return [fixed_anchor(beta, target)]*ensembles

    rng = np.random.default_rng(seed)
    if target == 'residual':
        return [residual_hot_chain(rng, dimension, beta, 20000)
                for _ in range(ensembles)]

    base = independent_hot_mass(EPSILON, beta, dimension)
    return [coupled_hot_anchor(rng, 20000, EPSILON, beta, base, dimension)
            for _ in range(ensembles)]


def normalized_ess(indicator, weights):
    probability = (indicator*weights).sum()/weights.sum()
    if probability in (0., 1.):
        return 0.
    influence = weights/weights.mean()*(indicator-probability)
    ess = _ess(influence)
    if ess is None:
        return 0.
    point_variance = np.mean(influence**2)
    return min(indicator.size, ess*probability*(1-probability)/point_variance)


def labels(point, dimension):
    if dimension == 2:
        distance = np.linalg.norm(point[:, None] - EQUILIBRIA, axis=-1)
        nearest = np.argmin(distance, axis=-1)
        discovered = np.unique(nearest[distance.min(axis=-1) <= .10])
        return nearest, np.ones(len(point), dtype=bool), discovered

    core, branches, indices = classify_certified(point)
    mark = np.full(len(point), -1, dtype=int)
    mark[core] = indices
    return mark, core, np.unique(branches)


def diagnostics(dimension, runs, anchor, target, quadrature):
    rows, all_labels, core_weights, seen = [], [], [], set()
    reference_model = bistable(dimension)
    cube_mass = erf(RESIDUAL_RADIUS/(np.sqrt(2)*EPSILON))**dimension
    for sample_row, (log_z, hot_kish) in zip(runs, anchor):
        estimate = count_ensemble(sample_row, EPSILON, log_z)
        x = sample_row['positions']
        label, core, discovered = labels(x, dimension)
        weight = (np.exp(reference_model.evaluate_batch(x, EPSILON)[2])
                  if target == 'residual' else np.ones(len(x)))
        smoothed = estimate['smoothed_count']*weight.mean()
        count = (smoothed if dimension == 2 else
                 estimate['smoothed_count']*np.mean(weight*core)/cube_mass)
        core_weight = weight*core
        weight_kish = weight.mean()**2/np.mean(weight**2)
        history, ladder = sample_row['counts'], sample_row['beta']
        estimate.update(count=count, corrected_smoothed=smoothed,
                        history=history, ladder=ladder,
                        hot_kish=hot_kish, cold_kish=weight_kish,
                        step=sample_row['step'], branches=len(discovered))
        rows.append(estimate)
        all_labels.append(label)
        core_weights.append(core_weight)
        seen.update(discovered)

    marks = np.stack(all_labels)
    weights = np.stack(core_weights)
    d = dimension
    if d == 2:
        indicators = [marks == i for i in range(9)]
        truth = quadrature['probabilities'][:, 1]
    else:
        indicators = [marks == 0, marks >= 4]
        truth = np.array([comb(d, i)*2**(d-i)/3**d for i in range(d+1)])

    present = marks >= 0
    size = len(truth)
    frequencies = np.bincount(marks[present], weights[present], minlength=size)
    frequencies = frequencies/frequencies.sum()
    tv = np.abs(frequencies-truth).sum()/2
    ess = [normalized_ess(v, weights) for v in indicators]
    estimates = [row['count'] for row in rows]
    return dict(**_rates(runs), rows=rows, count=interval(estimates),
                index_or_mode_mass=frequencies, total_variation=tv,
                discovered=len(seen), indicator_ess=ess,
                cold_kish=np.mean([r['cold_kish'] for r in rows]))


@lru_cache(maxsize=4)
def fixed_anchor(beta, target):
    if target == 'residual':
        return residual_hot_2d(beta), 1.
    return np.log(tempered_normalizer(EPSILON, beta)[0]), 1.


def compare(dimension, draws, target, seed, quadrature, replicas):
    if dimension == 2:
        beta_hot = 1/max(2, (0.5/EPSILON)**2)
        fixed_anchor(beta_hot, target)

    start = process_time()
    model = bistable(dimension, target=target)
    beta = initial_ladder(model, EPSILON, replicas)
    rng = np.random.default_rng(seed)
    settings = SamplerConfig()
    settings.draws = draws
    settings.workers = 1
    settings.epsilon = EPSILON
    settings.windows = 7
    settings.seed = int(rng.integers(2**63, dtype=np.int64))
    starts = random_starts(model, (5, replicas), rng)
    fits = anchors(dimension, beta[-1], target, seed + 7760, len(starts))
    anchored = process_time()
    runs = sample(model, starts, beta, settings)
    sampled = process_time()
    row = diagnostics(dimension, runs, fits, target, quadrature)
    finished = process_time()
    row.update(target=target, seed=seed, draws=draws, replicas=replicas,
               anchor_seconds=anchored-start, sampler_seconds=sampled-anchored,
               inference_seconds=finished-sampled, cpu_seconds=finished-start)
    return row


def newton(initial):
    d = initial.shape[1]
    x = initial.copy()
    converged = np.zeros(len(x), dtype=bool)
    active = np.ones(len(x), dtype=bool)
    measure = residual if d == 2 else field
    coupling = KAPPA if d == 2 else .05
    for _ in range(40):
        ids = np.flatnonzero(active)
        if not len(ids):
            break

        pos = x[ids]
        f = measure(pos)
        norms = np.max(np.abs(f), axis=-1)
        resolved = norms <= 1e-10
        converged[ids[resolved]] = True
        active[ids[resolved]] = False
        ids, pos, f, norms = (v[~resolved] for v in (ids, pos, f, norms))
        if not len(ids):
            break

        if d == 2:
            h = np.zeros((len(pos), d, d))
            h[:, 0, 1] = h[:, 1, 0] = coupling
            h[:, np.arange(d), np.arange(d)] = A-3*pos**2
        else:
            h = jacobian(pos)
        nonsingular = np.abs(np.linalg.det(h)) > 1e-13
        active[ids[~nonsingular]] = False
        ids, pos, f, norms, h = (v[nonsingular]
                                for v in (ids, pos, f, norms, h))
        if not len(ids):
            break

        direction = np.linalg.solve(h, f[..., None])[..., 0]
        pending = np.arange(len(ids))
        for k in range(12):
            if not len(pending):
                break

            candidate = pos[pending] - 2.**-k*direction[pending]
            errors = np.max(np.abs(measure(candidate)), axis=1)
            better = errors < norms[pending]
            x[ids[pending[better]]] = candidate[better]
            pending = pending[~better]

        active[ids[pending]] = False

    return x[converged]


def newton_budget(dimension, seconds, seed):
    rng = np.random.default_rng(seed)
    start = process_time()
    discovered, attempts, roots = set(), 0, 0
    curve = []
    while process_time()-start < seconds:
        initial = rng.uniform(-1.25, 1.25, (256, dimension))
        result = newton(initial)
        _, _, found = labels(result, dimension)
        discovered.update(found)
        attempts += len(initial)
        roots += len(result)
        curve.append((process_time()-start, len(discovered)))

    return dict(cpu_seconds=process_time()-start, attempts=attempts,
                converged=roots, discovered=len(discovered), curve=curve)


def print_row(row):
    print(row['target'], row['draws'], row['count']['estimate'],
          row['round_trips'], round(row['cpu_seconds'], 3), flush=True)


def store(destination, value):
    destination.write_text(json.dumps(value, default=_json_default, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--groups', type=int, default=8)
    parser.add_argument('--sweeps', type=int, default=40000)
    parser.add_argument('--dimensions', nargs='+', type=int, choices=(2, 10),
                        default=(2, 10))
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    quadrature = finite_reference(EPSILON)
    for dimension, replicas in ((2, 8), (10, 16)):
        if dimension not in args.dimensions:
            continue

        target_count = (quadrature['normalizers'][1]/(2*np.pi*EPSILON**2)
                        if dimension == 2 else 3**dimension)
        target_rows = {}
        for target in TARGETS:
            low = min(8000, args.sweeps//2)
            lengths = (low, args.sweeps)
            pilot = [compare(dimension, n, target, 516271+dimension,
                             quadrature, replicas) for n in lengths]
            pilot_cpu = [r['cpu_seconds'] for r in pilot]
            variable = (pilot_cpu[1]-pilot_cpu[0])/(args.sweeps-low)
            variable = max(pilot_cpu[1]/(args.sweeps+20000), variable)
            coefficient = [variable, pilot_cpu[1]-variable*args.sweeps]
            target_rows[target] = dict(pilot=pilot, cost=coefficient)

        shared = target_rows['surrogate']['cost']
        seconds = np.polyval(shared, args.sweeps)
        print('dimension', dimension, 'reference', target_count, 'CPU budget',
              seconds, flush=True)
        for index in range(args.groups):
            seed = 472356 + 1653*dimension + index*712
            for target in TARGETS[index % 3:] + TARGETS[:index % 3]:
                method = target_rows[target]
                rate, fixed = method['cost']
                target_draws = (seconds-fixed)/rate
                draws = args.sweeps if target == 'surrogate' else int(
                    np.clip(target_draws, 4000, 3*args.sweeps))
                if dimension == 2:
                    # Avoid diagnostic time spikes from prime FFT lengths.
                    draws = next_fast_len(2*draws, real=True)//2

                values = compare(dimension, draws, target, seed, quadrature,
                                 replicas)
                method.setdefault('matched_cpu', []).append(values)
                print_row(values)

        for target in TARGETS[1:]:
            method = target_rows[target]
            method['matched_sweeps'] = [
                compare(dimension, args.sweeps, target, 837442+index*1637,
                        quadrature, replicas) for index in range(args.groups)]

        baseline = target_rows['surrogate']['matched_cpu']
        target_rows['surrogate']['matched_sweeps'] = baseline
        seconds = np.median([r['cpu_seconds'] for r in baseline])
        newton_rows = [newton_budget(dimension, seconds, 76294+i*19)
                       for i in range(args.groups)]
        results = dict(dimension=dimension, reference=target_count,
                       baseline_seconds=seconds, results=target_rows,
                       newton=newton_rows)
        store(args.output/f'd{dimension}.json', results)


if __name__ == '__main__':
    main()
