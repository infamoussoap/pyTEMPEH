"""Conditional coarea importance sampling in Newton-centered label cells."""

import numpy as np
from scipy.special import logsumexp, ndtr, ndtri

from .coupled_label_bound import FOLD, inside_label
from .reduction import newton


def label_proposal(rng, size, modules, outer_weight, centers=None):
    """Draw a discrete cell and return its exact mixture weight."""
    if centers is None:
        labels = rng.integers(-1, 2, size=(size, modules))
    else:
        centers = np.asarray(centers)
        selected = rng.choice(centers, size=size)
        labels = rng.choice([-1, 1], size=(size, modules))
        labels[rng.uniform(size=labels.shape) < selected[:, None]] = 0

    outer = rng.uniform(size=size) < outer_weight
    labels[outer] = rng.choice([-1, 1], size=(outer.sum(), modules))
    log_base = np.log1p(-outer_weight) - modules * np.log(3.)
    log_mass = np.full(size, log_base)

    if centers is not None:
        central = np.sum(labels == 0, axis=1)[:, None]
        components = (central * np.log(centers)
                      + (modules - central) * np.log((1 - centers) / 2))
        log_mass = (logsumexp(components, axis=1) - np.log(len(centers))
                    + np.log1p(-outer_weight))

    if outer_weight:
        log_outer = np.log(outer_weight) - modules * np.log(2.)
        only_outer = np.all(labels != 0, axis=1)
        log_mass[only_outer] = np.logaddexp(log_mass[only_outer], log_outer)

    return labels, log_mass


def bounds(label):
    lo = np.where(label == -1, -np.inf, np.where(label == 0, -FOLD, FOLD))
    hi = np.where(label == 1, np.inf, np.where(label == 0, FOLD, -FOLD))
    return lo, hi


def truncated_normal(x, mean, scale, lo, hi, draw=False):
    """Return a truncated Gaussian log density or its inverse-CDF draw."""
    a = ndtr((lo - mean) / scale)
    b = ndtr((hi - mean) / scale)

    if draw:
        probability = np.clip(a + x * (b - a), np.nextafter(0., 1.),
                              np.nextafter(1., 0.))
        return mean + scale * ndtri(probability)

    return (-.5 * ((x - mean) / scale)**2 - np.log(scale * (b - a))
            - .5 * np.log(2 * np.pi))


def initial_centers(system, labels):
    lo, hi = bounds(labels)
    seeds = labels.astype(float)
    adjusted = seeds - system.value(seeds) / (1 - 3 * seeds**2)
    centered, state, calls = newton(system, adjusted, 25)
    matches = (state == 1) & inside_label(centered, labels)
    center = np.where(matches[:, None], centered, adjusted)
    center = np.clip(center, lo + 1e-5, hi - 1e-5)
    return center, matches, calls


def cubic_value(x, a, b, c):
    finite = np.isfinite(x)
    point = np.where(finite, x, 0.)
    return np.where(finite, c + point * (b - a * point**2), -x)


def cubic_intervals(lo, hi, a, b, c, sigma):
    """Return monotone pieces and their Gaussian residual-image masses."""
    turn = np.sqrt(np.maximum(0, b / (3 * a)))
    breakpoints = np.column_stack((lo, np.clip(-turn, lo, hi),
                                  np.clip(turn, lo, hi), hi))
    endpoint = cubic_value(breakpoints, a, b[:, None], c[:, None]) / sigma
    low = np.minimum(endpoint[:, :-1], endpoint[:, 1:])
    high = np.maximum(endpoint[:, :-1], endpoint[:, 1:])
    flipped = low >= 0
    image_left = np.where(flipped, -high, low)
    image_right = np.where(flipped, -low, high)
    base = ndtr(image_left)
    mass = ndtr(image_right) - base
    increasing = endpoint[:, 1:] >= endpoint[:, :-1]
    return breakpoints, base, mass, flipped, increasing


def cubic_draw(a, b, c, sigma, interval, rng):
    """Draw a scalar by inversion within an independently selected piece."""
    breakpoints, base, mass, flipped, increasing = interval
    cumulative = np.cumsum(mass, axis=1)
    u = rng.uniform(size=len(b)) * cumulative[:, -1]
    choice = np.minimum(np.sum(u[:, None] >= cumulative, axis=1), 2)
    i = np.arange(len(b))
    probability = base[i, choice] + rng.uniform(size=len(b)) * mass[i, choice]
    probability = np.clip(probability, np.nextafter(0., 1.),
                          np.nextafter(1., 0.))
    target = sigma * ndtri(probability) * np.where(flipped[i, choice], -1, 1)
    is_increasing = increasing[i, choice]
    root_bound = 1 + np.maximum(abs(b), abs(c - target)) / a
    lo = np.maximum(breakpoints[i, choice], -root_bound)
    hi = np.minimum(breakpoints[i, choice + 1], root_bound)

    for _ in range(42):
        middle = (lo + hi) / 2
        move = (cubic_value(middle, a, b, c) < target) == is_increasing
        lo = np.where(move, middle, lo)
        hi = np.where(move, hi, middle)

    return (lo + hi) / 2


def graph_order(adjacency):
    """Reveal the next vertex with the most already revealed neighbors."""
    left = np.ones(len(adjacency), dtype=bool)
    revealed = np.zeros(len(adjacency))
    order = []

    for _ in adjacency:
        i = int(np.argmax(np.where(left, revealed, -1)))
        left[i] = False
        revealed += adjacency[i]
        order.append(i)

    return order


def triangular_proposal(system, labels, rng, sigma, broad_weight, order,
                        free=False):
    """Draw scalar cubic coarea laws conditional on earlier coordinates."""
    center, matches, calls = initial_centers(system, labels)
    lo, hi = bounds(labels)
    if free:
        lo.fill(-np.inf)
        hi.fill(np.inf)

    point = center.copy()
    off_linear = system.linear - np.diag(np.diag(system.linear))
    off_cubic = system.cubic - np.diag(np.diag(system.cubic))
    nonlinear = 1 - np.diag(system.cubic)
    intercept = system.h + center @ off_linear.T
    slope = np.diag(system.linear) + system.offset + center**2 @ off_cubic.T
    log_density = np.zeros(len(labels))

    for i in order:
        a, b, c = nonlinear[i], slope[:, i], intercept[:, i]
        low, high = lo[:, i], hi[:, i]
        interval = cubic_intervals(low, high, a, b, c, sigma)
        normalizer = interval[2].sum(axis=1)
        main = (1 - broad_weight) * (normalizer > 1e-12)
        local = rng.uniform(size=len(b)) < main
        broad = labels[:, i].astype(float)
        width = np.ones(len(b)) if free else np.where(broad == 0, .4, .5)
        drawn = truncated_normal(rng.uniform(size=len(b)), broad, width,
                                 low, high, draw=True)

        if local.any():
            restricted = tuple(item[local] for item in interval)
            drawn[local] = cubic_draw(a, b[local], c[local], sigma,
                                      restricted, rng)

        density = truncated_normal(drawn, broad, width, low, high)
        value = cubic_value(drawn, a, b, c)
        derivative = abs(b - 3 * a * drawn**2)
        with np.errstate(divide="ignore", invalid="ignore"):
            alternative = (-.5 * (value / sigma)**2 + np.log(derivative)
                           - np.log(sigma * np.sqrt(2 * np.pi) * normalizer)
                           + np.log(main))

        log_density += np.logaddexp(np.where(main > 0, alternative, -np.inf),
                                    density + np.log1p(-main))
        diff = drawn - point[:, i]
        intercept += diff[:, None] * off_linear[:, i]
        slope += (diff * (drawn + point[:, i]))[:, None] * off_cubic[:, i]
        point[:, i] = drawn

    return point, log_density, matches, calls


def score(log_weights, mask=None):
    """Return the mean, Kish ESS and maximum weight contribution."""
    included = log_weights if mask is None else log_weights[mask]
    values = included[np.isfinite(included)]
    if not len(values):
        return {"estimate": 0., "ess": 0., "max_share": 0., "hits": 0}

    total = logsumexp(values)
    return {"estimate": float(np.exp(total - np.log(len(log_weights)))),
            "ess": float(np.exp(2 * total - logsumexp(2 * values))),
            "max_share": float(np.exp(values.max() - total)),
            "hits": len(values)}


def summarize(panel, category):
    values = np.asarray([row[category]["estimate"] for row in panel])
    se = values.std(ddof=1) / np.sqrt(len(panel))
    largest = max(row[category]["max_share"] for row in panel)
    return {"mean": values.mean(), "se": se,
            "smallest_ess": min(row[category]["ess"] for row in panel),
            "largest_weight_share": largest}
