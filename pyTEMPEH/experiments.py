"""Counting anchors, reference comparisons, and equilibrium observables."""

from functools import lru_cache
from math import comb, lgamma

import numpy as np
from scipy.optimize import root
from scipy.special import erf, stdtrit

from .bistable_reference import EQUILIBRIA, MODES, determinant
from .equilibrium_counting import stepping_stones
from .models import cycles, incidence
from .periodic_chain import (RESIDUAL_RADIUS, classify_certified,
                             coupled_hot_anchor, independent_hot_mass)
from .reference import finite_reference, tempered_normalizer


_hot_quad = lru_cache(maxsize=16)(tempered_normalizer)


def interval(values):
    """Return an across-ensemble mean and Student interval."""
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if len(values) < 2:
        return dict(estimate=mean, interval_95=None)
    mcse = values.std(ddof=1)/np.sqrt(len(values))
    radius = stdtrit(len(values)-1, 0.975)*mcse
    return dict(estimate=mean, interval_95=[mean-radius, mean+radius])


def count_ensemble(result, epsilon, log_anchor):
    """Estimate a cold normalizer and its Gaussian-residual count.

    Parameters
    ----------
    result : dict
        One ensemble result from sample().
    epsilon, log_anchor : float
        Cold residual scale and known or estimated hot log normalizer.

    Returns
    -------
    row : dict
        Normalizer, smoothed count, and stepping-stone diagnostics.
    """
    beta, energy = result["beta"][::-1], result["energies"][:, ::-1]
    ratios, overlap = stepping_stones(beta, energy)
    log_z = log_anchor + ratios.sum()
    log_residual_volume = result["positions"].shape[1]*np.log(
        np.sqrt(2*np.pi)*epsilon)
    return dict(log_hot_normalizer=log_anchor, log_cold_normalizer=log_z,
                smoothed_count=np.exp(log_z-log_residual_volume),
                min_stone_kish=float(overlap.min()),
                log_stone_ratios=ratios, stone_kish=overlap)


def _rates(results):
    counts = [result["counts"] for result in results]
    proposals = np.sum([count["proposed"] for count in counts], axis=0)
    accepted = np.sum([count["accepted"] for count in counts], axis=0)
    swaps = np.sum([count["swaps_accepted"] for count in counts], axis=0)
    attempts = np.sum([count["swaps_proposed"] for count in counts], axis=0)
    return dict(cold_acceptance=accepted[0]/proposals[0],
                swap_acceptance=[a/n if n else None
                                 for a, n in zip(swaps, attempts)],
                round_trips=sum(count["round_trips"] for count in counts))


def _ess(indicator):
    chains, draws = indicator.shape
    if draws < 3:
        return None
    within = indicator.var(axis=1, ddof=1).mean()
    if within == 0:
        return None
    variance = within
    if chains > 1:
        variance = (draws - 1)/draws*within + indicator.mean(1).var(ddof=1)

    centered = indicator - indicator.mean(1, keepdims=True)
    spectrum = np.fft.rfft(centered, n=2*draws, axis=1)
    cov = np.fft.irfft(abs(spectrum)**2, axis=1)[:, :draws].mean(0)/draws
    rho = 1 - (within-cov)/variance
    rho[0] = 1
    pairs = rho[:draws - draws % 2].reshape(-1, 2).sum(1)
    stop = np.flatnonzero(pairs <= 0)
    if stop.size:
        pairs = pairs[:stop[0]]
    return chains*draws/max(1, 2*np.minimum.accumulate(pairs).sum() - 1)


def bistable_summary(results, epsilon, *, sampling_wall_time=None):
    """Compare a 2D run with finite-scale quadrature and nine exact roots."""
    finite = finite_reference(epsilon)
    rows, labels = [], []
    for result in results:
        log_anchor = np.log(_hot_quad(epsilon, float(result["beta"][-1]))[0])
        row = count_ensemble(result, epsilon, log_anchor)
        x = result["positions"]
        distances = np.linalg.norm(x[:, None] - EQUILIBRIA, axis=-1)
        label = np.argmin(distances, axis=1)
        labels.append(label)
        signs = determinant(x) > 0
        row["sign_switches"] = np.count_nonzero(signs[1:] != signs[:-1])
        row["mode_switches"] = np.count_nonzero(label[1:] != label[:-1])
        row["roots_within_radius"] = np.count_nonzero(
            (distances <= 0.10).any(axis=0))
        rows.append(row)

    labels = np.stack(labels)
    estimates = np.bincount(labels.ravel(), minlength=len(MODES))/labels.size
    truth = finite["probabilities"][:, 1]
    reference = finite["normalizers"][1]/(2*np.pi*epsilon**2)
    ess = [_ess(labels == i) for i in range(len(MODES))]
    rates = (None if sampling_wall_time is None else
             [x/sampling_wall_time if x is not None else None for x in ess])
    count = interval([row["smoothed_count"] for row in rows])
    return dict(**_rates(results), exact_count=9, finite_reference=reference,
                smoothed_count=count,
                mode_mass_tv=0.5*np.abs(estimates-truth).sum(),
                modes=dict(zip(MODES, estimates)), reference_modes=dict(
                    zip(MODES, truth)), indicator_ess=dict(zip(MODES, ess)),
                indicator_end_to_end_ess_per_second=(dict(zip(MODES, rates))
                                                     if rates else None),
                ensembles=rows)


def periodic_summary(results, epsilon, rng, anchor_draws=20000):
    """Count periodic-chain roots using the certified residual cube."""
    d = results[0]["positions"].shape[1]
    beta_hot = results[0]["beta"][-1]
    log_base = independent_hot_mass(epsilon, beta_hot, d)
    gaussian_cube = erf(RESIDUAL_RADIUS/(np.sqrt(2)*epsilon))**d
    rows, codes = [], set()
    hist = np.zeros(d+1, dtype=np.int64)
    reference = np.array([comb(d, i)*2**(d-i) for i in range(d+1)])/3**d
    for result in results:
        log_hot, overlap = coupled_hot_anchor(
            rng, anchor_draws, epsilon, beta_hot, log_base, d)
        row = count_ensemble(result, epsilon, log_hot)
        certified, branches, indices = classify_certified(result["positions"])
        fraction = certified.mean()
        hist += np.bincount(indices, minlength=d+1)
        codes.update(np.unique(branches))
        corrected = row["smoothed_count"]*fraction/gaussian_cube
        row.update(certified_count=corrected,
                   certified_fraction=fraction, anchor_kish=overlap)
        rows.append(row)

    distribution = hist/hist.sum() if hist.sum() else None
    finite = interval([row["smoothed_count"] for row in rows])
    count = (interval([row["certified_count"] for row in rows])
             if hist.sum() else None)
    tv = (0.5*np.abs(distribution-reference).sum()
          if distribution is not None else None)
    return dict(**_rates(results), exact_count=3**d, certified_count=count,
                smoothed_count=finite, certified_draws=hist.sum(),
                distinct_branches=len(codes), index_tv=tv,
                index_distribution=distribution, reference_index=reference,
                gaussian_cube_probability=gaussian_cube, ensembles=rows)


def _wrap(angles):
    return (angles + np.pi) % (2*np.pi) - np.pi


def _winding(positions, incidence_matrix, cycle_matrix):
    differences = _wrap(positions @ incidence_matrix)
    return np.rint(differences @ cycle_matrix.T / (2*np.pi)).astype(int)


def _record_index(jac):
    values = np.linalg.eigvals(jac)
    cutoff = 1e-8*np.max(np.abs(values))
    if (not np.all(np.isfinite(values))
            or np.min(np.abs(values.real)) <= cutoff):
        return None
    return np.count_nonzero(values.real > 0)


def _refine(model, start):
    def equations(x):
        return model.residual_jacobian(x)

    polished = root(equations, start, jac=True)
    if not np.isfinite(polished.x).all():
        return None, None
    residual, jac = equations(polished.x)
    if (not np.isfinite(residual).all() or not np.isfinite(jac).all()
            or np.linalg.norm(residual, ord=np.inf) > 1e-8):
        return None, None
    return polished.x, jac


def _polish_kuramoto(model, positions, B, cycle_matrix):
    indices, windings, roots = [], [], set()
    for x in positions:
        y, _ = _refine(model, x)
        if y is None or np.max(np.abs(_wrap(y-x))) > 0.5:
            continue

        # Use the reduced Laplacian for inertia, including when the
        # sampling residual was represented in an orthonormal basis.
        phases, weights = B
        stiffness = weights*np.cos(y @ phases)
        laplacian = -(phases*stiffness) @ phases.T
        index = _record_index(laplacian)
        if index is None:
            continue
        indices.append(index)
        winding = _winding(y, phases, cycle_matrix)
        windings.append(tuple(winding))
        roots.add(tuple(np.round(np.r_[np.cos(y), np.sin(y)], 7)))
    return indices, windings, roots


def _polish_ecology(model, positions, degree):
    indices, roots = [], set()
    for z in positions:
        y, jac = _refine(model, z)
        if y is None or np.max(np.abs(y-z)) > 0.1:
            continue
        z0 = 1 - y.sum()
        if z0 <= 1e-9 or np.any(y <= 0):
            continue

        residual, _ = model.residual_jacobian(y)
        if np.max(np.abs(residual)) > 1e-7*z0**degree:
            continue
        # This matrix is the ecological Jacobian times the positive z0**p.
        matrix = y[:, None]*(jac @ (np.eye(len(y))-y[:, None]))
        index = _record_index(matrix)
        if index is None:
            continue
        indices.append(index)
        roots.add(tuple(np.round(np.log(y/z0), 7)))
    return indices, roots


def _record_classes(row, indices, checked, dimension):
    hist = np.bincount(indices, minlength=dimension+1)
    if checked:
        resolved = len(indices)/checked
        stable = hist[0]/checked
        row["stable_count_resolved_draws"] = row["smoothed_count"]*stable
        row["stable_fraction_resolved_draws"] = stable
        row["resolved_fraction"] = resolved
    row["checked"] = checked
    row["instability_histogram"] = hist
    return hist


def _tree_smoothed_count(B, flow, weights, epsilon, orthonormal, rng):
    d = len(flow)
    draws = 65536
    noise = rng.normal(0, epsilon, size=(draws, d + int(orthonormal)))
    if orthonormal:
        noise -= noise.mean(axis=1, keepdims=True)
        noise = noise[:, :-1]
    perturbed = flow + np.linalg.solve(B, noise.T).T
    fraction = np.mean(np.all(np.abs(perturbed) < weights, axis=1))
    scale = 2**d
    return scale*fraction, scale*np.sqrt(fraction*(1-fraction)/draws)


def kuramoto_summary(results, epsilon, model, frequencies, edges, weights,
                     polish_stride=10, *, orthonormal=False, rng=None):
    """Estimate network counts, winding statistics and instability classes."""
    n = len(frequencies)
    B = incidence(n, edges)[:-1]
    log_hot = (n-1)*np.log(2*np.pi)
    cycle_matrix = cycles(n, edges)
    tree = len(edges) == n-1
    flow = np.linalg.solve(B, frequencies[:-1]) if tree else None
    feasible = tree and np.all(np.abs(flow) < weights)
    regular = tree and not np.any(np.isclose(np.abs(flow), weights, atol=0))
    if feasible and regular:
        exact = 2**(n-1)
        stable_exact = 1
    elif tree and regular:
        exact = stable_exact = 0
    else:
        exact = stable_exact = None

    reference, reference_mcse = None, None
    if tree:
        if rng is None:
            rng = np.random.default_rng(0)
        reference, reference_mcse = _tree_smoothed_count(
            B, flow, weights, epsilon, orthonormal, rng)

    rows, roots, winding_counts, stable_winding = [], set(), {}, {}
    hist = np.zeros(n, dtype=np.int64)
    for result in results:
        row = count_ensemble(result, epsilon, log_hot)
        positions = result["positions"]
        sampled_windings = _winding(positions, B, cycle_matrix)
        for winding in map(tuple, sampled_windings):
            winding_counts[winding] = winding_counts.get(winding, 0) + 1

        if feasible and regular:
            branches = np.cos(positions @ B) < 0
            indices = branches.sum(axis=1)
            roots.update(map(tuple, np.unique(branches, axis=0)))
            checked = len(positions)
            stable_draws = np.sum(indices == 0)
            stable_winding[()] = stable_winding.get((), 0) + stable_draws
        else:
            candidates = positions[::polish_stride]
            indices, windings, found = _polish_kuramoto(
                model, candidates, (B, weights), cycle_matrix)
            for index, winding in zip(indices, windings):
                if index == 0:
                    stable_winding[winding] = stable_winding.get(winding, 0)+1
            checked = len(candidates)
            roots.update(found)

        hist += _record_classes(row, np.asarray(indices, dtype=int), checked,
                                model.dimension)
        rows.append(row)

    index_reference = [comb(n-1, i)/exact for i in range(n)] if exact else None
    stable = interval([row["stable_count_resolved_draws"] for row in rows])
    count = interval([row["smoothed_count"] for row in rows])
    return dict(**_rates(results), exact_count=exact,
                exact_stable=stable_exact, finite_reference=reference,
                finite_reference_mcse=reference_mcse, smoothed_count=count,
                stable_count_resolved_draws=stable, distinct_roots=len(roots),
                index_histogram=hist, reference_index=index_reference,
                winding_draws=[dict(winding=list(q), draws=v)
                               for q, v in sorted(winding_counts.items())],
                stable_winding_resolved=[dict(winding=list(q), draws=v)
                                         for q, v in sorted(
                                             stable_winding.items())],
                ensembles=rows)


def ecology_summary(results, epsilon, model, degree, family, polish_stride=10):
    """Estimate full-coexistence counts and classify refined positive roots."""
    n = model.dimension
    log_hot = -lgamma(n+1)
    rows, roots = [], set()
    hist = np.zeros(n+1, dtype=np.int64)
    for result in results:
        row = count_ensemble(result, epsilon, log_hot)
        candidates = result["positions"][::polish_stride]
        indices, found = _polish_ecology(model, candidates, degree)
        roots.update(found)
        hist += _record_classes(row, np.asarray(indices, dtype=int),
                                len(candidates), n)
        rows.append(row)

    exact = degree**n if family == "separable" else None
    stable_exact = ((degree + 1)//2)**n if family == "separable" else None
    expected = (np.sqrt(degree)/2)**n if family == "kostlan" else None
    count = interval([row["smoothed_count"] for row in rows])
    stable = interval([row["stable_count_resolved_draws"] for row in rows])
    return dict(**_rates(results), exact_count=exact,
                exact_stable=stable_exact,
                kostlan_expected_positive_count=expected,
                smoothed_count=count, stable_count_resolved_draws=stable,
                distinct_roots=len(roots), index_histogram=hist,
                ensembles=rows)
