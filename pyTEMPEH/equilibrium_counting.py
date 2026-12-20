"""Stepping-stone normalizers and smoothed equilibrium counts."""

import numpy as np
from scipy.special import logsumexp, stdtrit

from .bistable_reference import EQUILIBRIA
from .reference import tempered_normalizer


def counting_reference(epsilon, beta_hot, finite):
    hot, hot_error = tempered_normalizer(epsilon, beta_hot)
    cold_check, cold_error = tempered_normalizer(epsilon, 1.0)
    cold = finite["normalizers"][1]
    agreement = abs(cold_check / cold - 1)
    if agreement > 2e-7:
        raise ValueError("Independent quadratures disagree at the cold rung")

    gaussian_volume = (np.sqrt(2*np.pi)*epsilon)**EQUILIBRIA.shape[1]
    count = cold / gaussian_volume
    truth = len(EQUILIBRIA)
    return dict(beta_hot=beta_hot, z_hot_quadrature=hot,
                z_hot_refinement_error=hot_error, z_cold_quadrature=cold,
                z_cold_quadrature_disagreement=agreement,
                z_cold_refinement_error=cold_error,
                gaussian_volume=gaussian_volume, finite_epsilon_count=count,
                true_count=truth, smoothing_bias=count - truth)


def stepping_stones(beta, energy):
    """ Estimate adjacent normalizer ratios, from hottest to coldest.

        Parameters
        ----------
        beta : (K,) np.ndarray
            Strictly increasing nonnegative inverse temperatures.
        energy : (N, K) np.ndarray
            Untempered corrected energies at each rung over N draws.

        Returns
        -------
        log_ratios, kish_fractions : (K-1,) np.ndarray
            Log normalizer ratios and importance-weight concentration
            diagnostics. Kish fractions exclude serial dependence.
    """
    beta, energy = np.asarray(beta), np.asarray(energy)
    if (beta.ndim != 1 or beta.size < 2 or energy.ndim != 2
            or energy.shape[1] != beta.size or energy.shape[0] == 0):
        raise ValueError("Use an (N, K) energy array for K >= 2 temperatures")

    gaps = np.diff(beta)
    if (not np.all(np.isfinite(beta)) or beta[0] < 0 or np.any(gaps <= 0)
            or not np.all(np.isfinite(energy[:, 1:]))
            or np.any(np.isnan(energy[:, 0]) | np.isneginf(energy[:, 0]))
            or (beta[0] > 0 and np.any(np.isposinf(energy[:, 0])))):
        raise ValueError("Use increasing beta and valid rung energies")

    log_weights = -energy[:, :-1] * gaps
    log_sum = logsumexp(log_weights, axis=0)
    if not np.all(np.isfinite(log_sum)):
        raise ValueError("An adjacent rung received no finite normalizer weight")
    log_n = np.log(energy.shape[0])
    kish = 2*log_sum - logsumexp(2*log_weights, axis=0) - log_n
    return log_sum - log_n, np.exp(np.minimum(0, kish))


def count_chain(beta, energy, reference, metadata):
    log_ratios, kish = stepping_stones(beta, energy)
    if (not np.isclose(beta[0], reference["beta_hot"], rtol=1e-12, atol=0)
            or beta[-1] != 1.0):
        raise ValueError("Run from the quadrature anchor to beta=1")

    log_z = np.log(reference["z_hot_quadrature"]) + log_ratios.sum()
    estimate = np.exp(log_z)
    count = estimate / reference["gaussian_volume"]
    finite_count = reference["finite_epsilon_count"]
    row = dict(metadata, draws=len(energy), log_z_estimate=log_z,
               z_estimate=estimate, count_estimate=count,
               count_estimation_error=count - finite_count,
               min_stone_kish_fraction=kish.min())

    stones = [dict(metadata, stone=i + 1, beta_source=beta[i],
                   beta_destination=beta[i+1], log_ratio=log_ratio,
                   kish_fraction=kish[i])
              for i, log_ratio in enumerate(log_ratios)]
    return row, stones


def summarize_counts(rows, reference, metadata):
    log_z = np.array([row["log_z_estimate"] for row in rows])
    n = len(log_z)
    z = np.exp(logsumexp(log_z) - np.log(n))
    scale = reference["gaussian_volume"]
    count = z / scale
    finite_count = reference["finite_epsilon_count"]

    mcse, low, high = None, None, None
    if n > 1:
        counts = np.exp(log_z) / scale
        mcse = counts.std(ddof=1) / np.sqrt(n)
        span = stdtrit(n - 1, 0.975) * mcse
        low, high = count - span, count + span

    relative_error = z / reference["z_cold_quadrature"] - 1
    min_kish = min(row["min_stone_kish_fraction"] for row in rows)
    estimation_error = count - finite_count
    total_error = count - reference["true_count"]
    return dict(metadata, **reference, chains=n,
                draws_per_chain=rows[0]["draws"], z_estimate=z,
                z_relative_error=relative_error, count_estimate=count,
                count_mcse=mcse, count_ci_low=low,
                count_ci_high=high, count_estimation_error=estimation_error,
                count_total_error=total_error,
                min_stone_kish_fraction=min_kish)
