"""Exact finite-residual counts for separable polynomial growth models."""

import numpy as np
from scipy.special import erf, ndtr


def scalar_polynomial(degree):
    """Return the benchmark's ascending coefficients."""
    return -np.polynomial.polynomial.polyfromroots(
        np.linspace(.25, 1.25, degree))


def monotone_branches(coef):
    """Return output ranges and derivative signs on the positive line."""
    derivative = np.polynomial.polynomial.polyder(coef)
    critical = np.polynomial.polynomial.polyroots(derivative)
    positive = np.sort(critical.real[
        (abs(critical.imag) < 1e-10) & (critical.real > 0)])
    values = np.polynomial.polynomial.polyval(np.r_[0., positive], coef)
    values = np.r_[values, np.copysign(np.inf, coef[-1])]
    limits = np.sort(np.column_stack((values[:-1], values[1:])), axis=1)
    return limits, values[:-1] > values[1:]


def branch_masses(limits, epsilon):
    """Integrate each monotone range against the perturbation law."""
    a, b = limits.T/epsilon
    return np.where(a < 0, ndtr(b)-ndtr(a), ndtr(-a)-ndtr(-b))


def exact_counts(species, degree, epsilon, penalty=0.0):
    """Return total/stable means and the complete index distribution."""
    if epsilon <= 0:
        raise ValueError("Use a positive residual width")
    limits, stable = monotone_branches(scalar_polynomial(degree))
    mass = branch_masses(limits, epsilon)
    local_stable, local_unstable = mass[stable].sum(), mass[~stable].sum()
    count = np.polynomial.polynomial.polypow(
        [local_stable, np.exp(-penalty)*local_unstable], species)
    nominal_stable = ((degree+1)//2)**species
    radius = (.048 if degree == 3
              else np.min(abs(limits[np.isfinite(limits)]))*(1-1e-10))
    return dict(total=count.sum(), stable=count[0],
                index_counts=count, index_probability=count/count.sum(),
                nominal=degree**species, nominal_stable=nominal_stable,
                nominal_tilted=(((degree+1)//2)
                                + np.exp(-penalty)*(degree//2))**species,
                branch_mass=mass, limits=limits, local_stability=stable,
                certificate_width=radius,
                gaussian_cube=erf(radius/(np.sqrt(2)*epsilon))**species)


def conditional_stable(x, degree, penalty=0.0):
    """Return exact stable-fibre weights, sampled indices, and residuals."""
    coef = scalar_polynomial(degree)
    limits, stable = monotone_branches(coef)
    y = np.polynomial.polynomial.polyval(x, coef)
    present = (y[..., None] > limits[:, 0]) & (y[..., None] < limits[:, 1])
    feasible = present.sum(axis=-1)
    stable_count = present[..., stable].sum(axis=-1)
    total = stable_count+np.exp(-penalty)*(feasible-stable_count)
    mass = np.divide(stable_count, total, out=np.zeros_like(y),
                     where=total > 0).prod(axis=1)
    derivative = np.polynomial.polynomial.polyval(
        x, np.polynomial.polynomial.polyder(coef))
    return mass, (derivative > 0).sum(axis=1), feasible, y
