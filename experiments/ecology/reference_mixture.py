"""Normalized pair-mixture references for full-dimensional ecology bridges."""

import numpy as np
from scipy.special import logsumexp

from pyTEMPEH import _native


class GaussianPairMixture:
    """A normalized product of bivariate Gaussian mixtures in log abundance."""

    def __init__(self, means, factors, weights):
        self.modules = len(means)
        self.means, self.factors = np.asarray(means), np.asarray(factors)
        self.weights = weights/np.sum(weights)

    def draw(self, shape, rng):
        """Draw exact base-law chart coordinates."""
        index = rng.choice(len(self.weights), size=(*shape, self.modules),
                           p=self.weights)
        means = self.means[np.arange(self.modules), index]
        factors = self.factors[np.arange(self.modules), index]
        noise = rng.normal(size=means.shape)
        values = means+np.einsum("...ij,...j->...i", factors, noise)
        return values.reshape((*shape, 2*self.modules))

    def log_density(self, chart):
        """Evaluate the normalized product reference in log coordinates."""
        parts = np.reshape(chart, (*chart.shape[:-1], self.modules, 2))
        difference = parts[..., :, None, :]-self.means
        a = difference[..., 0]/self.factors[..., 0, 0]
        b = (difference[..., 1]-self.factors[..., 1, 0]*a)
        b /= self.factors[..., 1, 1]
        logdet = np.log(self.factors[..., 0, 0]*self.factors[..., 1, 1])
        value = -.5*(a*a+b*b)-logdet-np.log(2*np.pi)+np.log(self.weights)
        return logsumexp(value, axis=-1).sum(axis=-1)

    def bind(self, model):
        return _native.simplex_mixture_anchor(
            model, self.means, self.factors, self.weights)


class PairReference(GaussianPairMixture):
    """Prior branch locations from uncoupled contrasts and module totals."""

    def __init__(self, totals, epsilon, coupling=0., spread=1., penalty=0.,
                 pressure_width=None, defensive=.07):
        weights = np.r_[np.full(3, (1-defensive)/3), defensive]
        weights[1] *= np.exp(np.clip(-penalty, np.log(.18), np.log(10.)))
        means = np.empty((len(totals), 4, 2))
        factors = np.zeros((len(totals), 4, 2, 2))
        if pressure_width is None:
            pressure_width = np.full(len(totals), max(.007, epsilon*.15))

        for i, total in enumerate(totals):
            magnitude = min(.99, total-.16)
            contrasts = (-magnitude, 0., magnitude)
            for j, contrast in enumerate(contrasts):
                x = (total+contrast*np.array([1., -1.]))/2
                means[i, j] = np.log(x)
                chart = np.array([[x[0], x[1]], [x[0], -x[1]]])
                local_d = max(.09, .48*coupling,
                              epsilon*1.6/max(.65, abs(1-3*contrast**2)))
                widths = np.diag([pressure_width[i], local_d])
                cov = np.linalg.solve(chart, widths)
                factors[i, j] = np.linalg.cholesky(cov @ cov.T)

            means[i, 3] = np.log(total/2)
            factors[i, 3] = .85*np.eye(2)

        super().__init__(means, factors*spread, weights)


def module_reference(instance, epsilon, penalty, spread, correlation=0.,
                     pressure_matched=False):
    """Construct a product mixture from pressures and uncoupled branches."""
    m = instance.m
    cross = instance.pressure_response
    coupling = instance.gamma*instance.theta
    totals = instance.s0-coupling*cross @ np.full(m, .55)
    if not pressure_matched:
        return PairReference(totals, epsilon, instance.gamma, spread, penalty)

    inverse = np.linalg.solve(instance.M, np.eye(m))
    pressure = epsilon*np.sqrt((1+correlation)/2)
    response = 1.35*pressure*np.linalg.norm(inverse, axis=1)
    shift = .45*coupling*np.sum(abs(cross), axis=1)
    width = np.maximum(.003, np.hypot(response, shift))
    contrast = epsilon*np.sqrt(1-correlation)
    return PairReference(totals, contrast, instance.gamma, spread, penalty,
                         width, min(.07, .35/m))


def local_root_reference(model, roots, epsilon, spread):
    """Build the two-species validation anchor from nominal root locations."""
    roots = np.asarray(roots)
    if roots.ndim != 2 or roots.shape[1] != 2 or np.min(roots) <= 0:
        raise ValueError("Supply positive roots of a two-species system")

    means = np.log(roots)
    factors = []
    for x in roots:
        z = x/(1+x.sum())
        _, jac = model.residual_jacobian(z)
        chart = np.diag(z)-np.outer(z, z)
        _, singular, v = np.linalg.svd(jac @ chart)
        width = np.clip(epsilon*spread/singular, 1e-7, 1.5)
        cov = (v.T*width**2) @ v
        factors.append(np.linalg.cholesky(cov))

    means = np.vstack((means, np.median(means, axis=0)))
    factors = np.stack((*factors, 1.75*np.eye(2)))
    weights = np.r_[np.full(len(roots), .96/len(roots)), .04]
    return GaussianPairMixture(means[None], factors[None], weights)
