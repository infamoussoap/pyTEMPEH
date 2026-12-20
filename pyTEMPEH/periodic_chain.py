"""A periodic bistable chain with a certified equilibrium count."""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import root
from scipy.special import logsumexp


DIMENSION = 10
MAX_CODE_DIMENSION = 39
COUPLING = 0.05
ROOT_COUNT = 3**DIMENSION
RESIDUAL_RADIUS = 0.208
HOT_BOX = 2.5


def laplacian(x, xp):
    return xp.roll(x, 1, axis=-1) - 2*x + xp.roll(x, -1, axis=-1)


def field(x, coupling=COUPLING, xp=np):
    return x - x**3 + coupling*laplacian(x, xp)


def jacobian(x, coupling=COUPLING, xp=np):
    eye = xp.eye(x.shape[-1], dtype=x.dtype)
    diagonal = (1 - 3*x**2 - 2*coupling)[..., None, :] * eye
    return diagonal + coupling*(xp.roll(eye, 1, 0) + xp.roll(eye, -1, 0))


def branch_symbols(x):
    return np.searchsorted([-0.55, 0.55], x)


def classify_certified(x):
    """ Map cold draws in the certified residual cube to branch codes.

        Parameters
        ----------
        x : (N, d) np.ndarray
            Retained cold positions for a chain of dimension d.

        Returns
        -------
        certified : (N,) np.ndarray
            Boolean indicators of the certified residual cube.
        codes, indices : (M,) np.ndarray
            Base-three root labels and counts of unstable directions
            for the M certified draws.
    """
    certified = np.max(np.abs(field(x)), axis=1) <= RESIDUAL_RADIUS
    local = x[certified]
    amplitude = np.abs(local)
    in_box = (amplitude <= 0.5) | ((amplitude >= 0.6) & (amplitude <= 1.15))
    if not in_box.all():
        raise ValueError("A certified residual was outside all branch boxes")

    symbols = branch_symbols(local)
    codes = symbols @ 3**np.arange(x.shape[1], dtype=np.int64)
    return certified, codes, np.sum(symbols == 1, axis=1)


def polish_branch(code, dimension=DIMENSION):
    symbols = (code // 3**np.arange(dimension, dtype=np.int64)) % 3
    solved = root(field, symbols.astype(float) - 1, jac=jacobian, tol=1e-11)
    x = solved.x
    error = np.max(np.abs(field(x)))
    if error > 1e-10 or not np.array_equal(branch_symbols(x), symbols):
        raise ValueError(f"Failed to refine certified branch {code}")
    return x, error


def independent_log_density(x, epsilon, beta):
    F = x - x**3
    return beta * (np.log(np.abs(1 - 3*x**2)) - 0.5*(F/epsilon)**2)


def independent_hot_mass(epsilon, beta, dimension=DIMENSION):
    univariate, error = quad(
        lambda x: np.exp(independent_log_density(x, epsilon, beta)),
        0.0, HOT_BOX, points=[1/np.sqrt(3), 1], epsabs=1e-12, epsrel=1e-10)
    if error / univariate > 1e-8:
        raise ValueError("Independent hot quadrature did not converge")
    return dimension * np.log(2*univariate)


def sample_independent_hot(rng, n, epsilon, beta, dimension):
    draws = np.empty(n * dimension)
    log_bound = beta * np.log(3*HOT_BOX**2 - 1)
    filled = 0
    while filled < draws.size:
        x = rng.uniform(-HOT_BOX, HOT_BOX, 2*(draws.size - filled))
        threshold = np.log(rng.uniform(size=x.size))
        accept = threshold < independent_log_density(x, epsilon, beta)
        accepted = x[accept]
        size = min(accepted.size, draws.size - filled)
        draws[filled:filled + size] = accepted[:size]
        filled += size
    return draws.reshape(n, dimension)


def coupled_hot_anchor(rng, n, epsilon, beta, log_base, dimension=DIMENSION):
    """ Bridge the factorized hot distribution to the coupled hot rung.

        Parameters
        ----------
        rng : np.random.Generator
            Independent random generator for the bridge samples.
        n : int
            Number of independent product draws.
        epsilon, beta, log_base : float
            Cold residual scale, hot inverse temperature, and log
            normalizing constant for the decoupled hot model on the box.
        dimension : int
            Number of sites in the periodic chain.

        Returns
        -------
        log_mass, kish_fraction : float
            Estimated coupled hot log normalizer and normalized weight ESS.
    """
    x = sample_independent_hot(rng, n, epsilon, beta, dimension)
    F = field(x)
    log_det = np.linalg.slogdet(jacobian(x))[1]
    coupled = beta * (log_det - 0.5*np.sum((F/epsilon)**2, axis=1))
    independent = independent_log_density(x, epsilon, beta).sum(axis=1)
    weights = coupled - independent

    total = logsumexp(weights)
    kish = 2*total - logsumexp(2*weights) - np.log(n)
    return log_base + total - np.log(n), np.exp(min(0, kish))
