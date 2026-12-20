"""Independent Haar volume and frequency-noise sensitivity estimates."""

from math import log

import numpy as np
from scipy.special import logsumexp

from pyTEMPEH.models import incidence


def haar_coordinates(n, samples, seed):
    """Draw uniform torus coordinates with the last oscillator pinned."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.pi, np.pi, size=(samples, n-1))


def point_terms(x, omega, edges, weights, batch=2048):
    """Evaluate norms and reduced weighted Laplacian determinants in blocks."""
    n = len(omega)
    B = incidence(n, edges)
    edge_count = B.shape[1]
    weights = np.broadcast_to(np.asarray(weights), edge_count)
    lower = B[:-1]
    size = len(x)
    norms, magnitude = np.empty(size), np.empty(size)
    for lo in range(0, size, batch):
        hi = min(size, lo+batch)
        theta = x[lo:hi] @ lower
        residual = omega - (weights*np.sin(theta)) @ B.T
        norms[lo:hi] = np.einsum("ij,ij->i", residual, residual)
        L = (lower[None]*(weights*np.cos(theta))[:, None, :]) @ lower.T
        magnitude[lo:hi] = np.linalg.slogdet(L)[1]+0.5*np.log(n)
    return norms, magnitude


def point_scores(phases, B, omega, coupling, epsilon, *, orthonormal=True,
                 batch=4096):
    """Compute noise-scale and fixed-direction frequency score observables."""
    rows = len(phases)
    square_score = np.empty(rows)
    direction_score = np.empty(rows)
    invvar = epsilon**-2
    for lo in range(0, rows, batch):
        hi = min(lo+batch, rows)
        residual = omega - (coupling*np.sin(phases[lo:hi] @ B[:-1])) @ B.T
        selected = residual if orthonormal else residual[:, :-1]
        direction = omega if orthonormal else omega[:-1]
        square_score[lo:hi] = (np.einsum("ij,ij->i", selected, selected)*invvar
                               - len(omega)+1)
        direction_score[lo:hi] = -invvar*(selected @ direction)
    return square_score, direction_score


def volume_reference(x, omega, edges, weights, epsilon):
    """Summarize the determinant volume and finite-scale Haar estimate."""
    n, dim = len(omega), len(omega)-1
    log_torus_volume = dim*log(2*np.pi)
    square, logs = point_terms(x, omega, edges, weights)
    log_area = logsumexp(logs) + log_torus_volume - log(len(x))
    normal = np.exp(logs-logsumexp(logs))
    mean_sq = normal @ square
    mean_fourth = normal @ (square*square)
    values = []
    for width in epsilon:
        weight = logs-square/(2*width*width)
        r = np.exp(weight-weight.max())
        rel_mcse = r.std(ddof=1)/(np.sqrt(len(r))*r.mean())
        score = ((square/width**2)*r).sum()/r.sum()-dim
        log_count = (weight.max()+log(r.mean())+log_torus_volume
                     - dim*log(np.sqrt(2*np.pi)*width))
        values.append(dict(epsilon=width, log_count=log_count,
                           rel_mcse=rel_mcse, effective_samples=(
                               r.sum()**2/(r @ r)), scale_score=score))
    return dict(log_area=log_area, mean_residual_square=mean_sq,
                mean_residual_fourth=mean_fourth, epsilons=values)
