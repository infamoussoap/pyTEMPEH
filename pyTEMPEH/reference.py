"""Deterministic finite-epsilon quadrature for the bistable test problem."""

import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.spatial import HalfspaceIntersection
from scipy.special import roots_jacobi, roots_legendre

from .bistable_reference import A, EQUILIBRIA, KAPPA, determinant, residual


CORE_RADIUS = 0.10


def densities(x, epsilon, delta=0.0):
    F = residual(x)
    base = np.exp(-np.sum(F**2, axis=-1) / (2*epsilon**2))
    det = determinant(x)
    factor = np.hypot(det, delta) if delta else np.abs(det)
    return np.stack((base, base*factor), axis=-1)


def integrate_cell(index, epsilon, box, nodes, weights, delta):
    center = EQUILIBRIA[index]
    others = np.delete(EQUILIBRIA, index, axis=0)
    normals = np.vstack((others - center, np.eye(2), -np.eye(2)))
    offsets = (np.sum(others**2, axis=1) - center @ center) / 2
    offsets = np.r_[offsets, np.full(4, box)]
    planes = np.column_stack((normals, -offsets))
    vertices = HalfspaceIntersection(planes, center).intersections

    mx, my = normals.T
    keep = np.abs(my) > 1e-14
    mx, my, offsets = mx[keep], my[keep], offsets[keep]
    lower = my < 0
    x_cuts = np.unique(vertices[:, 0])

    def integrate_slice(x):
        bounds = (offsets - mx*x) / my
        lo, hi = bounds[lower].max(), bounds[~lower].min()
        cuts = [lo, hi]

        # Split each slice where the absolute determinant has a cusp.
        diag = A - 3*x*x
        if diag != 0:
            y_squared = (A - KAPPA**2 / diag) / 3
            if y_squared > 0:
                root = np.sqrt(y_squared)
                cuts += [y for y in (-root, root) if lo < y < hi]

        cuts = np.sort(cuts)
        widths = np.diff(cuts) / 2
        y = (cuts[1:] + cuts[:-1])[:, None] / 2 + widths[:, None]*nodes
        xy = np.stack((np.full_like(y, x), y), axis=-1)
        mass = densities(xy, epsilon, delta)
        signed_mass = mass * (determinant(xy)[..., None] < 0)
        integrands = np.concatenate((mass, signed_mass), axis=-1)
        return np.einsum("i,j,ijm->m", widths, weights, integrands)

    # Include the equilibrium and determinant branch points in the outer rule.
    points = np.r_[x_cuts[1:-1], center[0], np.sqrt(A/3), -np.sqrt(A/3)]
    points = points[(points > x_cuts[0]) & (points < x_cuts[-1])]
    result, _ = quad_vec(integrate_slice, x_cuts[0], x_cuts[-1],
                         epsabs=1e-14, epsrel=2e-8, points=points)
    return result


def integrate_cores(epsilon, nodes, weights, delta):
    r = CORE_RADIUS * (nodes + 1) / 2
    theta = np.pi * (nodes + 1)
    directions = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    offsets = r[:, None, None] * directions
    x = EQUILIBRIA[:, None, None, :] + offsets

    values = densities(x, epsilon, delta)
    radial = weights * (CORE_RADIUS / 2) * r
    angular = weights * np.pi
    mass = np.einsum("i,j,kijm->km", radial, angular, values)
    second = np.einsum("i,j,kijm->km", radial*r**2, angular, values)
    return mass, np.sqrt(second / mass)


def finite_reference(epsilon, delta=0.0):
    """ Integrate the two targets over nearest-equilibrium cells and cores.

        Parameters
        ----------
        epsilon : float
            Positive residual scale.
        delta : float
            Determinant regularization scale, zero for the exact correction.

        Returns
        -------
        reference : dict
            Cell probabilities, negative-determinant mass, core probabilities,
            conditional core RMS radii, and maximum refinement discrepancy.
            Arrays use A and corrected or regularized columns in that order.
    """
    results = []
    for box, order in ((2.5, 160), (3.0, 224)):
        nodes, weights = roots_legendre(order)
        cells = [integrate_cell(i, epsilon, box, nodes, weights, delta)
                 for i in range(len(EQUILIBRIA))]
        cells = np.array(cells)
        core_mass, core_rms = integrate_cores(epsilon, nodes, weights, delta)
        totals = cells[:, :2].sum(axis=0)
        probabilities = cells[:, :2] / totals
        negative = cells[:, 2:].sum(axis=0) / totals
        results.append(dict(probabilities=probabilities, negative=negative,
                            core_mass=core_mass / totals, core_rms=core_rms,
                            normalizers=totals))

    coarse, fine = results
    errors = [np.max(np.abs(coarse[name] - fine[name])) for name in (
        "probabilities", "negative", "core_mass", "core_rms")]
    errors.append(np.max(np.abs(coarse["normalizers"] / fine["normalizers"]
                                - 1)))
    fine["refinement_error"] = max(errors)
    if not np.isfinite(max(errors)) or max(errors) > 2e-6:
        detail = f"epsilon={epsilon}, delta={delta}"
        raise ValueError(f"Quadrature failed refinement at {detail}")

    return fine


def integrate_tempered_box(epsilon, beta, box, order):
    nodes, weights = roots_legendre(order)
    jacobi, jacobi_weights = roots_jacobi(order, 0, beta)
    t = (jacobi + 1) / 2
    jacobi_weights /= 2**(1 + beta)
    scale = beta / (2 * epsilon**2)

    def residual_weight(x, y):
        sign_pairs = np.stack((y, -y), axis=-1)
        xy = np.stack((np.full_like(sign_pairs, x), sign_pairs), axis=-1)
        return np.exp(-scale*np.sum(residual(xy)**2, axis=-1)).sum(-1)

    def integrate_slice(x):
        diag = A - 3*x*x
        zero_squared = (A - KAPPA**2 / diag) / 3 if diag else -1
        if not 0 < zero_squared < box**2:
            y = box * (nodes + 1) / 2
            xy = np.column_stack((np.full_like(y, x), y))
            density = residual_weight(x, y) * np.abs(determinant(xy))**beta
            return 0.5 * box * (weights @ density)

        root = np.sqrt(zero_squared)
        total = 0.0
        for end in (0.0, box):
            width = abs(end - root)
            y = root + (end - root)*t
            # Gauss–Jacobi absorbs t**beta at the singular endpoint.
            smooth = (3*abs(diag)*width*(y + root))**beta
            total += width * (jacobi_weights @ (residual_weight(x, y)*smooth))
        return total

    entry = np.sqrt((A - KAPPA**2/A) / 3)
    exit_point = np.sqrt((A - KAPPA**2/(A - 3*box**2)) / 3)
    cuts = np.r_[entry, np.sqrt(A/3), exit_point, np.abs(EQUILIBRIA[:, 0])]
    cuts = np.unique(cuts[(0 < cuts) & (cuts < box)])
    value, error = quad(integrate_slice, 0, box, points=cuts, limit=300,
                        epsabs=1e-13, epsrel=2e-10)
    return 2*value, 2*error


def tempered_normalizer(epsilon, beta):
    """ Integrate the tempered determinant-corrected target.

        Parameters
        ----------
        epsilon : float
            Positive residual scale at the untempered target.
        beta : float
            Positive inverse temperature.

        Returns
        -------
        value, relative_error : float
            Quadrature normalizer and its numerical refinement discrepancy.
    """
    if not (np.isfinite(beta) and beta > 0 and np.isfinite(epsilon)
            and epsilon > 0):
        raise ValueError("Use a finite positive inverse temperature and scale")

    effective_epsilon = epsilon / np.sqrt(beta)
    box = max(2.5, 1 + np.cbrt(10 * effective_epsilon))
    coarse, _ = integrate_tempered_box(epsilon, beta, box, 160)
    fine, integration_error = integrate_tempered_box(epsilon, beta, box+0.5,
                                                     224)
    error = max(abs(coarse - fine), integration_error) / fine
    if not np.isfinite(error) or error > 2e-7:
        raise ValueError(f"Tempered quadrature failed at beta={beta}")
    return fine, error
