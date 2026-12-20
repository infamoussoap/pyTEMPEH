"""Interval community index certificates on reduced contrast root boxes."""


import numpy as np
from .reduction import RADIUS


def infinity_norm(matrix):
    return np.max(np.sum(np.abs(matrix), axis=1))


def similarity_enclosure(center, uncertainty, vectors, backward):
    """Enclose a matrix family in a fixed approximate eigenbasis."""
    n = len(center)
    g = 512 * (n + 1) * 2.0**-53
    V, W = np.abs(vectors), np.abs(backward)
    v = (1 + g) * infinity_norm(V)
    w = (1 + g) * infinity_norm(W)
    error = ((1 + g) * infinity_norm(backward @ vectors - np.eye(n))
             + g * (1 + v * w))
    if not error < 1:
        return None

    similar = backward @ center @ vectors
    perturb = (1 + g) * (W @ uncertainty @ V)
    roundoff = g * (1 + W @ (np.abs(center) + uncertainty) @ V)
    entry_error = (1 + g) * (perturb + roundoff)
    row_error = (1 + g) * np.sum(entry_error, axis=1)
    size = (1 + g) * infinity_norm(similar) + np.max(row_error)
    inverse_error = (1 + g) * error * size / (1 - error)
    return similar, entry_error, row_error, inverse_error


def spectral_discs(center, uncertainty):
    """Bound eigenvalues using an approximate complex similarity basis."""
    try:
        _, vectors = np.linalg.eig(center)
        backward = np.linalg.inv(vectors)
    except np.linalg.LinAlgError:
        return None

    transformed = similarity_enclosure(center, uncertainty, vectors, backward)
    if transformed is None:
        return None

    similar, _, row_error, inverse_error = transformed
    g = 512 * (len(center) + 1) * 2.0**-53
    diagonal = np.diag(similar).copy()
    similar[np.diag_indices(len(center))] = 0
    spread = row_error + inverse_error
    spread += (1 + g) * np.sum(np.abs(similar), axis=1)
    return diagonal, spread


def spectral_index(center, uncertainty):
    """Certify the open right-half-plane eigenvalue count when possible."""
    discs = spectral_discs(center, uncertainty)
    if discs is None:
        return -1

    diagonal, spread = discs
    if not np.all(np.abs(diagonal.real) > spread):
        return -1

    return int(np.count_nonzero(diagonal.real > 0))


def jacobian_boxes(system, d, ids, radius=RADIUS):
    """Bound the pressure–contrast Jacobian and abundances on root boxes."""
    model = system.model
    m = model.m
    g = system.gamma
    z = np.abs(d)
    delta_d2 = radius * (2 * z + radius)
    absolute_link = np.abs(system.link.T)
    s_base = system.at(system.base, ids)
    s = s_base - d**2 @ system.link.T
    ds = (delta_d2 @ absolute_link + system.at(system.base_error, ids)
          + g * (1 + np.abs(s_base) + z**2 @ absolute_link))
    x = np.stack((s + d, s - d), axis=-1) / 2
    dx = (ds + radius) / 2 + g * (1 + np.abs(s) + z)

    p_s, p_d, q_s, q_d = model.jacobian_blocks(s, d)
    dp = 2 * abs(model.gamma * model.theta) * radius * model.A
    dp = np.broadcast_to(dp, q_d.shape)
    coefficient = 2 * abs(model.gamma * model.nu) * radius
    dq = (coefficient * model.A
          * (z[:, :, None] + z[:, None, :] + radius))
    diag = (3 * delta_d2 + abs(model.gamma * model.nu) * delta_d2 @ model.A
            + 2 * abs(model.gamma * model.theta) * ds @ model.A)
    axis = np.arange(m)
    dq[:, axis, axis] += diag
    round_bound = (1 + abs(model.gamma) * np.abs(model.W)
                   + 2 * abs(model.gamma * model.nu) * model.A
                   * z[:, :, None] * z[:, None, :])
    diagonal_bound = (1 + 3 * z**2 + abs(model.gamma * model.nu)
                      * d**2 @ model.A + 2 * abs(model.gamma * model.theta)
                      * (np.abs(s) + np.abs(model.s0)) @ model.A)
    round_bound[:, axis, axis] += diagonal_bound
    q_radius = dq + g * round_bound
    p_radius = dp + g * (1 + np.abs(p_d))

    upper = np.concatenate((p_s, p_d), axis=2)
    lower = np.concatenate((q_s, q_d), axis=2)
    jac = np.concatenate((upper, lower), axis=1)
    upper = np.concatenate((np.zeros_like(p_s), p_radius), axis=2)
    lower = np.concatenate((p_radius.transpose(0, 2, 1), q_radius), axis=2)
    jac_radius = np.concatenate((upper, lower), axis=1)
    return x, dx, jac, jac_radius


def scale_boxes(x, dx, jac, jac_radius, rates, g, rate_radius=None):
    """Multiply community rows by abundance and an optional rate interval."""
    m = x.shape[1]
    axis = np.arange(m)
    rates = rates.reshape(m, 2)
    products = x * rates
    b = products.sum(axis=2)
    e = products[:, :, 0] - products[:, :, 1]
    speed_error = (dx * rates.sum(axis=1)
                   + g * (1 + np.abs(products).sum(axis=2)))
    if rate_radius is not None:
        speed_error += np.sum((np.abs(x) + dx[..., None])
                              * rate_radius.reshape(m, 2), axis=2)

    speed_error *= 1 + g
    B = np.zeros((len(x), 2 * m, 2 * m))
    B[:, axis, axis] = B[:, m + axis, m + axis] = b
    B[:, axis, m + axis] = B[:, m + axis, axis] = e
    B_radius = np.zeros_like(B)
    B_radius[:, axis, axis] = B_radius[:, m + axis, m + axis] = speed_error
    B_radius[:, axis, m + axis] = B_radius[:, m + axis, axis] = speed_error

    center = B @ jac
    error = (B_radius @ np.abs(jac) + (np.abs(B) + B_radius) @ jac_radius
             + g * (1 + np.abs(B) @ np.abs(jac)))
    return center, (1 + g) * error


def community_boxes(system, d, ids, turnover):
    """Return center community matrices and entrywise box radii."""
    context = jacobian_boxes(system, d, ids)
    rows = [scale_boxes(*context, speed, system.gamma)
            for speed in system.model.rate_patterns(turnover).values()]
    return tuple(zip(*rows))


def certified_rate_indices(system, d, ids, turnover=2.):
    """Certify indexes for all three turnover patterns on each root box."""
    matrices, radii = community_boxes(system, d, ids, turnover)
    return np.asarray([[spectral_index(a, e) for a, e in zip(M, E)]
                       for M, E in zip(matrices, radii)], dtype=int).T
