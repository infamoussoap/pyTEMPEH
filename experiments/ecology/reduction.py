"""Exact elimination and floating root certificates."""

from fractions import Fraction as Q

import numpy as np


def _inverse(matrix):
    n = len(matrix)
    augmented = [list(row)+[Q(i == j) for j in range(n)]
                 for i, row in enumerate(matrix)]
    for i in range(n):
        pivot = next(j for j in range(i, n) if augmented[j][i])
        augmented[i], augmented[pivot] = augmented[pivot], augmented[i]
        value = augmented[i][i]
        augmented[i] = [x/value for x in augmented[i]]
        for j, row in enumerate(augmented):
            if j != i:
                augmented[j] = [x-row[i]*y
                                for x, y in zip(row, augmented[i])]
    return [row[n:] for row in augmented]


def _rational(values):
    a = np.asarray(values)
    return np.array([Q(float(v)) for v in a.ravel()], dtype=object).reshape(
        a.shape)


class ContrastSystem:
    """Compute exact coefficients of the pressure-eliminated cubic."""

    def __init__(self, model, growth_shift):
        self.m = model.m
        self.M, self.A, self.W = map(_rational, (model.M, model.A, model.W))
        self.symmetric = np.array_equal(self.W, self.W.T)
        self.gamma, self.theta, self.nu = [Q(float(v)) for v in
                                          (model.gamma, model.theta, model.nu)]
        shift = _rational(growth_shift)
        R = _rational(model.R)+(shift[::2]+shift[1::2])/2
        self.h = _rational(model.h)+(shift[::2]-shift[1::2])/2
        self.s0 = _rational(model.s0)

        inverse = np.asarray(_inverse(self.M.tolist()), dtype=object)
        self.base = inverse @ R
        self.link = self.gamma*self.theta*(inverse @ self.A)
        self.cubic = (-self.gamma*self.nu*self.A
                      + 2*self.gamma*self.theta*(self.A @ self.link))
        pressure = self.A @ (self.base-self.s0)
        self.linear = (np.eye(self.m, dtype=int)+self.gamma*self.W
                       - 2*self.gamma*self.theta*np.diag(pressure))


RADIUS = 1e-7


class ReducedBatch:
    """Exact-elimination coefficients and batched floating root evaluations."""

    def __init__(self, model, shift):
        self.model = model
        self.m = model.m
        exact = ContrastSystem(model, shift)
        self.h, self.linear, self.cubic = [np.asarray(value, dtype=float)
                                          for value in (exact.h, exact.linear,
                                                        exact.cubic)]
        self.base, self.link = [np.asarray(value, dtype=float)
                                for value in (exact.base, exact.link)]
        self.offset = np.zeros(self.m)
        self.h_error = np.zeros(self.m)
        self.offset_error = np.zeros(self.m)
        self.base_error = np.zeros(self.m)
        self.axis = np.arange(self.m)
        self.gamma = (128 * (self.m + 1)) * 2.0**-53
        self.eye = np.eye(self.m)

    def at(self, value, ids):
        return value if value.ndim == 1 or ids is None else value[ids]

    def value(self, d, ids=None):
        squared = d**2
        return (self.at(self.h, ids) + d @ self.linear.T
                + d * (squared @ self.cubic.T - squared
                       + self.at(self.offset, ids)))

    def jacobian(self, d, ids=None):
        jac = (self.linear + 2 * d[:, :, None] * self.cubic
               * d[:, None, :])
        diagonal = d**2 @ self.cubic.T - 3 * d**2 + self.at(self.offset, ids)
        jac[:, self.axis, self.axis] += diagonal
        return jac

    def abundance(self, d, ids=None):
        s = self.at(self.base, ids) - d**2 @ self.link.T
        x = np.stack((s + d, s - d), axis=-1) / 2
        return x.reshape(len(d), 2 * self.m)

    def certify(self, d, radius=RADIUS, ids=None, stable=False):
        """Test contraction at approximate roots and bound all abundances.

        Parameters
        ----------
        d : (N, m) np.ndarray
            Approximate roots of the contrast system.
        radius : float
            Common half-width of every coordinate in each box.
        ids : (N,) np.ndarray or None
            Original fibre indices if rows use distinct perturbations.
        stable : bool
            Also certify negative definiteness of the symmetric Schur block.

        Returns
        -------
        certified, positive, negative : (N,) np.ndarray
            Existence and abundance certification masks.
        contraction, movement : (N,) np.ndarray
            Bounds for the derivative and center displacement of the map.
        stable_mask : (N,) np.ndarray, optional
            Universal stability certificates when requested.
        """
        g = self.gamma
        jac = self.jacobian(d, ids)
        inv = batched_inverse(jac)
        f = self.value(d, ids)
        z = np.abs(d)
        k = np.abs(self.cubic)
        a = np.abs(self.linear)
        absolute_inv = np.abs(inv)

        offsets = np.abs(self.at(self.offset, ids))
        offset_error = self.at(self.offset_error, ids)
        residual_round = (g * (1 + np.abs(self.at(self.h, ids)) + z @ a.T
                               + z * (z**2 @ k.T + z**2 + offsets))
                          + self.at(self.h_error, ids) + z * offset_error)
        jac_round = 1 + a + 2 * z[:, :, None] * k * z[:, None, :]
        jac_round[:, self.axis, self.axis] += z**2 @ k.T + 3 * z**2 + offsets
        jac_round *= g
        jac_round[:, self.axis, self.axis] += offset_error
        box_delta = (2 * z + radius) * radius
        change = 2 * k * radius * (z[:, :, None] + z[:, None, :] + radius)
        change[:, self.axis, self.axis] += box_delta @ k.T + 3 * box_delta

        error = (np.abs(self.eye - inv @ jac)
                 + g * (1 + absolute_inv @ np.abs(jac))
                 + absolute_inv @ (jac_round + change))
        contraction = (1 + g) * np.max(np.sum(error, axis=2), axis=1)
        f_error = g * (1 + (absolute_inv @ np.abs(f)[..., None])[..., 0])
        shift = (np.abs((inv @ f[..., None])[..., 0]) + f_error
                 + (absolute_inv @ residual_round[..., None])[..., 0])
        movement = (1 + g) * np.max(shift, axis=1)
        certified = contraction + movement / radius < 1 - 1e-10

        x = self.abundance(d, ids)
        abundance_error = (box_delta @ np.abs(self.link.T) + radius) / 2
        abundance_error += g * (1 + np.abs(self.at(self.base, ids)) + z
                                + z**2 @ np.abs(self.link.T))
        abundance_error += self.at(self.base_error, ids)
        bound = np.repeat(abundance_error, 2, axis=1)
        positive = np.min(x - bound, axis=1) > 0
        negative = np.min(x + bound, axis=1) < 0
        if not stable:
            return certified, positive, negative, contraction, movement

        symmetric = (jac + jac.transpose(0, 2, 1)) / 2
        uncertainty = jac_round + change
        uncertainty = (uncertainty + uncertainty.transpose(0, 2, 1)) / 2
        diagonal = symmetric[:, self.axis, self.axis].copy()
        symmetric[:, self.axis, self.axis] = 0
        row_sum = np.sum(np.abs(symmetric) + uncertainty, axis=2)
        stable = np.max(diagonal + (1 + g) * row_sum + g, axis=1) < 0
        return certified, positive, negative, contraction, movement, stable


def batched_inverse(matrices):
    """Invert a batch while marking any singular matrices individually."""
    try:
        return np.linalg.inv(matrices)
    except np.linalg.LinAlgError:
        inverse = np.full_like(matrices, np.nan)

        for index, matrix in enumerate(matrices):
            try:
                inverse[index] = np.linalg.inv(matrix)
            except np.linalg.LinAlgError:
                continue

        return inverse


def newton(system, starts, steps=45, tolerance=2e-12):
    """Damped Newton from multiple initial conditions with Armijo descent."""
    d = starts.copy()
    state = np.zeros(len(d), dtype=np.int8)
    calls = 0

    for _ in range(steps):
        active = np.flatnonzero(state == 0)
        if not len(active):
            break

        f = system.value(d[active], active)
        calls += len(active)
        done = np.max(np.abs(f), axis=1) <= tolerance
        state[active[done]] = 1
        active, f = active[~done], f[~done]
        if not len(active):
            break

        jac = system.jacobian(d[active], active)
        try:
            direction = np.linalg.solve(jac, -f[..., None])[..., 0]
        except np.linalg.LinAlgError:
            direction = (batched_inverse(jac) @ -f[..., None])[..., 0]

        valid = np.isfinite(direction).all(axis=1)
        state[active[~valid]] = 3
        active, direction = active[valid], direction[valid]
        loss = np.sum(f[valid]**2, axis=1)

        for backtrack in range(12):
            if not len(active):
                break

            step = 0.5**backtrack
            proposal = d[active] + step * direction
            improved = np.sum(system.value(proposal, active)**2, axis=1)
            calls += len(active)
            accept = improved <= (1 - 1e-4 * step) * loss
            d[active[accept]] = proposal[accept]
            active = active[~accept]
            direction, loss = direction[~accept], loss[~accept]

        state[active] = 2

    remaining = np.flatnonzero(state == 0)
    if len(remaining):
        value = system.value(d[remaining], remaining)
        residual = np.max(np.abs(value), axis=1)
        state[remaining[residual <= tolerance]] = 1
        calls += len(remaining)

    return d, state, calls
