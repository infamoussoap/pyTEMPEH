"""Nonseparable competitive modules with reciprocal or circulating feedback."""

from itertools import product
from math import comb

import numpy as np
from scipy.linalg import cho_factor, cho_solve

SIGNS = np.array([1., -1.])


LAYOUTS = ("assortative", "disassortative")


def module_graph(k, layout):
    """Construct a connected graph with equal numbers of degrees two and three.

    Parameters
    ----------
    k : int
        Even number of modules in each degree class, at least four.
    layout : str
        Assortative or disassortative edge placement.

    Returns
    -------
    adjacency : (2*k, 2*k) np.ndarray
        Symmetric zero-one adjacency with high-degree modules first.
    """
    if k < 4 or k % 2 or layout not in LAYOUTS:
        raise ValueError("Use a valid layout and an even class size ≥ 4")
    i = np.arange(k)
    high = np.column_stack((i, (i+1) % k))
    low = k+np.column_stack((i[::2], i[1::2]))
    cross = np.column_stack((i, i+k))
    if layout == "assortative":
        edges = np.vstack((high, low, cross))
    else:
        matching = np.column_stack((i[::2], i[1::2]))
        shifted = np.column_stack(((i+1) % k, i+k))
        edges = np.vstack((matching, cross, shifted))

    a, b = edges.T
    adjacency = np.zeros((2*k, 2*k))
    adjacency[a, b] = adjacency[b, a] = 1
    return adjacency


def topology(modules, layout, seed=0):
    if layout not in ("ring", "local3", "mixed3"):
        return module_graph(modules//2, layout).astype(float)

    axis = np.arange(modules)
    links = np.zeros((modules, modules))
    links[axis, (axis+1) % modules] = 1
    links[axis, (axis-1) % modules] = 1
    np.fill_diagonal(links, 0)
    if layout == "ring":
        return links
    if modules < 8 or modules % 4:
        raise ValueError("Cubic layouts need a multiple of four modules ≥ 8")

    if layout == "local3":
        groups = axis.reshape(-1, 4)
        first, second = groups[:, :2].ravel(), groups[:, 2:].ravel()
    else:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 39081273]))
        while True:
            first, second = rng.permutation(axis).reshape(-1, 2).T
            if not np.any(links[first, second]):
                break

    links[first, second] = links[second, first] = 1
    return links


def whiten_pair_coefficients(coefficients, correlation):
    """Whiten growth displacements with a common within-pair correlation."""
    if not -1 < correlation < 1:
        raise ValueError("Use correlation strictly between -1 and 1")

    pair = coefficients.reshape(len(coefficients), -1, 2)
    pressure = pair.sum(axis=-1)/(2*np.sqrt(1+correlation))
    contrast = (pair[..., 0]-pair[..., 1])/(2*np.sqrt(1-correlation))
    transformed = np.stack((pressure+contrast, pressure-contrast), axis=-1)
    return transformed.reshape(coefficients.shape)


class CoupledModules:
    """Sparse cubic growth with nonlinear interactions between contrasts."""

    def __init__(self, modules, gamma, mode, seed, layout="ring",
                 mean_total=1.10, shared_edge_signs=False):
        self.m = modules
        self.gamma, self.mode, self.seed = gamma, mode, seed
        self.layout = layout
        self.theta, self.nu = .2, .35
        self.A = topology(modules, layout, seed)
        self.M = 20*np.eye(modules)+5*self.A
        self.factor = cho_factor(self.M)
        self.pressure_response = cho_solve(self.factor, self.A)

        rng = np.random.default_rng(seed)
        self.s0 = mean_total+rng.uniform(-.035, .035, modules)
        self.R = self.M @ self.s0
        self.h = rng.uniform(-.055, .055, modules)
        i, j = np.nonzero(np.triu(self.A, 1))
        if shared_edge_signs:
            edge_rng = np.random.default_rng(np.random.SeedSequence(
                [seed, 312181220]))
            signs = edge_rng.choice([-1., 1.], self.A.shape)[i, j]
        else:
            signs = rng.choice([-1., 1.], len(i))

        self.W = np.zeros_like(self.A)
        self.W[i, j] = signs
        self.W[j, i] = signs if mode == "reciprocal" else -signs
        self.edge_rows, self.edge_cols = np.nonzero(self.A)
        self.contrast_cross = (self.nu*self.A - 2*gamma*self.theta**2
                               * self.A @ self.pressure_response)

    def evaluate(self, x):
        """Evaluate the pressure and contrast growth in abundance space."""
        s = x[..., ::2]+x[..., 1::2]
        d = x[..., ::2]-x[..., 1::2]
        squared = d*d
        P = self.R-s @ self.M-self.gamma*self.theta*squared @ self.A
        Q = self.h+d-d*squared+self.gamma*(
            d @ self.W.T-self.nu*d*(squared @ self.A)
            - 2*self.theta*d*((s-self.s0) @ self.A))
        result = np.stack((P+Q, P-Q), axis=-1).reshape(x.shape)
        return result, s, d

    def reduced(self, d, pressure=None, contrast=None):
        """Eliminate the total variables from the exact growth equations."""
        R = self.R if pressure is None else pressure
        h = self.h if contrast is None else contrast
        s = cho_solve(self.factor, R-self.gamma*self.theta*self.A @ (d*d))
        rhs = (h+d-d**3+self.gamma*(self.W @ d)
               - self.gamma*d*(self.nu*(self.A @ (d*d))
                               + 2*self.theta*self.A @ (s-self.s0)))
        return rhs, s

    def coefficients(self):
        """Convert the sparse growth equations to native monomial rows."""
        n = 2*self.m
        interaction = np.eye(self.m)+self.gamma*(self.W+np.diag(
            2*self.theta*(self.A @ self.s0)))
        linear = (np.kron(-self.M, np.ones((2, 2)))
                  + np.kron(interaction, np.outer(SIGNS, SIGNS)))
        constant = np.stack((self.R+self.h, self.R-self.h), axis=1).ravel()
        terms = {(): constant}
        terms.update({(j,): linear[:, j].copy() for j in range(n)})

        def add(indices, i, pressure, contrast):
            key = tuple(sorted(indices))
            if key not in terms:
                terms[key] = np.zeros(n)
            terms[key][2*i:2*i+2] += pressure+contrast*SIGNS

        for i in range(self.m):
            pair = (2*i, 2*i+1)
            for a in range(4):
                add((pair[0],)*a+(pair[1],)*(3-a), i, 0,
                    -comb(3, a)*(-1)**(3-a))

        for i, j in zip(self.edge_rows, self.edge_cols):
            own, neighbor = (2*i, 2*i+1), (2*j, 2*j+1)
            for a in range(3):
                key = (neighbor[0],)*a+(neighbor[1],)*(2-a)
                coefficient = comb(2, a)*(-1)**a
                add(key, i, -self.gamma*self.theta*coefficient, 0)
                for index, sign in zip(own, SIGNS):
                    add((index,)+key, i, 0,
                        -self.gamma*self.nu*sign*coefficient)

            for (index, sign), other in product(zip(own, SIGNS), neighbor):
                add((index, other), i, 0, -2*self.gamma*self.theta*sign)

        powers = np.asarray([np.bincount(key, minlength=n)
                             if key else np.zeros(n, dtype=int)
                             for key in terms])
        return powers, np.asarray(list(terms.values()))

    def jacobian_blocks(self, s, d):
        """Return pressure and contrast derivatives at batch positions."""
        P_s = np.broadcast_to(-self.M, (len(d), self.m, self.m))
        P_d = -2*self.gamma*self.theta*self.A[None]*d[:, None, :]
        Q_s = np.swapaxes(P_d, 1, 2)
        Q_d = self.gamma*(self.W[None]-2*self.nu*d[:, :, None]
                           *self.A[None]*d[:, None, :])
        diagonal = (1-3*d*d-self.gamma*self.nu*(d*d) @ self.A
                    -2*self.gamma*self.theta*(s-self.s0) @ self.A)
        index = np.arange(self.m)
        Q_d[:, index, index] += diagonal
        return P_s, P_d, Q_s, Q_d

    def rate_patterns(self, separation=2.0):
        """Match speed distributions across within/between-module patterns."""
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 8417]))
        sign = rng.choice([-1., 1.], self.m)
        modules = rng.permutation(np.resize([-1., 1.], self.m))
        within = (sign[:, None]*SIGNS).ravel()
        across = np.repeat(modules, 2)
        if self.m % 2:
            # An odd number of pairs needs one mixed-rate module.
            first = 2*np.flatnonzero(modules == -1.)[-1]
            across[first:first+2] = within[first:first+2]

        return dict(uniform=np.ones(2*self.m),
                    within=np.exp(separation*within),
                    across=np.exp(separation*across))

    def mark(self, x, rates):
        """Return spectral stability marks of additive-residual equilibria."""
        _, s, d = self.evaluate(x)
        blocks = self.jacobian_blocks(s, d)
        P_s, P_d, Q_s, Q_d = blocks
        solve = -2*self.gamma*self.theta*self.pressure_response[None]
        solve = solve*d[:, None, :]
        effective = Q_d+Q_s @ solve
        if self.mode == "reciprocal":
            spectrum = np.linalg.eigvalsh(effective)
            index = instability_index(spectrum)
            return {name: index.copy() for name in rates}

        sign = np.linalg.slogdet(effective)[0]*(-1)**self.m
        out = {}
        for name, speed in rates.items():
            pair = (x*speed).reshape(len(x), self.m, 2)
            b = pair.sum(axis=-1)[..., None]
            e = (pair[..., 0]-pair[..., 1])[..., None]
            first = np.concatenate((b*P_s+e*Q_s, b*P_d+e*Q_d), axis=2)
            second = np.concatenate((e*P_s+b*Q_s, e*P_d+b*Q_d), axis=2)
            matrix = np.concatenate((first, second), axis=1)
            spectrum = np.linalg.eigvals(matrix)
            index = instability_index(spectrum)
            parity = np.where(index % 2, -1, 1)
            out[name] = np.where(parity == sign, index, -1)
        return out


def instability_index(values):
    cutoff = 1e-9*np.max(abs(values), axis=1)
    regular = np.min(abs(values.real), axis=1)>cutoff
    return np.where(regular, (values.real > 0).sum(axis=1), -1)
