"""Parameterised native models and reproducible experiment inputs."""

from itertools import combinations_with_replacement
from math import lgamma

import numpy as np
from scipy.special import gammaln

from . import _native


def bistable(dimension=2, coupling=None, *, target="surrogate"):
    """Construct a bistable model with the chosen proposal and target.

    Parameters
    ----------
    dimension : int
        Two for the bistable pair, or at least three for a periodic chain.
    coupling : float or None
        Coupling strength, defaulting to 0.2 for the pair and 0.05 otherwise.
    target : str
        ``surrogate`` uses residual forces with the determinant correction,
        ``exact`` also differentiates the determinant, and ``residual`` omits
        the determinant from both the force and the sampled density.

    Returns
    -------
    _native.Model
        Compiled model for the chosen density and force.
    """
    if coupling is None:
        coupling = 0.2 if dimension == 2 else 0.05
    if target == "surrogate":
        return _native.bistable(dimension, coupling)
    return _native.bistable(dimension, coupling, target)


def incidence(nodes, edges):
    """Return the node-by-edge incidence matrix, with +1 at each source."""
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    B = np.zeros((nodes, len(edges)))
    B[edges[:, 0], np.arange(len(edges))] = 1
    B[edges[:, 1], np.arange(len(edges))] = -1
    return B


def kuramoto(frequencies, edges, weights=1.0, *, orthonormal=False):
    """Construct a phase model on a connected positively weighted graph.

    Parameters
    ----------
    frequencies : (n,) np.ndarray
        Centered natural frequencies.
    edges : (m, 2) np.ndarray
        Directed representation of undirected edges, zero-indexed.
    weights : float or (m,) np.ndarray
        Positive coupling strengths including the global coupling.
    orthonormal : bool
        Use an orthonormal mean-zero residual basis. The default drops
        the last node's equation and fixes its phase at zero.

    Returns
    -------
    model : _native.Model
        Compiled torus model of dimension n-1.
    """
    edges = np.asarray(edges)
    if (edges.ndim != 2 or edges.shape[1] != 2
            or not np.issubdtype(edges.dtype, np.integer)):
        raise ValueError("Edges must have integer shape (m, 2)")
    weights = np.broadcast_to(np.asarray(weights, dtype=float), len(edges))
    return _native.kuramoto(frequencies, edges, weights, orthonormal)


def ecology(exponents, coefficients, *, residual="homogeneous",
            index_penalty=0.0, contrast_penalty=0.0):
    """Construct a compactified polynomial ecology model.

    Parameters
    ----------
    exponents : (terms, n) or (terms, n+1) np.ndarray
        Nonnegative exponents in abundance coordinates or homogeneous
        exponents in z0, z1, ..., zn. Abundance terms are homogenized to
        the highest supplied total degree.
    coefficients : (terms, n) np.ndarray
        A coefficient for every growth equation per term. Zero entries
        are omitted in the native polynomial evaluation.
    residual : str
        "homogeneous" uses the simplex polynomial, "spherical" evaluates it
        on the unit sphere, and "growth" uses the original abundance-space
        growth residual. Their zero sets agree in the open simplex.
    index_penalty : float
        Nonnegative energy penalty per unstable direction. Positive values
        are supported for separable growth residuals.
    contrast_penalty : float
        Signed energy shift per consecutive abundance pair with
        absolute difference below 1/sqrt(3), for growth residuals.

    Returns
    -------
    model : _native.Model
        Compiled simplex model of dimension n.
    """
    exponents = np.asarray(exponents)
    coefficients = np.asarray(coefficients, dtype=float)
    if not np.issubdtype(exponents.dtype, np.integer):
        raise ValueError("Use integer polynomial exponents")
    if (exponents.ndim != 2 or coefficients.ndim != 2
            or exponents.shape[0] != coefficients.shape[0]
            or exponents.size == 0 or coefficients.size == 0):
        raise ValueError("Provide an exponent and coefficient row per term")
    limit = np.iinfo(np.intc).max
    if np.any(exponents < 0) or np.any(exponents > limit):
        raise ValueError("Polynomial exponents are out of range")
    if exponents.shape[1] == coefficients.shape[1]:
        totals = exponents.sum(axis=1, dtype=np.int64)
        if totals.max() > limit:
            raise ValueError("Polynomial degree is out of range")
        exponents = np.column_stack((totals.max()-totals, exponents))
    if (residual == "homogeneous" and index_penalty == 0
            and contrast_penalty == 0):
        return _native.ecology(exponents, coefficients)
    if contrast_penalty == 0:
        return _native.ecology(exponents, coefficients, residual,
                               index_penalty)
    return _native.ecology(exponents, coefficients, residual, index_penalty,
                           contrast_penalty)


def _random_tree(nodes, rng):
    order = rng.permutation(nodes)
    return [(int(order[rng.integers(i)]), int(order[i]))
            for i in range(1, nodes)]


def _tree_edges(nodes, edges):
    parent = list(range(nodes))

    def representative(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    chosen = []
    for index, (i, j) in enumerate(edges):
        a, b = representative(i), representative(j)
        if a != b:
            parent[a] = b
            chosen.append(index)
    return np.asarray(chosen, dtype=int)


def _neighbour_graph(nodes, degree):
    if degree < 2 or degree >= nodes or (degree % 2 and nodes % 2):
        raise ValueError("Use 2 <= degree < nodes with even degree*nodes")
    edges = {tuple(sorted((i, (i+j) % nodes))) for i in range(nodes)
             for j in range(1, degree//2 + 1)}
    if degree % 2:
        edges.update((i, i + nodes//2) for i in range(nodes//2))
    return sorted(edges)


def _regular_graph(nodes, degree, rng):
    original = _neighbour_graph(nodes, degree)
    order = rng.permutation(nodes)
    edges = [tuple(sorted((int(order[i]), int(order[j]))))
             for i, j in original]
    occupied = set(edges)

    for _ in range(20*len(edges)):
        a, b = rng.choice(len(edges), 2, replace=False)
        u, v = edges[a]
        i, j = edges[b]
        if len({u, v, i, j}) < 4:
            continue
        if rng.integers(2):
            i, j = j, i
        first, second = tuple(sorted((u, i))), tuple(sorted((v, j)))
        if first in occupied or second in occupied:
            continue

        occupied.difference_update((edges[a], edges[b]))
        occupied.update((first, second))
        edges[a], edges[b] = first, second
        if len(_tree_edges(nodes, edges)) < nodes - 1:
            occupied.difference_update((first, second))
            occupied.update((tuple(sorted((u, v))), tuple(sorted((i, j)))))
            edges[a], edges[b] = tuple(sorted((u, v))), tuple(sorted((i, j)))
    return sorted(edges)


def _small_world(nodes, degree, rewire, rng):
    if degree % 2 or not 0 <= rewire <= 1:
        raise ValueError("Use an even small-world degree and rewire in [0, 1]")
    _neighbour_graph(nodes, degree)
    base = [(i, (i+j) % nodes) for i in range(nodes)
            for j in range(1, degree//2 + 1)]
    for _ in range(32):
        edges = {tuple(sorted(edge)) for edge in base}
        for i, j in base:
            if rng.random() >= rewire:
                continue
            candidates = [k for k in range(nodes)
                          if k != i and tuple(sorted((i, k))) not in edges]
            if candidates:
                edges.remove(tuple(sorted((i, j))))
                edges.add(tuple(sorted((i, int(rng.choice(candidates))))))
        if len(_tree_edges(nodes, sorted(edges))) == nodes - 1:
            return sorted(edges)
    raise ValueError("No connected small-world realisation was drawn")


def network_instance(nodes, topology, coupling, rng, *, degree=4,
                     rewire=0.15, disorder=0.35, extra_edges=0):
    """Build a connected graph and balanced frequencies reproducibly.

    For a tree and its chord extensions, identically seeded calls use
    the same base tree, flow and frequencies.
    """
    if nodes < 3 or not np.isfinite(coupling) or coupling <= 0:
        raise ValueError("Use at least 3 nodes and positive finite coupling")
    if not np.isfinite(disorder) or not 0 <= disorder < 1 or extra_edges < 0:
        raise ValueError("Use disorder in [0, 1) and nonnegative extra edges")

    if topology == "tree":
        edges = _random_tree(nodes, rng)
    elif topology == "path":
        edges = [(i, i+1) for i in range(nodes-1)]
    elif topology == "ring":
        edges = [(i, (i+1) % nodes) for i in range(nodes)]
    elif topology == "grid":
        width = int(np.ceil(np.sqrt(nodes)))
        edges = [(i, j) for i in range(nodes) for j in (i+1, i+width)
                 if j < nodes and (j != i+1 or j % width != 0)]
    elif topology == "regular":
        edges = _regular_graph(nodes, degree, rng)
    elif topology == "small-world":
        edges = _small_world(nodes, degree, rewire, rng)
    else:
        raise ValueError(f"Unknown topology {topology!r}")

    tree = _tree_edges(nodes, edges)
    B = incidence(nodes, edges)
    flow = rng.uniform(-disorder*coupling, disorder*coupling, len(tree))
    frequencies = B[:, tree] @ flow

    occupied = {tuple(sorted(edge)) for edge in edges}
    missing = [(i, j) for i in range(nodes) for j in range(i+1, nodes)
               if (i, j) not in occupied]
    if extra_edges > len(missing):
        raise ValueError("There are too few unused edges")
    if extra_edges:
        order = rng.choice(len(missing), extra_edges, replace=False)
        edges.extend(missing[i] for i in order)

    edges = np.asarray(edges, dtype=int)
    return frequencies, edges, np.full(len(edges), coupling)


def cycles(nodes, edges):
    """Return oriented fundamental cycles as rows of an edge matrix."""
    tree = _tree_edges(nodes, edges)
    chords = np.setdiff1d(np.arange(len(edges)), tree)
    matrix = np.zeros((len(chords), len(edges)), dtype=int)
    if len(chords):
        B = incidence(nodes, edges)[:-1]
        matrix[:, tree] = np.rint(np.linalg.solve(B[:, tree], -B[:, chords]).T)
        matrix[np.arange(len(chords)), chords] = 1
    return matrix


def kostlan_polynomials(species, degree, rng):
    """Draw independent homogeneous Kostlan growth polynomials."""
    if species < 1 or degree < 1:
        raise ValueError("Use a positive species count and degree")
    terms = combinations_with_replacement(range(species + 1), degree)
    exponents = np.array([np.bincount(term, minlength=species+1)
                          for term in terms])
    scale = np.exp(0.5*(lgamma(degree + 1)
                       - gammaln(exponents + 1).sum(axis=1)))
    coefficients = rng.normal(size=(len(exponents), species)) * scale[:, None]
    return exponents, coefficients


def separable_polynomials(species, degree):
    """Construct a benchmark with degree**species positive roots."""
    if species < 1 or degree < 1:
        raise ValueError("Use a positive species count and degree")

    roots = np.linspace(0.25, 1.25, degree)
    growth = -np.polynomial.polynomial.polyfromroots(roots)
    exponents, coefficients = [], []
    for i in range(species):
        for power in range(degree + 1):
            exponent = np.zeros(species + 1, dtype=int)
            exponent[0], exponent[i+1] = degree-power, power
            coefficient = np.zeros(species)
            coefficient[i] = growth[power]
            exponents.append(exponent)
            coefficients.append(coefficient)
    return np.asarray(exponents), np.asarray(coefficients)
