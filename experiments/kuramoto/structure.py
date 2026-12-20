"""Block-structured Kuramoto graphs and pin-invariant observables."""

from collections import deque
from math import comb

import numpy as np

from pyTEMPEH.models import kuramoto


def bouquet(cycles, length, bridges, backbone):
    """Return consistently oriented blocks with the hub at the last node."""
    if length < 3 or cycles < 1 or bridges < 0:
        raise ValueError("Use positive cycle and vertex counts")
    if backbone not in {"path", "star", "binary"}:
        raise ValueError("Unknown bridge arrangement")

    active = (length - 1)*cycles
    hub = active + bridges
    blocks = []
    for nodes in np.arange(active).reshape(cycles, length-1):
        path = np.r_[hub, nodes, hub]
        blocks.append(np.stack((path[:-1], path[1:]), axis=1))

    leaves = np.arange(active, hub)
    if backbone == "star":
        parents = np.full(bridges, hub)
    elif backbone == "path":
        parents = np.r_[hub, leaves[:-1]][:bridges]
    else:
        parents = np.r_[hub, leaves][np.arange(bridges)//2]
    tree = np.stack((parents, leaves), axis=1)
    return np.vstack((*blocks, tree)), hub+1


def chart_map(phases, permutation):
    """Move pinned phases into a permuted chart with its last node pinned."""
    phases = np.asarray(phases)
    full = np.pad(phases, (0, 1))
    shifted = full[permutation[:-1]] - full[permutation[-1]]
    return (shifted+np.pi) % (2*np.pi) - np.pi


def permuted_model(omega, edges, weight, permutation, orthonormal=True):
    """Relabel nodes while preserving edge orientation and frequency values."""
    inverse = np.argsort(permutation)
    return kuramoto(omega[permutation], inverse[edges], weight,
                    orthonormal=orthonormal)


def pins_check(omega, edges, weight, *, repetitions=80, seed=42447):
    """Audit native residual energies, determinant factors, and gradients."""
    n = len(omega)
    rng = np.random.default_rng(seed)
    beta_model = kuramoto(omega, edges, weight, orthonormal=True)
    chart_model = kuramoto(omega, edges, weight, orthonormal=False)
    epsilon = 0.15
    errors = np.zeros((repetitions, 5))
    for i in range(repetitions):
        x = rng.uniform(-np.pi, np.pi, n-1)
        permutation = rng.permutation(n)
        y = chart_map(x, permutation)
        P = np.eye(n)[:, :-1]
        jac = P[permutation[:-1]] - P[permutation[-1]]

        iso_p = permuted_model(omega, edges, weight, permutation)
        drop_p = permuted_model(omega, edges, weight, permutation, False)
        rhs = iso_p.evaluate(y, epsilon)
        lhs = beta_model.evaluate(x, epsilon)
        drop = chart_model.evaluate(x, epsilon)
        other_drop = drop_p.evaluate(y, epsilon)

        errors[i] = [abs(lhs[0]-rhs[0]), abs(lhs[2]-rhs[2]),
                     np.max(np.abs(lhs[1]-jac.T@rhs[1])),
                     abs(lhs[2]-drop[2]-0.5*np.log(n)),
                     abs(drop[0]-other_drop[0])]
    return {
        "repetitions": repetitions,
        "maximum_energy_error": errors[:, 0].max(),
        "maximum_logdet_error": errors[:, 1].max(),
        "maximum_gradient_error": errors[:, 2].max(),
        "maximum_gauge_factor_error": errors[:, 3].max(),
        "median_dropped_energy_change": np.median(errors[:, 4]),
        "epsilon": epsilon,
        "seed": seed,
    }


def zero_cycle_histogram(length):
    """Count homogeneous odd-cycle equilibria by inertia and winding."""
    if length < 3 or length % 2 != 1:
        raise ValueError("The closed-form benchmark uses odd cycles")

    index = np.zeros(length, dtype=int)
    winding = np.zeros(2*length+1, dtype=int)
    for negative in range(length+1):
        slope = length-2*negative
        endpoints = [negative*np.pi + slope*r*np.pi/2 for r in (-1, 1)]
        first = int(np.ceil(min(endpoints)/(2*np.pi)))
        last = int(np.floor(max(endpoints)/(2*np.pi)))
        multiplicity = comb(length, negative)
        for level in range(first, last+1):
            q = (2*level-negative)/slope
            principal = level - negative*(q < 0)
            winding[principal+length] += multiplicity
            index[negative-(slope < 0)] += multiplicity
    return index, winding


def bridge_subsets(edges, n, bridges):
    """Mark the side of each bridge reached from its oriented sink."""
    neighbour = [[] for _ in range(n)]
    for k, (u, v) in enumerate(edges):
        neighbour[u].append((v, k))
        neighbour[v].append((u, k))

    subsets = np.zeros((len(bridges), n), dtype=bool)
    for row, bridge in zip(subsets, bridges):
        _, sink = edges[bridge]
        queue = deque([sink])
        row[sink] = True
        while queue:
            v = queue.popleft()
            for u, edge in neighbour[v]:
                if edge != bridge and not row[u]:
                    row[u] = True
                    queue.append(u)
        if row.all():
            raise ValueError("At least one requested edge is not a bridge")
    return subsets


def cycle_flows(omega, ncycles, length):
    """Return one cycle-flow representative with each chord set to zero."""
    batch = np.asarray(omega).reshape(-1, omega.shape[-1])
    width = length-1
    local = batch[:, :ncycles*width].reshape(-1, ncycles, width)
    flows = -np.cumsum(local[..., ::-1], axis=-1)[..., ::-1]
    return np.pad(flows, ((0, 0), (0, 0), (0, 1)))


def phase_observables(positions, edges, cycles, length):
    """Calculate winding, block stability, and bridge instability at a draw."""
    positions = np.asarray(positions)
    theta = np.pad(positions, ((0, 0), (0, 1)))
    differences = theta[:, edges[:, 0]] - theta[:, edges[:, 1]]
    stiffness = np.cos(differences)

    cycle_values = stiffness[:, :cycles*length].reshape(-1, cycles, length)
    terms = np.prod(cycle_values, axis=-1)
    # Only the sign of the inverse-weight sum is needed for inertia.
    with np.errstate(divide="ignore"):
        slope = np.sum(1/cycle_values, axis=-1)
    negative = np.sum(cycle_values < 0, axis=-1)
    indices = negative - (slope < 0)
    if np.any(terms == 0) or np.any(slope == 0):
        raise FloatingPointError("Singular cycle observed")
    cyclic_stable = np.all(indices == 0, axis=-1)
    bridge_stiffness = stiffness[:, cycles*length:]
    bridge_negative = np.count_nonzero(bridge_stiffness < 0, axis=1)

    phase = (differences[:, :cycles*length]+np.pi) % (2*np.pi)-np.pi
    windings = np.rint(phase.reshape(-1, cycles, length).sum(-1)/(2*np.pi))
    return cyclic_stable, bridge_negative, windings.astype(int), indices


def covariance(n, convention):
    """Frequency perturbation covariance at unit perturbation scale."""
    if convention == "isotropic":
        return np.eye(n) - np.ones((n, n))/n
    if convention == "dropped":
        lift = np.vstack((np.eye(n-1), -np.ones(n-1)))
        return lift @ lift.T
    raise ValueError("Unknown frequency noise convention")


def draw_noise(rng, samples, n, convention):
    """Draw unit-scale noise under the indicated frequency convention."""
    if convention == "isotropic":
        draws = rng.normal(size=(samples, n))
        return draws - draws.mean(axis=1, keepdims=True)
    if convention == "dropped":
        reduced = rng.normal(size=(samples, n-1))
        return np.c_[reduced, -reduced.sum(axis=1)]
    raise ValueError("Unknown frequency noise convention")
