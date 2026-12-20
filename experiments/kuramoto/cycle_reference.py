"""Independent count of perturbed cactus equilibria from block closures."""

import numpy as np

from .structure import bridge_subsets, bouquet, cycle_flows, draw_noise


class Grid:
    """Cycle branch patterns and the flow grid for a fixed cycle length."""

    def __init__(self, length, segments):
        if not 3 <= length <= 10 or segments < 8:
            raise ValueError("Use cycle lengths from 3 to 10 and finer grids")
        masks = np.arange(2**length)[:, None]
        bits = (masks >> np.arange(length)) & 1
        self.negative = bits.sum(axis=1)
        self.signs = (1-2*bits).astype(float).T
        grid = (1-np.cos(np.linspace(0, np.pi, segments+1)))/2
        self.grid = grid
        self.length = length


def classify_cycles(flows, grid, batch=128):
    """Count regular closures per perturbation by index and winding.

    A cosine-spaced grid is augmented by every zero-flow point, so a
    grid interval has a constant principal-angle convention for each
    negative-cosine branch. Comparing grid levels finds oriented
    crossings of integer multiples of 2 pi. Refinement checks must
    accompany calculations that use this numerical counter.
    """
    dimension = grid.length
    base = np.array(flows, ndmin=2, dtype=float)
    total = np.zeros(len(base), dtype=np.int64)
    stable = np.zeros_like(total)
    winding = np.zeros((len(base), 2*dimension+1), dtype=np.int64)
    index = np.zeros((len(base), dimension), dtype=np.int64)
    for start in range(0, len(base), batch):
        b = base[start:start+batch]
        lower = -1-b.min(axis=1)
        upper = 1-b.max(axis=1)
        valid = lower < upper
        if not np.any(valid):
            continue
        rows = np.flatnonzero(valid) + start
        lower, upper, b = lower[valid], upper[valid], b[valid]
        points = lower[:, None] + (upper-lower)[:, None]*grid.grid
        knots = np.clip(-b, lower[:, None], upper[:, None])
        points = np.sort(np.concatenate((points, knots), axis=1), axis=1)
        angle = np.arcsin(np.clip(points[:, :, None]+b[:, None, :], -1, 1))
        total_angle = angle @ grid.signs + np.pi*grid.negative
        levels = np.floor(total_angle/(2*np.pi)).astype(np.int16)
        change = np.diff(levels, axis=1)
        if np.any(np.abs(change) > 1):
            raise RuntimeError("A grid interval crosses multiple levels")
        i, j, mask = np.nonzero(change)
        if not len(mask):
            continue

        mid = (points[i, j] + points[i, j+1])/2
        wraps = (mid[:, None]+b[i] < 0) & (grid.signs[:, mask].T < 0)
        upper_level = np.maximum(levels[i, j, mask], levels[i, j+1, mask])
        qs = upper_level - wraps.sum(axis=1)
        unstable = grid.negative[mask] - (change[i, j, mask] < 0)
        np.add.at(total, rows[i], 1)
        np.add.at(stable, rows[i], unstable == 0)
        np.add.at(winding, (rows[i], qs+dimension), 1)
        np.add.at(index, (rows[i], unstable), 1)

    return dict(total=total, stable=stable, winding=winding, index=index)


def moment_summary(observations):
    """Summarize one independent Gaussian perturbation stream."""
    size = len(observations)
    mean = observations.mean(axis=0)
    mcse = observations.std(axis=0, ddof=1)/np.sqrt(size)
    return dict(mean=mean, mcse=mcse, n=size)


def compare_backbones(cycles, length, bridges, epsilons, convention, samples,
                      seed, segments, refinement):
    """Reference total/stable counts using common perturbations."""
    tags = ("star", "binary", "path")
    graphs = [bouquet(cycles, length, bridges, tag) for tag in tags]
    n = graphs[0][1]
    bridge_indices = np.arange(cycles*length, cycles*length+bridges)
    cuts = np.stack([bridge_subsets(e, n, bridge_indices) for e, _ in graphs])
    epsilons = np.asarray(epsilons)
    rng = np.random.default_rng(seed)
    noise = draw_noise(rng, samples, n, convention)
    flow = cycle_flows(noise, cycles, length)
    bridge_max = (np.max(np.abs(noise @ cuts.transpose(0, 2, 1)), axis=-1).T
                  if bridges else np.zeros((samples, len(graphs))))
    divisor = float(2**bridges)
    output, raw = [], {}
    for epsilon in epsilons:
        counted = classify_cycles((epsilon*flow).reshape(-1, length),
                                  Grid(length, segments))
        shape = (samples, cycles)
        totals = counted["total"].reshape(shape)
        stable = counted["stable"].reshape(shape)
        eligible = epsilon*bridge_max < 1
        multiplicity = totals.prod(axis=1).astype(float)
        stable_multiplicity = stable.prod(axis=1).astype(float)

        count = eligible*multiplicity[:, None]*divisor
        count_stable = eligible*stable_multiplicity[:, None]
        compare = count - count[:, :1]
        raw[f"epsilon_{epsilon:.5f}"] = np.stack((count, count_stable),
                                               axis=-1)

        simple = counted["winding"].reshape(samples, cycles, 2*length+1)
        rest = np.prod(totals[:, 1:], axis=1, dtype=float)
        first_cycle = (eligible.T @ (rest[:, None]*simple[:, 0]))*divisor
        with np.errstate(invalid="ignore"):
            fractions = first_cycle/count.sum(axis=0)[:, None]

        keep = min(samples, 512)
        refined = classify_cycles((epsilon*flow[:keep]).reshape(-1, length),
                                  Grid(length, refinement))
        differences = refined["total"]-counted["total"][:keep*cycles]
        stable_diff = refined["stable"]-counted["stable"][:keep*cycles]
        output.append(dict(epsilon=epsilon, count=moment_summary(count),
                           stable=moment_summary(count_stable),
                           vs_star=moment_summary(compare),
                           bridge_feasible=eligible.mean(axis=0),
                           winding_first_cycle=fractions,
                           refined_blocks=keep*cycles,
                           changed_counts=np.count_nonzero(differences),
                           changed_stable=np.count_nonzero(stable_diff),
                           mean_abs_cycle_change=np.mean(abs(differences))))
    return output, raw, tags, n
