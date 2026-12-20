"""Learn and freeze importance proposals for turnover-sensitive equilibria."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from .coupled_label_bound import LabelBatch
from .coupled_label_importance import (
    graph_order, label_proposal, score, summarize, triangular_proposal,
)
from .coupled_modules import CoupledModules
from .storage import save_json


def tempered_weights(log_weights):
    """Temper training weights only, limiting sensitivity to extreme draws."""
    centered = log_weights-log_weights.max()
    target = min(32., len(centered)/2)

    def normalized(power):
        scaled = power*centered
        return np.exp(scaled-logsumexp(scaled))

    exact = normalized(1.)
    if 1/(exact @ exact) >= target:
        return exact, 1.

    low, high = 0., 1.
    for _ in range(24):
        mid = (low+high)/2
        weights = normalized(mid)
        if 1/(weights @ weights) >= target:
            low = mid
        else:
            high = mid

    return normalized(low), low


def fit_tree(labels, log_weights):
    """Fit a smoothed categorical tree to weighted ternary label draws."""
    m = labels.shape[1]
    weights, power = tempered_weights(log_weights)
    codes = np.eye(3)[labels+1].reshape(len(labels), 3*m)
    pairs = codes.T @ (weights[:, None]*codes)
    pairs = pairs.reshape(m, 3, m, 3).transpose(0, 2, 1, 3)
    prior = .95*(weights @ codes).reshape(m, 3)+.05/3
    pairs = .8*pairs+.2*prior[:, None, :, None]*prior[None, :, None, :]
    marginal = pairs[:, 0].sum(axis=2)
    independent = marginal[:, None, :, None]*marginal[None, :, None, :]
    information = (pairs*np.log(pairs/independent)).sum(axis=(2, 3))

    # Prim's algorithm yields a maximum-information spanning tree.
    used = np.zeros(m, dtype=bool)
    used[0] = True
    edges, conditional = [], []
    for _ in range(m-1):
        available = used[:, None] & ~used[None, :]
        parent, child = np.unravel_index(
            np.argmax(np.where(available, information, -np.inf)), (m, m))
        joint = pairs[parent, child]
        conditional.append(joint/joint.sum(axis=1, keepdims=True))
        edges.append((parent, child))
        used[child] = True

    return dict(root=marginal[0], edges=edges, conditional=conditional,
                training_hits=len(labels), training_power=power,
                training_ess=1/(weights @ weights))


def tree_labels(rng, size, m, tree):
    """Draw normalized tree labels in parent-before-child order."""
    labels = np.empty((size, m), dtype=np.int8)
    labels[:, 0] = rng.choice(3, size=size, p=tree["root"])
    for (parent, child), table in zip(tree["edges"], tree["conditional"]):
        cdf = np.cumsum(table[labels[:, parent], :2], axis=1)
        labels[:, child] = (rng.random((size, 1)) >= cdf).sum(axis=1)

    return labels-1


def tree_log_mass(labels, tree):
    codes = labels+1
    mass = np.log(tree["root"][codes[:, 0]])
    for (parent, child), table in zip(tree["edges"], tree["conditional"]):
        mass += np.log(table[codes[:, parent], codes[:, child]])

    return mass


def baseline_log_mass(labels, args):
    m = labels.shape[1]
    central = np.count_nonzero(labels == 0, axis=1)
    levels = np.asarray(args.central_probabilities)
    components = (central[:, None]*np.log(levels)
                  +(m-central[:, None])*np.log((1-levels)/2))
    mass = logsumexp(components, axis=1)-np.log(len(levels))
    mass += np.log1p(-args.outer_weight)
    if args.outer_weight > 0:
        outer = central == 0
        mass[outer] = np.logaddexp(mass[outer],
                                  np.log(args.outer_weight)-m*np.log(2.))

    return mass


def draw_labels(rng, size, args, trees):
    m = args.modules
    labels, mass = label_proposal(rng, size, m, args.outer_weight,
                                  args.central_probabilities)
    if not trees:
        return labels, mass, np.zeros(size, dtype=np.int8)

    # Component zero is the defensive, full-support baseline.
    mix = (.25, .30, .45) if len(trees) == 2 else (.50, .50)
    component = rng.choice(len(mix), size=size, p=mix)
    for i, tree in enumerate(trees, start=1):
        selected = component == i
        labels[selected] = tree_labels(rng, selected.sum(), m, tree)

    terms = [baseline_log_mass(labels, args)]
    terms.extend(tree_log_mass(labels, tree) for tree in trees)
    mass = logsumexp(np.column_stack(terms)+np.log(mix), axis=1)
    return labels, mass, component


def draw_batch(system, args, size, rng, order, rates, trees):
    labels, log_label, component = draw_labels(rng, size, args, trees)
    sigma_p = args.epsilon*np.sqrt((1+args.correlation)/2)
    sigma_q = args.epsilon*np.sqrt((1-args.correlation)/2)
    pressure = rng.normal(0., sigma_p, labels.shape)
    system.set_shifts(np.repeat(pressure, 2, axis=1))
    d, log_proposal, _, calls = triangular_proposal(
        system, labels, rng, sigma_q, args.broad_weight, order)

    residual = system.value(d)
    _, logdet = np.linalg.slogdet(system.jacobian(d))
    x = system.abundance(d)
    log_target = -.5*np.sum((residual/sigma_q)**2, axis=1)+logdet
    log_target -= args.modules*np.log(np.sqrt(2*np.pi)*sigma_q)
    weights = log_target-log_label-log_proposal
    valid = np.all(x > 0., axis=1) & np.isfinite(weights)
    weights[~valid] = -np.inf

    indices = np.full((size, 2), -1, dtype=np.int16)
    if valid.any():
        marked = system.model.mark(x[valid], rates)
        indices[valid] = np.column_stack(tuple(marked.values()))

    return dict(weights=weights, labels=labels.astype(np.int8),
                indices=indices, components=component), calls


def draw_panel(system, args, count, seed, order, rates, trees):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    batches, calls = [], 0
    for offset in range(0, count, args.batch):
        size = min(count-offset, args.batch)
        data, used = draw_batch(system, args, size, rng, order, rates, trees)
        batches.append(data)
        calls += used

    data = {k: np.concatenate([batch[k] for batch in batches])
            for k in batches[0]}
    weights, indices = data["weights"], data["indices"]
    known = (indices >= 0).all(axis=1)
    affected = known & (indices[:, 0] != indices[:, 1])
    data["affected"] = affected
    elapsed = perf_counter()-start
    diagnostics = dict(draws=count, seconds=elapsed, residual_calls=calls,
                       spectral_pairs=int(np.isfinite(weights).sum()),
                       total=score(weights), marked=score(weights, affected),
                       unresolved=score(weights, ~known))
    return data, diagnostics


def pooled_fraction(panels):
    total = np.array([p["total"]["estimate"] for p in panels])
    marked = np.array([p["marked"]["estimate"] for p in panels])
    unresolved = np.array([p["unresolved"]["estimate"] for p in panels])
    if total.mean() == 0:
        return None

    estimate = marked.mean()/total.mean()
    influence = (marked-estimate*total)/total.mean()
    error = influence.std(ddof=1)/np.sqrt(len(panels))
    return dict(estimate=estimate, mcse=error,
                unresolved_fraction=unresolved.mean()/total.mean())


def run(args):
    start = perf_counter()
    model = CoupledModules(args.modules, args.gamma, "circulating",
                           args.graph_seed, args.layout, args.mean_total,
                           shared_edge_signs=True)
    system = LabelBatch(model)
    order = graph_order(model.A)
    rates = model.rate_patterns(args.turnover)
    del rates["uniform"]
    seeds = np.random.SeedSequence(args.seed).spawn(args.batches+1)

    trees, raw, pilot = [], {}, None
    if args.training:
        data, pilot = draw_panel(system, args, args.training, seeds[0],
                                 order, rates, trees)
        raw.update({f"training_{k}": v for k, v in data.items()})
        weights, labels = data["weights"], data["labels"]
        valid = np.isfinite(weights)
        affected = data["affected"] & valid
        if valid.any():
            trees.append(fit_tree(labels[valid], weights[valid]))
        if affected.sum() >= 8:
            trees.append(fit_tree(labels[affected], weights[affected]))

    panels = []
    for i, seed in enumerate(seeds[1:]):
        data, panel = draw_panel(system, args, args.draws, seed, order, rates,
                                 trees)
        raw.update({f"batch_{i}_{k}": v for k, v in data.items()})
        panels.append(panel)
        print(f"Batch {i+1}/{args.batches}, "
              f"marked weight ESS {panel['marked']['ess']:.2f}", flush=True)

    elapsed = perf_counter()-start
    result = dict(config=vars(args), training=pilot, frozen_trees=trees,
                  independent_batches=panels, total=summarize(panels, "total"),
                  marked=summarize(panels, "marked"),
                  fraction=pooled_fraction(panels), seconds=elapsed)
    with (args.output/"trials.npz").open("xb") as stream:
        np.savez_compressed(stream, **raw)

    save_json(args.output/"summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modules", type=int, default=32)
    parser.add_argument("--gamma", type=float, default=.22)
    parser.add_argument("--layout", default="local3")
    parser.add_argument("--graph-seed", type=int, default=41607951)
    parser.add_argument("--turnover", type=float, default=2.)
    parser.add_argument("--epsilon", type=float, default=.12)
    parser.add_argument("--correlation", type=float, default=0.)
    parser.add_argument("--mean-total", type=float, default=1.25)
    parser.add_argument("--training", type=int, default=8192)
    parser.add_argument("--draws", type=int, default=8192)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, required=True)
    parser.set_defaults(outer_weight=.15, broad_weight=.10,
                        central_probabilities=(1/3, .50, .68, .82))
    args = parser.parse_args()
    if (min(args.draws, args.batch, args.modules) < 1 or args.batches < 2
            or args.training < 0 or args.epsilon <= 0
            or abs(args.correlation) >= 1 or args.turnover < 0):
        parser.error("Supply a valid budget, growth law, and turnover")

    args.output.mkdir(parents=True, exist_ok=False)
    run(args)


if __name__ == "__main__":
    main()
