"""Annealed SMC for Gaussian-smoothed ecological equilibrium counts."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import logsumexp

from pyTEMPEH.experiments import interval
from pyTEMPEH.models import ecology, separable_polynomials
from .coupled_modules import (CoupledModules,
                                                     whiten_pair_coefficients)
from .reference_mixture import (GaussianPairMixture,
                                                        local_root_reference,
                                                        module_reference)
from .run_native import coupled_marks
from .separable import (conditional_stable,
                                               exact_counts)
from .storage import save_json


def anchor_geometry(points, anchor):
    """Return base force and local mixture factors for each log abundance."""
    pairs = points.reshape(len(points), anchor.modules, 2)
    difference = pairs[:, :, None, :]-anchor.means
    L = anchor.factors
    a = difference[..., 0]/L[..., 0, 0]
    b = (difference[..., 1]-L[..., 1, 0]*a)/L[..., 1, 1]
    component = -.5*(a*a+b*b)+np.log(anchor.weights)
    component -= np.log(L[..., 0, 0]*L[..., 1, 1])
    weight = np.exp(component-logsumexp(component, axis=-1, keepdims=True))
    dy = b/L[..., 1, 1]
    dx = (a-L[..., 1, 0]*dy)/L[..., 0, 0]
    force = np.stack(((weight*dx).sum(-1), (weight*dy).sum(-1)), axis=-1)
    best = component.argmax(axis=-1)
    factor = L[np.arange(anchor.modules), best]
    return force, factor


def population(model, anchor, epsilon, points):
    """Evaluate the bridge log-density ratio and proposal geometry."""
    batch = getattr(model, "evaluate_batch", None)
    if batch is None:
        rows = [model.evaluate(y, epsilon) for y in points]
        surrogate, derivative, logdet, reference = zip(*rows)
        gradient = np.stack(derivative)
    else:
        surrogate, gradient, logdet, reference = batch(points, epsilon)

    force, factor = anchor_geometry(points, anchor)
    energy = np.subtract(surrogate, logdet)
    energy[~np.isfinite(energy)] = np.inf
    return dict(points=points, energy=energy,
                gradient=gradient.reshape(force.shape), force=force,
                factor=factor, log_reference=np.asarray(reference))


def incremental_weights(energy, delta):
    """Normalize one temperature increment in log space."""
    log_weight = -delta*energy
    log_total = logsumexp(log_weight)
    if not np.isfinite(log_total):
        raise FloatingPointError("No finite incremental normalization")

    weights = np.exp(log_weight-log_total)
    return weights, log_total-np.log(len(energy))


def next_temperature(beta, energy, target):
    """Choose the next rung by conditional ESS for equal current weights."""
    finite = np.isfinite(energy)
    if finite.mean() < target:
        raise FloatingPointError("Too few finite particles for the ESS target")

    offsets = energy[finite]-min(energy[finite])
    threshold = len(energy)*target

    def kish(delta):
        w = np.exp(-delta*offsets)
        return w.sum()**2/(w@w)

    high = 1-beta
    if kish(high) >= threshold:
        return 1.0

    low = 0.0
    for _ in range(44):
        middle = (low+high)/2
        if kish(middle) >= threshold:
            low = middle
        else:
            high = middle

    if beta+low <= beta:
        raise FloatingPointError("Conditional ESS requires a zero increment")

    return beta+low


def proposal_step(beta, cold, hot):
    """Interpolate inverse squared step from the hot end to the cold end."""
    if hot is None:
        return cold

    return ((1-beta)/hot**2+beta/cold**2)**-.5


def resample(weights, rng):
    """Return stratified offspring indices from a random particle order."""
    order = rng.permutation(len(weights))
    cumulative = np.cumsum(weights[order])
    cumulative[-1] = 1
    ranks = (np.arange(len(weights))+rng.random(len(weights)))/len(weights)
    return order[np.searchsorted(cumulative, ranks, side="right")]


def drift(state, beta, step):
    gradient = beta*state["gradient"]+state["force"]
    L = state["factor"]
    rotated = np.einsum("...ji,...j->...i", L, gradient)
    return -.5*step**2*np.einsum("...ij,...j->...i", L, rotated)


def gaussian_log_step(factor, normalized_jump, active=None):
    """Compute Gaussian proposal log density up to shared constants."""
    a = normalized_jump[..., 0]/factor[..., 0, 0]
    b = (normalized_jump[..., 1]-factor[..., 1, 0]*a)/factor[..., 1, 1]
    log_volume = np.log(factor[..., 0, 0]*factor[..., 1, 1])
    values = -.5*(a*a+b*b)-log_volume
    if active is not None:
        values = np.where(active, values, 0.)

    return values.sum(axis=-1)


def adopt(current, proposal, ratio, rng):
    valid = np.isfinite(proposal["energy"]) & np.isfinite(ratio)
    accept = valid & (np.log(rng.random(len(ratio))) < ratio)
    for key in current:
        current[key][accept] = proposal[key][accept]

    return accept.mean()


def mala_move(state, evaluate, beta, step, rng, blocks=None):
    """Use surrogate drift and correct both target and proposal densities."""
    L = state["factor"]
    noise = rng.normal(size=L.shape[:-1])
    shift = drift(state, beta, step)
    jump = shift+step*np.einsum("...ij,...j->...i", L, noise)
    active = None
    n, modules = jump.shape[:2]
    if blocks and blocks < modules:
        order = np.argsort(rng.random((n, modules)), axis=1)
        active = np.zeros((n, modules), dtype=bool)
        active[np.arange(n)[:, None], order[:, :blocks]] = True
        jump = np.where(active[..., None], jump, 0.)

    proposed = evaluate(state["points"]+jump.reshape(state["points"].shape))

    # The same state-independent block choice is conditioned on in reverse.
    forward = gaussian_log_step(L, (jump-shift)/step, active)
    backward = (-jump-drift(proposed, beta, step))/step
    reverse = gaussian_log_step(proposed["factor"], backward, active)
    ratio = proposed["log_reference"]-state["log_reference"]
    ratio += beta*(state["energy"]-proposed["energy"])+reverse-forward
    return adopt(state, proposed, ratio, rng)


def pair_refresh(state, evaluate, anchor, beta, rng):
    """Refresh one random pair per particle from its normalized base law."""
    n = len(state["points"])
    pair = rng.integers(anchor.modules, size=n)
    component = rng.choice(len(anchor.weights), size=n, p=anchor.weights)
    noise = rng.normal(size=(n, 2))
    value = anchor.means[pair, component]
    value += np.einsum("...ij,...j->...i",
                       anchor.factors[pair, component], noise)
    chart = state["points"].copy()
    chart.reshape(n, anchor.modules, 2)[np.arange(n), pair] = value
    proposed = evaluate(chart)
    return adopt(state, proposed, beta*(state["energy"]-proposed["energy"]),
                 rng)


def sample_smc(model, anchor, epsilon, args, rng, schedule=None):
    """Anneal a resampled particle system to the native cold target."""
    n = args.particles

    def evaluate(points):
        return population(model, anchor, epsilon, points)

    start = process_time()
    state = evaluate(anchor.draw((n,), rng))
    calls = n
    ancestor = np.arange(n)
    beta = log_z = 0.
    history = []
    hot = args.hot_step
    for stage in range(args.max_stages):
        try:
            target = (next_temperature(beta, state["energy"], args.ess)
                      if schedule is None else schedule[stage+1])
            weight, increment = incremental_weights(state["energy"],
                                                    target-beta)
        except FloatingPointError as error:
            return dict(status=str(error), stages=history, density_calls=calls,
                        core_seconds=process_time()-start), None

        child = resample(weight, rng)
        state = {key: value[child] for key, value in state.items()}
        ancestor = ancestor[child]
        family = np.bincount(ancestor, minlength=n)/n
        beta, log_z = target, log_z+increment
        step = proposal_step(beta, args.step, hot)
        rates = [mala_move(state, evaluate, beta, step, rng, args.mala_blocks)
                 for _ in range(args.moves)]
        refresh = [pair_refresh(state, evaluate, anchor, beta, rng)
                   for _ in range(args.refreshes)]
        calls += n*(args.moves+args.refreshes)
        history.append(dict(beta=beta, log_increment=increment,
                            weight_ess=1/(weight@weight),
                            max_increment_weight=weight.max(),
                            ancestor_families=np.count_nonzero(family),
                            ancestor_ess=1/(family@family),
                            step=step,
                            mala_acceptance=np.mean(rates),
                            refresh_acceptance=np.mean(refresh)
                            if refresh else None))
        if beta == 1:
            summary = dict(status="completed", log_normalizer=log_z,
                           stages=history, density_calls=calls,
                           core_seconds=process_time()-start)
            return summary, (state["points"], ancestor)

    return dict(status="temperature budget exhausted", stages=history,
                density_calls=calls, core_seconds=process_time()-start), None


def model_for(args):
    if args.family == "separable":
        powers, coef = separable_polynomials(2, 3)
        model = ecology(powers, coef, residual="growth")
        grid = np.array(list(product((.25, .75, 1.25), repeat=2)))
        anchor = local_root_reference(model, grid, args.epsilon, args.spread)
        return anchor.bind(model), anchor, None

    instance = CoupledModules(args.modules, args.coupling, args.reciprocity,
                              args.graph_seed, args.layout, args.mean_total,
                              True)
    powers, coef = instance.coefficients()
    if args.correlation:
        coef = whiten_pair_coefficients(coef, args.correlation)

    model = ecology(powers, coef, residual="growth")
    if args.paired_reference is None:
        anchor = module_reference(instance, args.epsilon, 0., args.spread,
                                  args.correlation, True)
    else:
        with np.load(args.paired_reference) as data:
            anchor = GaussianPairMixture(data["means"], data["factors"],
                                         data["weights"])
        if anchor.modules != instance.m:
            raise ValueError("Pair reference and model dimensions differ")

    return anchor.bind(model), anchor, instance


def classify(points, instance, turnover):
    """Return class mark and explicit unresolved indicators per particle."""
    unique, inverse = np.unique(points, axis=0, return_inverse=True)
    abundance = np.exp(unique)
    if instance is None:
        _, index, _, _ = conditional_stable(abundance, 3)
        return (index[inverse] == 0), np.zeros(len(points), dtype=bool)

    index = coupled_marks(instance, abundance, turnover)
    a, b = index["within"][inverse], index["across"][inverse]
    unknown = (a < 0) | (b < 0)
    return (a != b) & ~unknown, unknown


def summarize(rows):
    valid = [row for row in rows if row["status"] == "completed"]
    if len(valid) < len(rows):
        return dict(completed=len(valid), requested=len(rows))

    count = np.array([r["count"] for r in valid])
    marked = np.array([r["marked_count"] for r in valid])
    prevalence = marked.mean()/count.mean()
    influence = (marked-prevalence*count)/count.mean()
    uncertainty = interval(prevalence+influence)
    unknown = np.array([r["unknown"]/r["particles"] for r in valid])
    upper = prevalence+(count@unknown)/count.sum()
    return dict(completed=len(valid), requested=len(rows),
                count=interval(count), marked_count=interval(marked),
                prevalence=uncertainty,
                prevalence_if_all_unresolved_affected=upper,
                mean_particle_prevalence=interval(
                    [r["particle_prevalence"] for r in valid]))


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    model, anchor, instance = model_for(args)
    log_noise_volume = model.dimension*np.log(np.sqrt(2*np.pi)*args.epsilon)
    schedule = (None if args.ladder is None
                else np.asarray(json.loads(args.ladder.read_text())))
    if schedule is not None:
        if not (schedule.ndim == 1 and 2 <= len(schedule) <= args.max_stages+1
                and schedule[0] == 0 and schedule[-1] == 1
                and np.all(np.diff(schedule) > 0)):
            raise ValueError("Use an increasing ladder from zero to one")

    archive = dict(anchor_means=anchor.means, anchor_factors=anchor.factors,
                   anchor_weights=anchor.weights)
    rows = []
    seeds = np.random.SeedSequence(args.seed).spawn(args.replicates)
    for i, seed in enumerate(seeds):
        batch_start = process_time()
        row, raw = sample_smc(model, anchor, args.epsilon, args,
                              np.random.default_rng(seed), schedule)
        proposed = len(row["stages"])*args.particles
        row.update(mala_proposals=proposed*args.moves,
                   pair_proposals=proposed*args.refreshes,
                   seed_spawn_key=seed.spawn_key)
        if raw is not None:
            points, ancestor = raw
            marked, unknown = classify(points, instance, args.turnover)
            count = np.exp(row["log_normalizer"]-log_noise_volume)
            row.update(count=count, marked_count=count*marked.mean(),
                       particle_prevalence=marked.mean(), hits=marked.sum(),
                       unknown=unknown.sum(), particles=len(points),
                       hit_families=len(np.unique(ancestor[marked])),
                       distinct_final=len(np.unique(points, axis=0)))
            for key, value in (("chart", points), ("ancestor", ancestor),
                               ("mark", marked), ("unknown", unknown)):
                archive[f"{key}_{i}"] = value

        row["total_core_seconds"] = process_time()-batch_start
        rows.append(row)
        print(f"SMC {i+1}/{len(seeds)} {row['status']}, "
              f"{len(row['stages'])} temperatures, "
              f"{row['total_core_seconds']:.1f} CPU seconds", flush=True)

    truth = exact_counts(2, 3, args.epsilon) if instance is None else None
    if truth is not None:
        truth = {key: truth[key] for key in ("total", "stable")}

    np.savez_compressed(args.output/"particles.npz", **archive)
    for row in rows:
        if row["status"] == "completed":
            ladder = [0., *[stage["beta"] for stage in row["stages"]]]
            save_json(args.output/"ladder.json", ladder)
            break

    mark = "stable" if instance is None else "turnover_index_change"
    save_json(args.output/"summary.json", dict(config=vars(args), batches=rows,
              summary=summarize(rows), dimension=model.dimension, mark=mark,
              batch_evaluation=hasattr(model, "evaluate_batch"),
              truth=truth, elapsed_seconds=perf_counter()-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=("coupled", "separable"),
                        default="coupled")
    parser.add_argument("--seed", type=int, default=617843931)
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--moves", type=int, default=2)
    parser.add_argument("--mala-blocks", type=int)
    parser.add_argument("--refreshes", type=int, default=1)
    parser.add_argument("--step", type=float, default=.45)
    parser.add_argument("--hot-step", type=float)
    parser.add_argument("--ess", type=float, default=.75)
    parser.add_argument("--max-stages", type=int, default=250)
    parser.add_argument("--ladder", type=Path)
    parser.add_argument("--modules", type=int, default=32)
    parser.add_argument("--graph-seed", type=int, default=41607951)
    parser.add_argument("--layout", choices=("ring", "local3", "mixed3"),
                        default="local3")
    parser.add_argument("--reciprocity", choices=("circulating", "reciprocal"),
                        default="circulating")
    parser.add_argument("--epsilon", type=float, default=.12)
    parser.add_argument("--coupling", type=float, default=.22)
    parser.add_argument("--correlation", type=float, default=0.)
    parser.add_argument("--mean-total", type=float, default=1.25)
    parser.add_argument("--spread", type=float, default=1.)
    parser.add_argument("--paired-reference", type=Path)
    parser.add_argument("--turnover", type=float, default=2.)
    args = parser.parse_args()
    if args.particles < 2 or min(args.replicates, args.moves,
                                args.max_stages) < 1:
        parser.error("Use at least two particles and positive runs and moves")
    if args.refreshes < 0 or (args.mala_blocks is not None
                             and args.mala_blocks < 1):
        parser.error("Use nonnegative refreshes and positive block counts")
    if min(args.step, args.epsilon, args.spread) <= 0:
        parser.error("Use positive step, width, and anchor spread")
    if args.hot_step is not None and not np.isfinite(args.hot_step):
        parser.error("Use a finite hot step")
    if args.hot_step is not None and args.hot_step <= 0:
        parser.error("Use a positive hot step")
    if not 0 < args.ess < 1 or not -1 < args.correlation < 1:
        parser.error("Use an interior ESS fraction and correlation")
    if args.family == "separable" and args.correlation:
        parser.error("Separable validation needs independent noise")
    if args.family == "separable" and args.paired_reference is not None:
        parser.error("Shared pair references are for the coupled model")

    run(args)


if __name__ == "__main__":
    main()
