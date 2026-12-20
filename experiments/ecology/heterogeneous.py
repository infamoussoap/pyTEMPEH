"""Native equilibrium sampling for individual-species competitive networks."""

import argparse
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtr

from pyTEMPEH.experiments import _ess, _rates, count_ensemble, interval
from pyTEMPEH.models import ecology
from pyTEMPEH.sampler import SamplerConfig, print_progress, sample
from .coupled_modules import instability_index
from .reference_mixture import GaussianPairMixture
from .run_native import bridge_ratios, half_counts
from .run_native import robust_ladder
from .storage import save_json


def random_interactions(species, rng):
    """Draw a strongly connected, degree- and weight-heterogeneous graph."""
    order = rng.permutation(species)
    backbone = np.empty(species, dtype=int)
    backbone[order] = np.roll(order, -1)
    fitness = rng.lognormal(0., .55, species)
    incoming = np.clip(2+rng.poisson(1.6, species), 2, species-1)
    pairwise = np.zeros((species, species))
    triplets, strengths = [], []
    for i, degree in enumerate(incoming):
        possible = np.arange(species)
        possible = possible[(possible != i) & (possible != backbone[i])]
        probability = fitness[possible]/fitness[possible].sum()
        neighbors = rng.choice(possible, int(degree)-1, replace=False,
                               p=probability)
        neighbors = np.r_[backbone[i], neighbors]
        weights = rng.lognormal(0., .45, degree)
        gain = rng.uniform(.75, 1.25)
        pairwise[i, neighbors] = gain*weights/weights.sum()

        pairs = list(combinations(neighbors, 2))
        chosen = rng.choice(len(pairs), min(3, len(pairs)), replace=False)
        weights = rng.lognormal(0., .5, len(chosen))
        for j, weight in zip(chosen, weights/weights.sum()):
            triplets.append((i, *pairs[j]))
            strengths.append(gain*weight)

    return pairwise, np.asarray(triplets), np.asarray(strengths)


class HeterogeneousNetwork:
    """An asymmetric, higher-order competitive network of individual species.

    Heterogeneous cubic growth sets intrinsic low and high stable branches.
    Linear competition and weighted three-species terms connect them without
    a repeated module or a pressure/contrast decomposition.
    """

    def __init__(self, species, coupling, seed, triad_strength=.45):
        self.species, self.coupling, self.seed = species, coupling, seed
        self.triad_strength = triad_strength
        graph, growth = np.random.SeedSequence(seed).spawn(2)
        self.A, self.triads, base = random_interactions(
            species, np.random.default_rng(graph))
        self.B = triad_strength*base
        self.i, self.j, self.k = self.triads.T

        rng = np.random.default_rng(growth)
        middle = rng.uniform(.75, 1.35, species)
        left = middle*rng.uniform(.30, .64, species)
        right = middle*rng.uniform(.32, .72, species)
        self.roots = np.column_stack((middle-left, middle, middle+right))
        self.intensity = rng.uniform(.75, 1.35, species)/(left*right)
        self.cubic = -self.intensity[:, None]*np.array([
            np.poly(row)[::-1] for row in self.roots])
        self.reference_x = middle*rng.uniform(.85, 1.15, species)
        self.offset = self.interactions(self.reference_x[None])[0]

    def interactions(self, x):
        out = x @ self.A.T
        values = self.B*x[:, self.j]*x[:, self.k]
        np.add.at(out.T, self.i, values.T)
        return out

    def evaluate(self, x):
        """Compute the physical growth residual at abundance rows."""
        values = (x[..., :, None]-self.roots).prod(axis=-1)
        return (-self.intensity*values
                + self.coupling*(self.offset-self.interactions(x)))

    def jacobian(self, x):
        """Differentiate per-capita growth with respect to abundances."""
        d = self.species
        out = np.broadcast_to(-self.coupling*self.A, (len(x), d, d)).copy()
        c = self.cubic
        slopes = c[:, 1]+x*(2*c[:, 2]+3*c[:, 3]*x)
        inds = np.arange(d)
        out[:, inds, inds] = slopes
        np.add.at(out, (slice(None), self.i, self.j),
                  -self.coupling*self.B*x[:, self.k])
        np.add.at(out, (slice(None), self.i, self.k),
                  -self.coupling*self.B*x[:, self.j])
        return out

    def coefficients(self):
        """Return sparse-exponent and equation arrays for the native model."""
        terms = {(): self.cubic[:, 0]+self.coupling*self.offset}
        linear = np.diag(self.cubic[:, 1])-self.coupling*self.A
        for i in range(self.species):
            terms[(i,)] = linear[:, i]
            for order in (2, 3):
                coefficient = np.zeros(self.species)
                coefficient[i] = self.cubic[i, order]
                terms[(i,)*order] = coefficient

        for (i, j, k), coefficient in zip(self.triads, self.B):
            key = min(j, k), max(j, k)
            if key not in terms:
                terms[key] = np.zeros(self.species)

            terms[key][i] -= self.coupling*coefficient

        exponents = [np.bincount(term, minlength=self.species) if term else
                     np.zeros(self.species, int) for term in terms]
        return np.asarray(exponents), np.asarray(list(terms.values()))

    def exact_uncoupled(self, width):
        """Integrate the positive-root count of each uncoupled cubic."""
        values = []
        for c in self.cubic:
            turning = np.sort(np.roots([3*c[3], 2*c[2], c[1]]))
            f = np.polynomial.polynomial.polyval(turning, c)
            lower, upper = ndtr(f/width)
            first = ndtr(c[0]/width)-lower
            values.append((first+2*upper-lower, first+upper))

        feasible, stable = np.prod(values, axis=0)
        return dict(expected_feasible=feasible, expected_stable=stable,
                    nominal_feasible=3**self.species,
                    nominal_stable=2**self.species)

    def turnover(self, ratios, seed):
        """Give two independent placements of a shared rate multiset."""
        rng = np.random.default_rng(seed)
        order_a = rng.permutation(self.species)
        order_b = rng.permutation(self.species)
        log_rates = np.log(ratios)[:, None]*np.linspace(-.5, .5, self.species)
        return np.exp(np.stack((log_rates[:, order_a], log_rates[:, order_b]),
                               axis=1))

    def reference(self, width, spread):
        """Group independent univariate mixtures to bind the native anchor."""
        c = self.cubic
        roots = self.roots
        slope = c[:, 1, None]+roots*(2*c[:, 2, None]+3*c[:, 3, None]*roots)
        scale = 1.4*width/abs(roots*slope)+.40*self.coupling
        scale = np.column_stack((np.clip(scale, .07, .72),
                                 np.full(self.species, 1.10)))
        means = np.log(np.column_stack((roots, roots[:, 1])))
        first, second = map(np.ravel, np.indices((4, 4)))
        locations = np.stack((means[::2, first], means[1::2, second]), axis=-1)
        factors = np.zeros((*locations.shape, 2))
        factors[..., 0, 0] = spread*scale[::2, first]
        factors[..., 1, 1] = spread*scale[1::2, second]
        weights = np.array([.31, .31, .31, .07])
        return GaussianPairMixture(locations, factors,
                                   weights[first]*weights[second])


def indices(network, x, rates):
    """Record paired instability indices and check the real-root parity."""
    num_rates, replicates, d = rates.shape
    out = np.empty((len(x), num_rates, replicates), dtype=int)
    for start in range(0, len(x), 96):
        end = min(start+96, len(x))
        positions = x[start:end]
        jac = network.jacobian(positions)
        sign = (-1)**d*np.linalg.slogdet(jac)[0]
        community = positions[..., None]*jac
        for rate, placement in np.ndindex(num_rates, replicates):
            scale = rates[rate, placement, :, None]
            values = instability_index(np.linalg.eigvals(scale*community))
            agrees = (-1)**(values % 2) == sign
            out[start:end, rate, placement] = np.where(agrees, values, -1)

    return out


def paired_marks(mark):
    valid = (mark >= 0).all(axis=-1)
    differing = mark[..., 0] != mark[..., 1]
    return valid & differing, ~valid


def run(args):
    started = perf_counter()
    network = HeterogeneousNetwork(args.species, args.coupling,
                                   args.model_seed, args.triad_strength)
    ref = network.reference(args.epsilon, args.spread)
    powers, coefficients = network.coefficients()
    model = ref.bind(ecology(powers, coefficients, residual="growth"))
    rng = np.random.default_rng(args.seed)
    beta, overlap = robust_ladder(model, args.epsilon, args.replicas, rng,
                                  args.pilot_draws, .75, ref)
    config = SamplerConfig()
    config.workers, config.draws = args.workers, args.draws
    config.epsilon, config.seed = args.epsilon, args.seed
    config.windows, config.window = args.windows, args.window
    config.calibration, config.settle = args.calibration, args.settle
    config.anchor_jump_interval = 3
    config.metric_block = 1
    starts = ref.draw((5, len(beta)), rng)

    args.output.mkdir(parents=True, exist_ok=False)
    begin = perf_counter()
    result = sample(model, starts, beta, config, progress=print_progress)
    wall = perf_counter()-begin

    rates = network.turnover(np.array(args.turnover_ratios), args.rate_seed)
    log_volume = args.species*np.log(np.sqrt(2*np.pi)*args.epsilon)
    positions, marks, rows, hits, unknown = [], [], [], [], []
    for ensemble in result:
        row = count_ensemble(ensemble, args.epsilon, 0.)
        halves = half_counts(ensemble, 0., log_volume)
        bridge, overlap_j = bridge_ratios(ensemble, row["log_stone_ratios"])
        bridge_count = sum(bridge)-log_volume if None not in bridge else None
        z = ensemble["positions"][::args.stride]
        x = z/(1-z.sum(axis=1, keepdims=True))
        mark = indices(network, x, rates)
        changed, unresolved = paired_marks(mark)
        split = len(mark)//2
        row.update(half_log_count=halves, bridge_log_count=bridge_count,
                   bridge_overlap=overlap_j, seconds=ensemble["seconds"],
                   counts=ensemble["counts"], beta=ensemble["beta"],
                   share_halves=[changed[:split].mean(0),
                                 changed[split:].mean(0)])
        positions.append(z)
        marks.append(mark)
        hits.append(changed)
        unknown.append(unresolved)
        rows.append(row)

    count = np.asarray([row["smoothed_count"] for row in rows])
    hits, unknown = np.asarray(hits), np.asarray(unknown)
    report = []
    for j, ratio in enumerate(args.turnover_ratios):
        known = hits[:, :, j]
        uncertain = unknown[:, :, j].mean(axis=1)
        probabilities = known.mean(axis=1)
        report.append(dict(turnover_ratio=ratio, lower=interval(probabilities),
                           upper=interval(probabilities+uncertain),
                           unclassified=interval(uncertain),
                           affected_count=interval(count*probabilities),
                           indicator_ess=_ess(known)))

    with (args.output/"samples.npz").open("xb") as stream:
        np.savez_compressed(stream, positions=positions, index=marks,
                            rates=rates, powers=powers,
                            coefficients=coefficients,
                            intrinsic_roots=network.roots, pairwise=network.A,
                            triplets=network.triads, strengths=network.B)
    exact = (network.exact_uncoupled(args.epsilon) if args.coupling == 0
             else None)
    summary = dict(config=vars(args), expected_count=interval(count),
                   exact=exact, report=report, sampler_seconds=wall,
                   wall_seconds=perf_counter()-started, pilot=overlap,
                   ensembles=rows, **_rates(result))
    save_json(args.output/"summary.json", summary)
    print(summary["expected_count"], report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--species", type=int, default=16)
    parser.add_argument("--model-seed", "--graph-seed", type=int,
                        default=271108509)
    parser.add_argument("--rate-seed", type=int, default=895616273)
    parser.add_argument("--seed", type=int, default=45060631)
    parser.add_argument("--coupling", type=float, default=.4)
    parser.add_argument("--triad-strength", type=float, default=.45)
    parser.add_argument("--epsilon", type=float, default=.085)
    parser.add_argument("--turnover-ratios", nargs="+", type=float,
                        default=[1., 1.5, 2., 4.])
    parser.add_argument("--replicas", type=int, default=32)
    parser.add_argument("--draws", type=int, default=12000)
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--window", type=int, default=600)
    parser.add_argument("--calibration", type=int, default=2400)
    parser.add_argument("--settle", type=int, default=1800)
    parser.add_argument("--pilot-draws", type=int, default=768)
    parser.add_argument("--spread", type=float, default=1.)
    args = parser.parse_args()
    if args.species < 4 or args.species % 2:
        parser.error("Use an even number of species of at least four")
    if min(args.coupling, args.triad_strength) < 0:
        parser.error("Strengths must be nonnegative")
    if min(args.turnover_ratios) < 1:
        parser.error("Turnover ratios must be at least one")
    if args.epsilon <= 0 or args.spread <= 0 or args.replicas < 3:
        parser.error("Use positive widths and at least three replicas")
    if min(args.stride, args.workers) < 1 or args.draws <= args.stride:
        parser.error("Draws must exceed stride and worker count be positive")
    run(args)


if __name__ == "__main__":
    main()
