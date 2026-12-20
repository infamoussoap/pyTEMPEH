"""Independent count references from a tree determinant envelope."""

import argparse
import ctypes
from functools import lru_cache
from hashlib import sha256
from math import log, sqrt
import os
from pathlib import Path
import subprocess
from tempfile import gettempdir
from time import monotonic

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t

from pyTEMPEH.models import incidence

from .run_cactus import write_json
from .run_graphs import make_pair


SEEDS = (8745339, 57321919, 22804111, 18394724)
WIDTHS = (.15, .20, .30, .40, .60)
STREAM = 267474299
INTEGER_PTR = ctypes.POINTER(ctypes.c_int)
REAL_PTR = ctypes.POINTER(ctypes.c_double)


@lru_cache(maxsize=1)
def _load_wilson():
    source = Path(__file__).with_name("tree_wilson.cpp")
    digest = sha256(source.read_bytes()).hexdigest()[:12]
    library = Path(gettempdir())/f"kuramoto_wilson_{digest}.so"
    if not library.exists():
        target = library.with_suffix(f".{os.getpid()}.so")
        command = [os.environ.get("CXX", "c++"), "-std=c++17", "-O3",
                   "-fPIC", "-shared", "-Wall", "-Wextra", str(source),
                   "-o", str(target)]
        subprocess.run(command, check=True)
        target.replace(library)

    draw = ctypes.CDLL(str(library)).draw_wilson
    draw.argtypes = [ctypes.c_int, ctypes.c_int, INTEGER_PTR, INTEGER_PTR,
                     INTEGER_PTR, REAL_PTR, ctypes.c_uint64, REAL_PTR,
                     INTEGER_PTR]
    draw.restype = None
    return draw


class TreeEnvelope:
    """Sample the positive tree-polynomial envelope on a pinned phase chart.

    Draw a spanning tree with probability proportional to its weight product
    via weighted Wilson walks. The spanning-tree edge phases have density
    absolute cosine divided by four, independent conditional on the tree.
    """

    def __init__(self, n, edges, weights):
        edges = np.asarray(edges)
        if (n < 2 or edges.ndim != 2 or edges.shape[1] != 2
                or not np.issubdtype(edges.dtype, np.integer)
                or np.any(edges < 0) or np.any(edges >= n)
                or np.any(edges[:, 0] == edges[:, 1])):
            raise ValueError("Use a positively weighted loop-free graph")
        weights = np.broadcast_to(np.asarray(weights, dtype=float), len(edges))
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("Use positive and finite edge weights")

        self.n = n
        self.edges = edges
        self.weights = weights
        self.B = incidence(n, edges)
        self.abs_reduced_T = abs(self.B[:-1].T).copy()
        self.diagonal = np.arange(n-1)
        self.inner = np.flatnonzero((edges < n-1).all(axis=1))
        internal = np.sort(edges[self.inner], axis=1)
        unique, first, inverse = np.unique(internal, axis=0, return_index=True,
                                           return_inverse=True)
        self.u, self.v = unique.T
        self.aggregate = None
        if len(unique) == len(internal):
            self.inner = self.inner[first]
        else:
            self.aggregate = np.eye(len(unique))[inverse.ravel()]

        self.offsets, self.neighbors, self.edge_ids, self.cumulative = (
            self._adjacency())
        sign, log_tau = np.linalg.slogdet(self._laplacians(weights[None]))
        if sign[0] <= 0 or not np.isfinite(log_tau[0]):
            raise FloatingPointError("The weighted tree sum is not positive")
        self.log_tau = float(log_tau[0])
        self.log_normalizer = log(n)/2+(n-1)*log(4)+self.log_tau

    def _adjacency(self):
        neighbors = [[] for _ in range(self.n)]
        for k, ((u, v), weight) in enumerate(zip(self.edges, self.weights)):
            neighbors[u].append((int(v), k, weight))
            neighbors[v].append((int(u), k, weight))

        reached, pending = {self.n-1}, [self.n-1]
        while pending:
            u = pending.pop()
            for v, _, _ in neighbors[u]:
                if v not in reached:
                    reached.add(v)
                    pending.append(v)
        if len(reached) != self.n:
            raise ValueError("Use a connected graph")

        offsets, vertices, ids, mass = [0], [], [], []
        for row in neighbors:
            total = 0.0
            for v, edge, weight in row:
                following = total+weight
                if not np.isfinite(following) or following <= total:
                    raise ValueError("Weights exceed the Wilson sampler range")
                total = following
                vertices.append(v)
                ids.append(edge)
                mass.append(total)
            offsets.append(len(vertices))
        return (np.asarray(offsets, dtype=np.intc),
                np.asarray(vertices, dtype=np.intc),
                np.asarray(ids, dtype=np.intc), np.asarray(mass, dtype=float))

    def _laplacians(self, strengths):
        shape = (len(strengths), self.n-1, self.n-1)
        L = np.zeros(shape)
        L[:, self.diagonal, self.diagonal] = strengths @ self.abs_reduced_T
        off_diagonal = -strengths[:, self.inner]
        if self.aggregate is not None:
            off_diagonal = off_diagonal @ self.aggregate
        L[:, self.u, self.v] = off_diagonal
        L[:, self.v, self.u] = off_diagonal
        return L

    def draw(self, draws, seed, *, return_trees=False):
        """Draw pinned phases and, optionally, every selected parent edge.

        Parameters
        ----------
        draws : int
            Number of independent proposals.
        seed : int
            Unsigned 64-bit seed for the weighted walk and edge phases.
        return_trees : bool
            Whether to retain the parent edge for each unpinned vertex.

        Returns
        -------
        phases : (draws, n-1) np.ndarray
            Phase differences from the last vertex, wrapped into [-pi, pi].
        trees : (draws, n-1) np.ndarray or None
            Edge index towards the pin for each unpinned vertex.
        """
        if not 0 < draws < 2**31 or not 0 <= seed < 2**64:
            raise ValueError("Draw count or seed outside the native range")
        x = np.empty((draws, self.n-1))
        tree = np.empty(x.shape, dtype=np.intc) if return_trees else None
        tree_ptr = None if tree is None else tree.ctypes.data_as(INTEGER_PTR)
        draw = _load_wilson()
        draw(self.n, draws, self.offsets.ctypes.data_as(INTEGER_PTR),
             self.neighbors.ctypes.data_as(INTEGER_PTR),
             self.edge_ids.ctypes.data_as(INTEGER_PTR),
             self.cumulative.ctypes.data_as(REAL_PTR), seed,
             x.ctypes.data_as(REAL_PTR), tree_ptr)
        return x, tree

    def terms(self, x, omega):
        """Evaluate residual squares and log determinant-envelope ratios.

        Parameters
        ----------
        x : (draws, n-1) np.ndarray
            Phases in the convention of draw.
        omega : (n,) np.ndarray
            Centered oscillator frequencies.

        Returns
        -------
        square : (draws,) np.ndarray
            Full residual norm squared, equivalent to orthonormal norm squared.
        log_ratio : (draws,) np.ndarray
            Logarithm of the absolute signed determinant over the envelope.
        """
        theta = x @ self.B[:-1]
        F = omega-(self.weights*np.sin(theta)) @ self.B.T
        square = np.einsum("ij,ij->i", F, F)
        strengths = self.weights*np.cos(theta)
        _, log_signed = np.linalg.slogdet(self._laplacians(strengths))
        positive = self._laplacians(abs(strengths))
        sign, log_envelope = np.linalg.slogdet(positive)
        if np.any(sign <= 0) or not np.isfinite(log_envelope).all():
            raise FloatingPointError("Envelope vanished at a proposed point")
        log_ratio = log_signed-log_envelope
        if np.isnan(log_ratio).any() or log_ratio.max() > 5e-9:
            raise FloatingPointError("Envelope bound exceeded numerically")
        return square, log_ratio


def _shifted_interval(log_mean, relative_radius):
    low = (log_mean+np.log1p(-relative_radius)
           if relative_radius < 1 else None)
    return [low, log_mean+np.log1p(relative_radius)]


def _bounded_interval(log_mean, log_radius, log_factor):
    lower = (log_mean+np.log1p(-np.exp(log_radius-log_mean))+log_factor
             if log_radius < log_mean else None)
    upper = min(0, np.logaddexp(log_mean, log_radius))+log_factor
    return [lower, upper]


def summarize(log_weights, log_factor):
    """Estimate a bounded-weight integral and independent-replicate error."""
    offset = float(log_weights.max())
    if not np.isfinite(offset):
        raise FloatingPointError("Every importance weight vanished")
    weights = np.exp(log_weights-offset)
    flat = weights.ravel()
    draws = flat.size
    total = flat.sum()
    log_mean = offset+log(total/draws)
    extreme_share = 1/total
    ess = total**2/(flat @ flat)
    iid_rel = sqrt(max(0, draws/ess-1)/(draws-1))
    replicate_means = weights.mean(axis=1)
    batches = len(replicate_means)
    batch_rel = replicate_means.std(ddof=1)/(sqrt(batches)*flat.mean())

    log_integral = log_mean+log_factor
    radius = t.ppf(.975, batches-1)*batch_rel
    # Each proposal is independent and every raw weight is between 0 and 1.
    hoeffding = log(log(40)/(2*draws))/2
    bernstein_scale = (log_mean+log(iid_rel)+log(2*log(80))/2
                       if iid_rel > 0 else -np.inf)
    bernstein_limit = log(7*log(80)/(3*(draws-1)))
    bernstein = np.logaddexp(bernstein_scale, bernstein_limit)
    return dict(log_estimate=log_integral, effective_samples=ess,
                log_mean_weight=log_mean, draws=draws,
                max_weight=np.exp(offset), max_normalized_weight=extreme_share,
                relative_iid_mcse=iid_rel, relative_replicate_mcse=batch_rel,
                replicate_log_estimates=[
                    offset+log(w)+log_factor if w > 0 else None
                    for w in replicate_means],
                log_replicate_interval_95=_shifted_interval(log_integral,
                                                           radius),
                log_hoeffding_interval_95=_bounded_interval(
                    log_mean, hoeffding, log_factor),
                log_empirical_bernstein_interval_95=_bounded_interval(
                    log_mean, bernstein, log_factor))


def estimate(square, log_raw_ratio, log_normalizer, scales, dim):
    """Use shared IID weights to estimate determinant volume and all widths."""
    log_ratio = np.minimum(0, log_raw_ratio)
    area = summarize(log_ratio, log_normalizer)
    reference_weight = np.exp(log_ratio.ravel()-logsumexp(log_ratio))
    k = square.size
    values = []
    for e in scales:
        log_factor = log_normalizer-dim*log(sqrt(2*np.pi)*e)
        smoothing = -square/(2*e*e)
        kernel = log_ratio+smoothing
        row = summarize(kernel, log_factor)
        weight = np.exp(kernel.ravel()-logsumexp(kernel))
        influence = weight-reference_weight
        smooth_ess = np.exp(2*logsumexp(smoothing)-logsumexp(2*smoothing))
        values.append(dict(
            epsilon=e, **row, residual_kernel_effective_samples=smooth_ess,
            log_attenuation=row["log_mean_weight"]-area["log_mean_weight"],
            log_attenuation_iid_mcse=sqrt((influence @ influence)*k/(k-1)),
            mean_residual_square=float(weight @ square.ravel())))
    return dict(log_proposal_normalizer=log_normalizer,
                maximum_raw_log_ratio=log_raw_ratio.max(),
                mean_residual_square=float(reference_weight @ square.ravel()),
                area=area, finite=values)


def _compare(left, right):
    """Compare independent estimates of the two matched networks."""
    keys = ("relative_iid_mcse", "relative_replicate_mcse")
    iid, batch = [np.hypot(left[k], right[k]) for k in keys]
    difference = right["log_estimate"]-left["log_estimate"]
    return dict(log_regular_over_lattice=difference, log_ratio_iid_mcse=iid,
                log_ratio_replicate_mcse=batch,
                min_effective_samples=min(left["effective_samples"],
                                          right["effective_samples"]))


def sample_envelope_terms(model, omega, draws, seeds, batch):
    """Evaluate residual and determinant weights in independent blocks."""
    shape = (len(seeds), draws)
    square, log_ratio = np.empty(shape), np.empty(shape)
    for b, seed in enumerate(seeds):
        x, _ = model.draw(draws, int(seed))
        for lo in range(0, draws, batch):
            hi = min(lo+batch, draws)
            terms = model.terms(x[lo:hi], omega)
            square[b, lo:hi], log_ratio[b, lo:hi] = terms

    return square, log_ratio


def run(args, seed):
    summary = args.output/f"pair_{seed}.json"
    raw_path = args.output/f"pair_{seed}_raw.npz"
    if summary.exists() or raw_path.exists():
        raise FileExistsError(f"Choose a fresh output for pair {seed}")

    start = monotonic()
    omega, graphs = make_pair(args.nodes, seed, args.disorder)
    raw = dict(omega=omega, epsilon=np.asarray(args.epsilon),
               weight=args.weight)
    results = {}
    shape = (args.replicates, 2**args.power)
    for i, (label, edges) in enumerate(graphs.items()):
        begin = monotonic()
        model = TreeEnvelope(args.nodes, edges, args.weight)
        seeds = np.random.SeedSequence([seed, args.stream, i]).generate_state(
            args.replicates, dtype=np.uint64)
        square, log_ratio = sample_envelope_terms(model, omega, shape[1],
                                                  seeds, args.batch)

        result = estimate(square, log_ratio, model.log_normalizer,
                          args.epsilon, model.n-1)
        result.update(seconds=monotonic()-begin,
                      log_weighted_tree_count=model.log_tau)
        results[label] = result
        raw[f"{label}_edges"] = edges
        raw[f"{label}_seeds"] = seeds
        raw[f"{label}_square"] = square
        raw[f"{label}_log_ratio"] = log_ratio

    a, b = (results[k] for k in ("lattice", "regular"))
    contrasts = []
    for left, right in zip(a["finite"], b["finite"]):
        attenuation = right["log_attenuation"]-left["log_attenuation"]
        error = np.hypot(left["log_attenuation_iid_mcse"],
                         right["log_attenuation_iid_mcse"])
        contrasts.append(dict(
            epsilon=left["epsilon"], **_compare(left, right),
            log_attenuation_contrast=attenuation,
            log_attenuation_contrast_iid_mcse=error))
    trees = b["log_weighted_tree_count"]-a["log_weighted_tree_count"]
    cancellation = b["area"]["log_mean_weight"]-a["area"]["log_mean_weight"]
    np.savez_compressed(raw_path, **raw)
    write_json(summary, dict(config=vars(args), seed=seed, estimates=results,
                             area_contrast=_compare(a["area"], b["area"]),
                             log_weighted_tree_count_contrast=trees,
                             log_cancellation_contrast=cancellation,
                             finite_contrasts=contrasts,
                             wall_seconds=monotonic()-start))
    print(seed, [(r["epsilon"], round(r["log_regular_over_lattice"], 3),
                  round(r["log_ratio_iid_mcse"], 3),
                  round(r["min_effective_samples"])) for r in contrasts],
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=25)
    parser.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epsilon", type=float, nargs="+", default=WIDTHS)
    parser.add_argument("--disorder", type=float, default=.12)
    parser.add_argument("--weight", type=float, default=.25)
    parser.add_argument("--stream", type=int, default=STREAM)
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument("--power", type=int, default=14)
    parser.add_argument("--batch", type=int, default=1024)
    args = parser.parse_args()
    if (args.nodes < 7 or args.replicates < 2 or not 1 <= args.power < 31
            or args.batch < 1 or args.stream < 0
            or any(seed < 0 for seed in args.seed)
            or not np.all(np.isfinite(args.epsilon))
            or min(args.epsilon) <= 0 or not np.isfinite(args.weight)
            or args.weight <= 0 or not np.isfinite(args.disorder)
            or args.disorder < 0):
        parser.error("Invalid graph, noise width, or sampling budget")

    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seed:
        run(args, seed)


if __name__ == "__main__":
    main()
