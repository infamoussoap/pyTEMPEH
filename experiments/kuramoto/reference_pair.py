"""Independent cycle-closure counts for the fixed 21-oscillator pair."""

import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import gettempdir

import numpy as np

from pyTEMPEH.models import incidence


HERE = Path(__file__).resolve().parent

INT_PTR = np.ctypeslib.ndpointer(dtype=np.intc, flags="C_CONTIGUOUS")
FLOAT_PTR = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")


def load_kernel():
    """Compile and load the C++ scalar cycle-closure counter."""
    source = HERE / "cycle_census.cpp"
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    path = Path(gettempdir()) / f"kuramoto_population_{fingerprint}.so"
    if not path.exists():
        target = path.with_suffix(f".{os.getpid()}.so")
        cmd = [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-fPIC",
               "-shared", "-Wall", "-Wextra", str(source), "-o", str(target)]
        subprocess.run(cmd, check=True)
        target.replace(path)

    library = ctypes.CDLL(str(path))
    func = library.cycle_counts
    func.argtypes = [FLOAT_PTR, ctypes.c_int, ctypes.c_int, INT_PTR,
                     ctypes.c_int, INT_PTR]
    func.restype = ctypes.c_int
    return func


class Census:
    """Evaluate regular preimage counts for a fixed unicyclic topology."""

    def __init__(self, orientation, kernel):
        self.orientation = np.asarray(orientation, dtype=np.intc)
        self.kernel = kernel

        self.dimension = len(orientation) - 1
        self.length = int(np.count_nonzero(orientation))
        self.bridges = self.dimension + 1 - self.length
        self.q_max = self.length // 2
        self.width = 2*self.q_max + 1
        self.output_size = 4 + 2*self.width + self.dimension

    def count(self, flows, grid=0):
        """Count regular roots, stable roots, windings and instability.

        Parameters
        ----------
        flows : (N, dimension) np.ndarray
            Particular edge flows on the tree before adding the chord.
        grid : int
            Zero uses interval bracketing. Positive values use a
            cosine-spaced grid with extra sine-branch switching knots.

        Returns
        -------
        values : (N, output_size) np.ndarray
            Bridge feasibility, total roots, stable roots, then counts
            by winding, stable counts by winding, and index counts.
        """
        flows = np.ascontiguousarray(flows, dtype=float)
        if (flows.ndim != 2 or flows.shape[1] != self.dimension
                or not np.isfinite(flows).all() or len(flows) == 0):
            raise ValueError("Use nonempty finite tree flow matrices")

        values = np.empty((len(flows), self.output_size), dtype=np.intc)
        code = self.kernel(flows, len(flows), self.dimension, self.orientation,
                           grid, values)
        if code:
            raise RuntimeError(f"Cycle census returned {code} at grid={grid}")
        return values

    def split(self, values):
        """Label channels of a saved raw census array."""
        return dict(bridge=values[..., 0], total=values[..., 1],
                    stable=values[..., 2], winding=values[..., 3:3+self.width],
                    stable_winding=values[..., 3+self.width:3+2*self.width],
                    index=values[..., 3+2*self.width:])


def reference_pair(input_dir, output, draws, epsilons):
    """Use common isotropic frequency draws for both unicyclic networks."""
    kernel = load_kernel()
    gaussian = np.random.default_rng(2321869524).normal(size=(draws, 21))
    noise = gaussian-gaussian.mean(axis=1, keepdims=True)
    result = dict(epsilons=epsilons)
    for label in ("short", "long"):
        with np.load(input_dir / f"{label}_model.npz") as model:
            edges = model["edges"]
            omega = model["frequencies"]
            weights = model["weights"]
            orientation = model["oriented_cycle"]

        if not np.all(weights == 1):
            raise ValueError("The fixed reference uses unit edge weights")
        inverse = np.linalg.inv(incidence(len(omega), edges[:-1])[:-1])
        flow = inverse @ omega[:-1]
        graph_noise = noise[:, :-1] @ inverse.T
        census = Census(orientation, kernel)
        result[f"{label}_orientation"] = orientation
        result[f"{label}_zero"] = census.count(flow[None])[0]
        counts = [census.count(flow+epsilon*graph_noise, grid=128)
                  for epsilon in epsilons]
        result[f"{label}_orthogonal"] = np.stack(counts)
        print(label, result[f"{label}_zero"][1], flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "fixtures")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=8192)
    parser.add_argument("--epsilon", nargs="+", type=float, default=[.05, .12])
    args = parser.parse_args()
    reference_pair(args.input, args.output, args.draws, args.epsilon)


if __name__ == "__main__":
    main()
