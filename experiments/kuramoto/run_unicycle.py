"""Recheck the original physical-noise reversal with full native sampling."""

import argparse
from pathlib import Path

import numpy as np

from .run_graphs import one_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path(__file__).parent / "fixtures")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epsilon", nargs="+", type=float, default=[.05, .12])
    parser.add_argument("--draws", type=int, default=90000)
    parser.add_argument("--replicas", type=int, default=54)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--observable-stride", type=int, default=40)
    parser.add_argument("--seed", type=int, default=376481204)
    args = parser.parse_args()
    args.design = "unicycle"
    args.repin = False
    args.window, args.calibration, args.settle = 1400, 8400, 2800
    args.swap_interval = 10
    levels = args.epsilon
    for j, epsilon in enumerate(levels):
        args.epsilon = epsilon
        for k, name in enumerate(("short", "long")):
            file = args.input/f"{name}_model.npz"
            with np.load(file) as data:
                omega, edges = data["frequencies"], data["edges"]
                weights = data["weights"]
                if not np.all(weights == weights[0]):
                    raise ValueError("Use a benchmark with constant weights")
            seed = int(np.random.SeedSequence([args.seed, j, k])
                       .generate_state(1)[0])
            out = args.output/f"{name}_{epsilon:g}"
            one_network(args, name, omega, edges, float(weights[0]), out, seed)


if __name__ == "__main__":
    main()
