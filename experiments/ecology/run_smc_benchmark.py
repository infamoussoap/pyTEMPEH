"""Run the five independent fixed-ladder SMC benchmark populations."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from .storage import save_json

from .smc import summarize


def one_run(args, index, seed):
    path = args.output/f"population_{index}"
    command = [sys.executable, "-m", "experiments.ecology.smc",
               "--output", str(path), "--seed", str(seed), "--replicates", "1",
               "--particles", str(args.particles), "--moves", str(args.moves),
               "--refreshes", str(args.refreshes), "--mala-blocks", "8",
               "--step", ".05", "--hot-step", ".45",
               "--ladder", str(args.ladder),
               "--paired-reference", str(args.paired_reference)]
    with path.with_suffix(".log").open("x") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                       check=True)

    result = json.loads((path/"summary.json").read_text())["batches"][0]
    print(f"SMC population {index+1}: {result['status']}, "
          f"{result['total_core_seconds']:.1f} CPU seconds", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ladder", type=Path, required=True)
    parser.add_argument("--paired-reference", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--moves", type=int, default=8)
    parser.add_argument("--refreshes", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 5:
        parser.error("Use one to five local workers")

    start = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    seeds = np.random.SeedSequence(args.seed).generate_state(5)
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(one_run, args, i, int(seed))
                for i, seed in enumerate(seeds)]
        rows = [job.result() for job in jobs]

    save_json(args.output/"summary.json",
              dict(config=vars(args), seeds=seeds, batches=rows,
                   summary=summarize(rows), elapsed=perf_counter()-start,
                   cpu_seconds=sum(r["total_core_seconds"] for r in rows)))


if __name__ == "__main__":
    main()
