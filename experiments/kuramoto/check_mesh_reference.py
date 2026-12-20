"""Join independent warm references and alternate-chart mesh runs."""

import argparse
import json
from pathlib import Path

import numpy as np

from .run_cactus import write_json


def collect_native(directories):
    records = {}
    for directory in directories:
        for file in sorted(directory.glob("*/sampler.json")):
            result = json.loads(file.read_text())
            seed = int(file.parent.name.split("_", 1)[0])
            key = (result["nodes"], seed, result["config"]["epsilon"],
                   result["model"])
            samples = np.array([r["smoothed_count"]
                                for r in result["ensembles"]])
            count = samples.mean()
            mcse = samples.std(ddof=1)/np.sqrt(len(samples))
            records[key] = dict(log_estimate=np.log(count),
                                relative_mcse=mcse/count, path=str(file))
    return records


def collect_envelope(directories):
    records = {}
    for directory in directories:
        for file in sorted(directory.glob("pair_*.json")):
            result = json.loads(file.read_text())
            nodes = result["config"]["nodes"]
            for model, values in result["estimates"].items():
                for row in values["finite"]:
                    key = nodes, result["seed"], row["epsilon"], model
                    records[key] = dict(log_estimate=row["log_estimate"],
                                        relative_mcse=row["relative_iid_mcse"],
                                        weight_ess=row["effective_samples"],
                                        path=str(file))
    return records


def compare(a, b):
    difference = a["log_estimate"]-b["log_estimate"]
    se = np.hypot(a["relative_mcse"], b["relative_mcse"])
    return dict(delta_log_count=difference, delta_mcse=se,
                native_to_reference_ratio=np.exp(difference))


def matches(a, b):
    rows = []
    for key in sorted(a.keys() & b.keys()):
        n, seed, width, model = key
        rows.append(dict(nodes=n, seed=seed, epsilon=width, model=model,
                         comparison=compare(a[key], b[key]),
                         native=a[key], reference=b[key]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm", type=Path, nargs="+", required=True)
    parser.add_argument("--envelope", type=Path, nargs="+", required=True)
    parser.add_argument("--alternate", type=Path, nargs="+", required=True)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    warm = matches(collect_native(args.warm), collect_envelope(args.envelope))
    charts = matches(collect_native(args.alternate),
                     collect_native(args.baseline))
    write_json(args.output, dict(warm=warm, alternate_chart=charts))
    for name, rows in (("warm", warm), ("chart and tuning", charts)):
        print(name)
        for row in rows:
            print(row["nodes"], row["epsilon"], row["seed"], row["model"],
                  row["comparison"])


if __name__ == "__main__":
    main()
