"""Compare native counts and winding masses with the matched exact fibres."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from pyTEMPEH.experiments import interval

from .run_cactus import write_json


def difference(short, long):
    changes = long.mean()-short.mean()
    a, b = (x.var(ddof=1)/len(x) for x in (short, long))
    degrees = (a+b)**2/(a*a/(len(short)-1)+b*b/(len(long)-1))
    margin = t.ppf(.975, degrees)*np.sqrt(a+b)
    return dict(estimate=changes, interval_95=[changes-margin, changes+margin])


def compare_network(path, reference, label, width):
    sampler = json.loads(path.read_text())
    ensembles = sampler["ensembles"]
    epsilons = reference["epsilons"]
    level = np.flatnonzero(np.isclose(epsilons, width))[0]
    counts = reference[f"{label}_orthogonal"][level]
    outer = np.count_nonzero(reference[f"{label}_orientation"])//2
    classes = np.arange(-outer, outer+1)
    reference_wind = counts[:, 3:3+len(classes)]
    means = reference_wind.mean(axis=0)
    norm = means.sum()
    samples, pmf, stable_fraction = [], [], []
    with np.load(path.with_name("observables.npz")) as raw:
        for j in range(len(ensembles)):
            q = raw[f"winding_{j}"].ravel()
            stable_fraction.append((raw[f"index_{j}"] == 0).mean())
            pmf.append((q[:, None] == classes).mean(axis=0))
            samples.append(ensembles[j]["smoothed_count"])
    draws = np.asarray(samples)
    stable = draws*stable_fraction
    absolute = np.asarray(pmf)*draws[:, None]
    normalized = absolute.mean(axis=0)/draws.mean()
    stable_ref = counts[:, 2]
    results = dict(path=str(path), count=sampler["count"], exact=norm,
                   stable=interval(stable), exact_stable=stable_ref.mean(),
                   tv=0.5*np.abs(normalized-means/norm).sum(),
                   classes=[dict(q=q, reference=mean, native=interval(sample),
                                 reference_probability=mean/norm,
                                 native_probability=probability)
                            for q, mean, sample, probability in zip(
                                classes, means, absolute.T, normalized)])
    return results, draws, counts[:, 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summaries = []
    with np.load(args.reference) as reference:
        for path in sorted(args.input.glob("short_*/sampler.json")):
            width = float(path.parent.name.split("_", 1)[1])
            other = args.input/f"long_{width:g}"/"sampler.json"
            if not other.exists():
                continue
            a, short, exact_a = compare_network(path, reference, "short",
                                                width)
            b, long, exact_b = compare_network(other, reference, "long", width)
            paired = exact_b-exact_a
            comparison = difference(short, long)
            target = dict(estimate=paired.mean(), mcse=paired.std(ddof=1)
                          / np.sqrt(len(paired)))
            summaries.append(dict(epsilon=width, short=a, long=b,
                                  native_difference=comparison,
                                  reference_difference=target))
            print(width, comparison, target, "winding TV", a["tv"], b["tv"])
    write_json(args.output, dict(rows=summaries))


if __name__ == "__main__":
    main()
