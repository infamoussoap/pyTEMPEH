"""Summarize paired PT budget checkpoints against the independent census."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import stdtrit

from pyTEMPEH.experiments import _ess, interval
from .storage import save_json
from .budget import REPETITIONS


def archived_chains(directory, count):
    rows, tracks = [], []
    for i in range(count):
        path = directory/f"replay_e{i}_budget64"/"summary.json"
        row = json.loads(path.read_text())
        if row["ensemble"] != i or len(row["history"]) != REPETITIONS[-1]:
            raise ValueError(f"Invalid or incomplete trajectory {path}")
        rows.append(row)
        with np.load(path.parent/"marks.npz") as data:
            a, b = data["indices"]
            tracks.append((a != b) & (a >= 0) & (b >= 0))

    return rows, np.array(tracks)


def difference(sample, census):
    means = sample.mean()-census.mean()
    var = np.array([r.var(ddof=1)/len(r) for r in (sample, census)])
    degrees = np.array([len(sample)-1, len(census)-1])
    n_effective = var.sum()**2/(var**2/degrees).sum()
    half = stdtrit(n_effective, .975)*np.sqrt(var.sum())
    return means, (means-half, means+half)


def checkpoints(rows, tracks, reference_counts):
    points = []
    for multiplier in REPETITIONS:
        fits = [row["history"][multiplier-1] for row in rows]
        totals = np.array([r["count"] for r in fits])
        counts = np.array([r["affected_count"] for r in fits])
        n = fits[0]["observed"]
        hits = np.array([r["affected"] for r in fits])
        unknown = np.array([r["unresolved"] for r in fits])
        estimate = interval(counts)
        high = counts+totals*unknown/n
        upper = interval(high)
        diff_low, (lower, _) = difference(counts, reference_counts[:, 5])
        diff_high, (_, upper_bound) = difference(high, reference_counts[:, 4])
        marked = tracks[:, :n]
        episodes = marked[:, 0].astype(int)
        episodes += (marked[:, 1:] & ~marked[:, :-1]).sum(axis=1)
        points.append(dict(multiplier=multiplier, sweeps=fits[0]["sweeps"],
                           feasible=interval(totals), affected=estimate,
                           affected_if_all_unresolved=upper,
                           difference_from_census=dict(
                               range=[diff_low, diff_high],
                               interval_envelope=[lower, upper_bound]),
                           affected_hits=hits, unresolved=unknown,
                           observed_mark_episodes=episodes,
                           effective_mark_count=_ess(marked),
                           thinned_per_chain=n, per_chain=fits))

    return points


def bands(ax, reference, key):
    lower = reference[key+"_lower"]
    upper = reference[key+"_upper"]
    color = "#9e5030"
    interval_min = lower["interval_95"][0]
    interval_max = upper["interval_95"][1]
    ax.axhspan(interval_min, interval_max, color=color, alpha=.17,
               label="Census 95% interval")
    center_min, center_max = lower["estimate"], upper["estimate"]
    if center_min == center_max:
        ax.axhline(center_min, color=color, lw=1.1, ls="--")
    else:
        ax.axhspan(center_min, center_max, color=color, alpha=.4,
                   label="Census classification range")


def draw(data, output):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.65), layout="constrained")
    points = data["checkpoints"]
    budgets = [r["multiplier"] for r in points]
    trace_alpha = .14 if len(data["runs"]) > 5 else .3
    for ax, key, title, measure in zip(axes, ("feasible", "affected"),
                                      ("(a) Feasible", "(b) Affected"),
                                      ("count", "affected_count")):
        bands(ax, data["reference"], key)
        centers = np.array([r[key]["estimate"] for r in points])
        bounds = np.array([r[key]["interval_95"] for r in points]).T
        bounds[0] = np.maximum(0.0, bounds[0])
        errors = [centers-bounds[0], bounds[1]-centers]
        for fit in zip(*(r["per_chain"] for r in points)):
            ax.plot(budgets, [r[measure] for r in fit], color="#176d79",
                    alpha=trace_alpha, lw=.8, marker=".")

        ax.errorbar(budgets, centers, yerr=errors, fmt="o-", capsize=3,
                    ms=4.2, color="#176d79", label="PT-MAKLA mean")
        ax.set(title=title, xlabel="Budget multiplier",
               ylabel="Expected count", xscale="log", xticks=budgets,
               xticklabels=[f"{n}×" for n in budgets], xlim=(.8, 80))
        ax.tick_params(axis="x", which="minor", bottom=False)
        ax.grid(axis="y", color=".9", lw=.55)
        ax.set_axisbelow(True)

    axes[1].set_ylim(bottom=0)
    axes[0].legend(loc="best", frameon=False, fontsize=7.25)
    for ext in ("pdf", "png"):
        fig.savefig(output.with_suffix(f".{ext}"), dpi=240)

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--ensembles", type=int, default=5, choices=(5, 20))
    args = parser.parse_args()
    rows, tracks = archived_chains(args.directory, args.ensembles)
    reference = json.loads(args.reference.read_text())["summary"]
    with np.load(args.reference.with_name("fibres.npz")) as data:
        points = checkpoints(rows, tracks, data["counts"])

    report = dict(reference=reference, checkpoints=points,
                  runs=[{k: v for k, v in row.items() if k != "history"}
                        for row in rows],
                  overall_cpu_seconds=sum(r["cpu"] for r in rows))
    save_json(args.output, report)
    draw(report, args.figure)


if __name__ == "__main__":
    main()
