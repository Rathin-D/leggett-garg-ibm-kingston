"""Reproduce the reported Kingston results from saved counts without IBM access."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
FILES = ("precession_lg.json", "idle_incompatible.json")
PAIRS = ("C12", "C23", "C13")
FIVE_AVERAGES = (*PAIRS, "mS", "TS")


def lg_combinations(c12, c23, c13):
    return np.stack((c12 + c23 - c13, c12 - c23 + c13,
                     -c12 + c23 + c13, -c12 - c23 - c13), axis=-1)


def extended_minimum(c12, c23, c13, m_s, t_s):
    positive = np.hypot(c12 + c23, m_s + t_s) - 1 - c13
    negative = np.hypot(c12 - c23, m_s - t_s) - 1 + c13
    return (np.maximum(positive, 0) + np.maximum(negative, 0)) / 4


def summarize(run):
    means, standard_errors, shot_totals, odd_counts = {}, {}, {}, {}
    for name, counts in run["counts"].items():
        n = sum(counts.values())
        if n != run["shots_per_circuit"] or n < 2:
            raise ValueError(f"{name}: count total does not match the reported shots")
        odd = sum(count for bits, count in counts.items() if bits.count("1") % 2)
        mean = 1 - 2 * odd / n
        means[name] = mean
        standard_errors[name] = math.sqrt((1 - mean**2) / (n - 1))
        shot_totals[name] = n
        odd_counts[name] = odd

    k = lg_combinations(*(means[name] for name in PAIRS))
    k_error = math.hypot(*(standard_errors[name] for name in PAIRS))
    minimum = max(0.0, float(k.max()) - 1) / 4
    result = {
        "job_id": run["job_id"],
        "backend": run["backend"],
        "qubit": run["qubit"],
        "shot_totals": shot_totals,
        "averages": means,
        "counting_standard_errors": standard_errors,
        "K": k.tolist(),
        "K_counting_standard_error": k_error,
        "N_LG": minimum,
    }
    if minimum > 0:
        # Propagate the error on the maximizing branch, away from the threshold.
        result["N_LG_counting_standard_error"] = k_error / 4
    if all(name in means for name in FIVE_AVERAGES):
        seed, resamples = 100, 100_000
        rng = np.random.default_rng(seed)
        samples = []
        for name in FIVE_AVERAGES:
            n = shot_totals[name]
            samples.append(1 - 2 * rng.binomial(n, odd_counts[name] / n, resamples) / n)
        bootstrap = extended_minimum(*samples)
        result["N_QS"] = float(extended_minimum(*(means[name] for name in FIVE_AVERAGES)))
        result["N_QS_counting_standard_error"] = float(bootstrap.std(ddof=1))
        result["N_QS_counting_95_percent_interval"] = np.quantile(bootstrap, (0.025, 0.975)).tolist()
        result["bootstrap_resamples"] = resamples
        result["bootstrap_seed"] = seed
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*", help="Saved count JSON files")
    args = parser.parse_args()
    files = args.files or [DATA / name for name in FILES]
    print(json.dumps({path.stem: summarize(json.loads(path.read_text()))
                      for path in files}, indent=2))


if __name__ == "__main__":
    main()
