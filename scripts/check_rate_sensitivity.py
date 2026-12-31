"""Reproduce the two rate comparisons in Appendix G using saved story loss sums.

The expanded-grid bootstrap is retrospective. The selection rule (including
the tolerance) and seed contrast are specified in reports/amendment-tuning.md.
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RATES = (.001, .002, .004, .008, .016, .032, .064)
TOLERANCE = .0001
SEED = 20261217
DRAWS = 10_000


def load_panel():
    """Use only the two direct arms, omitting the repeat check and unrequested extension."""
    design = json.loads((ROOT / "design.json").read_text(encoding="utf-8"))
    runs = {(bool(r.get("matched")), r["lr"], r["seed"]): r["id"] for r in design["runs"]
            if r["mode"] == "direct" and "check" not in r}
    ids, losses, denominators = {}, {}, {}
    for arm, rates in [("direct", RATES), ("matched", RATES[:5])]:
        for rate in rates:
            ids[arm, rate] = [runs[arm == "matched", rate, seed] for seed in range(3)]
            for split in ("dev", "test"):
                totals = []
                for rid in ids[arm, rate]:
                    path = RESULTS / rid / ("dev" if split == "dev" else "") / "E02.0.npz"
                    with np.load(path, allow_pickle=False) as data:
                        n, loss = data["count"], data["loss"]
                    if (not np.array_equal(n, denominators.setdefault(split, n)) or
                            n.shape != loss.shape or not np.isfinite(loss).all() or (n <= 0).any()):
                        raise ValueError(f"Inconsistent paired story totals in {path}")
                    totals.append(loss)
                losses[arm, rate, split] = np.stack(totals)
    return ids, losses, denominators


def sensitivity(losses, counts):
    """Draw common story IDs across all trained rates and seeds, then reselect.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
    defines paired resampling by sharing sampled indices across observations.
    """
    rng = np.random.Generator(np.random.PCG64(SEED))
    draw = rng.integers(len(counts), size=(DRAWS, len(counts)))
    tokens = counts[draw].sum(axis=1)
    # All arms have identical denominators, so averaging over seeds first is exact.
    means = [losses["direct", rate, "dev"].mean(axis=0) for rate in RATES]
    estimates = np.stack([row[draw].sum(axis=1) / tokens for row in means])
    # Rates are ascending. The first accepted index is the lowest rate in the tie.
    selected = select_rate_index(estimates)
    return {str(rate): {"draws": int((selected == i).sum()), "fraction": float((selected == i).mean())}
            for i, rate in enumerate(RATES)}


def select_rate_index(estimate):
    """Choose the first rate within the amendment's tolerance of the minimum."""
    return np.argmax(estimate <= estimate.min(axis=0) + TOLERANCE, axis=0)


def initial_grid(ids, losses, counts):
    """Select separately on development loss and pair test scores by training seed."""
    fits = {}
    scores = {}
    for arm in ("direct", "matched"):
        rates = RATES[:5]
        dev = np.array([losses[arm, rate, "dev"].sum(axis=1).mean() / counts["dev"].sum()
                        for rate in rates])
        selected = rates[int(select_rate_index(dev))]
        scores[arm] = losses[arm, selected, "test"].sum(axis=1) / counts["test"].sum()
        fits[arm] = {"ids": ids[arm, selected], "rate": selected, "dev_means": dev.tolist(),
                     "test": scores[arm].tolist(), "mean_test": float(scores[arm].mean())}
    changes = scores["direct"] - scores["matched"]
    # https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm
    df = len(changes) - 1
    sd = float(changes.std(ddof=1))
    lo, hi = t.interval(.95, df, loc=changes.mean(), scale=sd / math.sqrt(len(changes)))
    return {"arms": fits, "direct_minus_matched": changes.tolist(), "mean": float(changes.mean()),
            "direct_wins": int((changes < 0).sum()), "sample_sd": sd, "df": df,
            "seed_interval_95": [float(lo), float(hi)]}


def main():
    """Keep these post hoc quantities separate from the original experiment."""
    ids, losses, counts = load_panel()
    result = {
        "analysis": "Retrospective. Fixed fits and attempted rates. Shared development story draws.",
        "generator": "NumPy PCG64", "seed": SEED, "draws": DRAWS, "lower_rate_tolerance": TOLERANCE,
        "direct_runs": {str(rate): ids["direct", rate] for rate in RATES},
        "expanded_direct": sensitivity(losses, counts["dev"]),
        "initial_grid": initial_grid(ids, losses, counts),
    }
    out = RESULTS / "independent-rate-sensitivity.json"
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["expanded_direct"], result["initial_grid"])


if __name__ == "__main__":
    main()
