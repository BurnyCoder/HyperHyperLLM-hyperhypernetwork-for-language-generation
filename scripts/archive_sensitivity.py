"""Explore fixed-grid rate selection and archived follow-ups, without running a model.

See reports/reviews/archive-protocol.md. Execute from the root with uv run --no-sync.
All numeric inputs are per-story arrays or original observations, never a review verdict.
"""

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("results")
EXTRA = ROOT / "audit"
ARMS = ("two", "one", "direct", "matched")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scores(path, counts):
    """Keep story indices aligned. Counts are necessary but cannot prove row identity."""
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["count"], counts)
        loss = data["loss"].astype(float)
        if loss.shape != counts.shape or not np.isfinite(loss).all():
            raise ValueError(f"Bad score vector in {path}")
        return loss


def weights(counts):
    """Draw stories once per panel. Each row gives multiplicities divided by token totals.

    https://numpy.org/doc/stable/reference/random/bit_generators/pcg64.html
    """
    rng = np.random.Generator(np.random.PCG64(20261217))
    n = len(counts)
    samples = np.array(
        [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(10_000)],
        dtype=float,
    )
    return samples / (samples @ counts)[:, None]


def paired(a, b, counts, draws):
    """Return conditional story uncertainty and a separate, assumption-sensitive seed interval."""
    diff = np.subtract(a, b)
    seeds = diff.sum(axis=1) / counts.sum()
    half = stats.t.ppf(0.975, len(seeds) - 1) * stats.sem(seeds)
    low, high = np.quantile(draws @ diff.mean(axis=0), [0.025, 0.975])
    return {
        "delta": seeds.mean(),
        "seeds": seeds.tolist(),
        "story": [low, high],
        "seed_t": [seeds.mean() - half, seeds.mean() + half],
    }


def selection(dev_counts, test_counts, test_draws):
    """Apply the amendment's 1e-4 tie policy on each resample of the same four-arm grids."""
    draws = weights(dev_counts)
    panels = {}
    for r in read(Path("design.json"))["runs"]:
        rid = r["id"]
        if not (rid.isdigit() and (int(rid) <= 12 or r.get("tuning") == "primary")):
            continue
        folder = ROOT / rid
        if not (folder / "dev.json").exists():
            continue  # Unscheduled second rung.
        arm = "matched" if r.get("matched") else ("direct", "one", "two")[r["levels"]]
        panels.setdefault(arm, {}).setdefault(r["lr"], {})[r["seed"]] = folder
    out = {}
    for title, cap in [("initial", 0.016), ("extended", 0.064)]:
        result, selected = {}, {}
        for arm in ARMS:
            rates = sorted(lr for lr in panels[arm] if lr <= cap)
            label = "E02.0.npz" if arm in ("direct", "matched") else "E09.0.npz"
            dev = np.array(
                [
                    [
                        scores(panels[arm][lr][s] / "dev" / label, dev_counts)
                        for s in range(3)
                    ]
                    for lr in rates
                ]
            ).mean(axis=1)
            # Sorted ascending. argmax returns the first True, including ties.
            est = np.vstack([dev.sum(axis=1) / dev_counts.sum(), draws @ dev.T])
            best = (est <= est.min(axis=1, keepdims=True) + 0.0001).argmax(axis=1)
            lr = rates[best[0]]
            result[arm] = {
                "selected": lr,
                "development_means": dict(zip(rates, est[0])),
                "selections": dict(
                    zip(rates, np.bincount(best[1:], minlength=len(rates)).tolist())
                ),
            }
            selected[arm] = [
                scores(panels[arm][lr][s] / label, test_counts) for s in range(3)
            ]
        result["direct_minus_matched"] = paired(
            selected["direct"], selected["matched"], test_counts, test_draws
        )
        out[title] = result
    return out


def followups(counts):
    """Read raw auxiliary arrays. Some historical follow-ups preserve only aggregate fields."""
    path = EXTRA / "v3_npz"
    with np.load(path / "01.npz") as f:
        fresh = f["count"]
    draws = weights(fresh)
    arrays = {p.stem: scores(p, fresh) for p in path.glob("*.npz")}
    recorded = read(EXTRA / "v3_fresh_test.json")["scores"]
    for key, x in arrays.items():
        np.testing.assert_allclose(
            x.sum() / fresh.sum(), recorded[key]["fresh_nll"], rtol=0, atol=1e-7
        )

    def panel(ids):
        return [arrays[str(k).zfill(2)] for k in ids]

    original, tuned = panel([1, 5, 9]), panel([106, 110, 114])
    direct, matched = panel([120, 124, 128]), panel([121, 125, 129])
    extended = panel([148, 151, 154])
    dense = {i: panel([159 - i, f"dense_L{i}_s1", f"dense_L{i}_s2"]) for i in [1, 2]}
    comparisons = {
        "prompt": (original, panel([4, 8, 12])),
        "direct": (original, panel([2, 6, 10])),
        "matched": (original, panel([3, 7, 11])),
        "tuned": (tuned, panel([119, 123, 127])),
        "tuned_direct": (tuned, direct),
        "tuned_matched": (tuned, matched),
        "extended_direct": (tuned, extended),
        "direct_rate": (extended, direct),
        "dense": (dense[2], dense[1]),
        "dense_one_direct": (dense[1], direct),
        "direct_minus_matched": (direct, matched),
        "extended_direct_minus_matched": (extended, matched),
    }
    later = {k: paired(*v, fresh, draws) for k, v in comparisons.items()}
    # Compare only after recalculation. The last two pairs are new exploratory comparisons.
    reported = read(EXTRA / "v3_fresh_test.json")["contrasts"]
    for key, row in zip(list(comparisons)[:-2], reported.values(), strict=True):
        np.testing.assert_allclose(
            [later[key]["delta"], *later[key]["story"], *later[key]["seed_t"]],
            [
                row["delta"],
                row["low"],
                row["high"],
                row["seed_interval"]["low"],
                row["seed_interval"]["high"],
            ],
            atol=1e-10,
            rtol=0,
        )
    # Auxiliary seed extensions lack arrays for seeds 8 to 11. Use their per-fit records.
    fits = (
        read(EXTRA / "v1_direct_matched.json")["runs"]
        | read(EXTRA / "v1b_paradox_resolution.json")["part_b"]
    )
    means = {k: v["nll"] for k, v in fits.items()}
    for p in (EXTRA / "v1_npz").glob("*.npz"):
        nll = scores(p, counts).sum() / counts.sum()
        np.testing.assert_allclose(nll, means[p.stem], rtol=0, atol=1e-7)
        means[p.stem] = nll
    gaps = {}
    for rate in (0.001, 0.032):
        keys = [f"lr{rate}_s{s}" for s in range(12)]
        diff = np.array([means[k + "_direct"] - means[k + "_matched"] for k in keys])
        gaps[rate] = {
            "mean": diff.mean(),
            "differences": diff.tolist(),
            "t_p": stats.ttest_1samp(diff, 0).pvalue,
        }
    dense_scores = {
        p.stem: scores(p, counts).sum() / counts.sum()
        for p in (EXTRA / "v2_npz").glob("*.npz")
    }
    # V4 has no story vectors. Only the point estimate and application of the saved
    # interval rule can be checked, not the sampling distribution itself.
    staged = read(EXTRA / "v4_staged_lr.json")["runs"]
    staged["both_stages"] = read(EXTRA / "v4b_staged_e2e.json")["stage3"]
    changes = {}
    for name, run in staged.items():
        changes[name] = []
        for t in run["targets"]:
            base = read(ROOT / t["original_id"] / "eval.json")["nll"]
            est = np.expm1(t["nll"] - base)
            ci = t["rel_ppl_change"]
            np.testing.assert_allclose(est, ci["delta"], atol=1e-10, rtol=0)
            changes[name].append(
                {
                    "target": t["original_id"],
                    "change": est,
                    "saved_upper": ci["high"],
                    "passes_saved_rule": ci["high"] <= 0.05,
                }
            )
    return {
        "fresh": later,
        "fresh_files": len(arrays),
        "initialization": gaps,
        "dense": dense_scores,
        "staged": changes,
    }


def main():
    """Write only a new derived record, never overwrite the original measurements."""
    with (
        np.load(ROOT / "01" / "E09.0.npz") as test,
        np.load(ROOT / "01/dev/E09.0.npz") as dev,
    ):
        counts, dev_counts = test["count"], dev["count"]
    draws = weights(counts)

    def panel(ids):
        return [scores(ROOT / f"{i:02}" / "E09.0.npz", counts) for i in ids]

    primary = paired(panel([1, 5, 9]), panel([4, 8, 12]), counts, draws)
    signs = np.sign(primary["seeds"])
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html
    primary["sign_p"] = stats.binomtest(
        int((signs > 0).sum()), np.count_nonzero(signs)
    ).pvalue
    result = {
        "primary": primary,
        "grids": selection(dev_counts, counts, draws),
        "followups": followups(counts),
        "resamples": len(draws),
    }
    (ROOT / "archive-sensitivity.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
