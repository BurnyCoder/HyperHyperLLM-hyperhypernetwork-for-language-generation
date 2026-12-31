"""Recompute recoverable V1b and V5 arithmetic in results/audit, without models.

The supplementary experiments are exploratory. Use the individual records and
score files as inputs and inspect the published summary fields only afterwards.
"""

import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import ttest_1samp

RESULTS = Path(__file__).resolve().parents[1] / "results"
SUPPLEMENT = RESULTS / "audit"


def score(file):
    """Pool negative log likelihood over valid targets, per reports/preregistration.md."""
    with np.load(file, allow_pickle=False) as x:
        return math.fsum(x["loss"]) / math.fsum(x["count"])


def paired(x):
    """Two-sided test of zero mean for paired seed differences, without multiplicity adjustment.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html
    """
    fit = ttest_1samp(x, 0)
    lo, hi = fit.confidence_interval(.95)
    return {"n": len(x), "df": len(x) - 1, "mean": mean(x), "sd": stdev(x),
            "t_stat": float(fit.statistic), "p_two_sided": float(fit.pvalue),
            "low": float(lo), "high": float(hi)}


def variants(data):
    """Join original runs, additional seed archives and the later per-fit records."""
    short, combined = {}, {}
    for lr, first, stride in [("0.001", 2, 4), ("0.032", 148, 3)]:
        columns = {}
        for offset, arm in enumerate(("direct", "matched")):
            values = [score(RESULTS / f"{first + stride * seed + offset:02}" / "E02.0.npz")
                      for seed in range(3)]
            values.extend(score(SUPPLEMENT / "v1_npz" / f"lr{lr}_s{i}_{arm}.npz") for i in range(3, 8))
            values.extend(data["part_b"][f"lr{lr}_s{i}_{arm}"]["nll"] for i in range(8, 12))
            columns[arm] = values
        rows = [{"seed": i, "direct": x, "matched": y, "diff": x - y}
                for i, (x, y) in enumerate(zip(columns["direct"], columns["matched"], strict=True))]
        delta = [r["diff"] for r in rows]
        combined[lr] = {"per_seed_diff": rows, "all_12seeds": paired(delta),
                        "fresh_4seeds_8_11": paired(delta[8:]), "direct_gt_matched_count": sum(d > 0 for d in delta),
                        **{arm + "_12seed_mean": mean(col) for arm, col in columns.items()}}
        for variant in ["indep", "numpy_ortho"]:
            columns[variant] = [data["part_a"][f"lr{lr}_s{i}_direct_{variant}"]["nll"] for i in range(4)]
        short[lr] = {k + "_mean_s0_3": mean(v[:4]) for k, v in columns.items()}
        for a, b in [("direct", "indep"), ("direct", "numpy_ortho"), ("matched", "numpy_ortho")]:
            short[lr][f"{a}_minus_{b}"] = paired([columns[a][i] - columns[b][i] for i in range(4)])
    return {"part_a": short, "combined_12seed": combined}


def controls(data):
    """Rebuild seed statistics, noise summaries, throughput conversions and replay difference."""
    decay, noise, speeds = {}, {}, {}
    for lr, first, stride in [("0.016", 120, 4), ("0.032", 148, 3)]:
        runs = []
        for i, r in enumerate(data["v5a_norm_weight_decay"][lr]["per_seed"]):
            key = str(first + stride * i)
            ref = score(RESULTS / key / "E02.0.npz")
            runs.append({"seed": i, "ref_id": key, "orig_wd_nll": ref, "diff_no_norm_minus_orig": r["no_norm_wd_nll"] - ref})
        diffs = [r["diff_no_norm_minus_orig"] for r in runs]
        decay[lr] = {"per_seed": runs, "seed_interval": paired(diffs), "story_bootstrap": {"delta": mean(diffs)}}
    for rid, base, perturb in [("01", "E09", "E13"), ("60", "E16", "E19")]:
        noise[rid] = {}
        for j, target in enumerate(["theta2_hn", "theta3_decoder"]):
            draws = data["v5b_multidraw_noise"][rid][target]["draw_deltas"]
            original = score(RESULTS / rid / f"{perturb}.{j}.npz") - score(RESULTS / rid / f"{base}.0.npz")
            noise[rid][target] = {"registered_draw0_delta": original, "n_draws": len(draws), "mean": mean(draws),
                                 "sd": stdev(draws), "min": min(draws), "max": max(draws)}
            if not math.isclose(draws[0], original, abs_tol=1e-10):
                raise ValueError(f"{rid} first noise draw differs from the original scores")
    # Each timing trace forces 96 tokens (src/hyperhyperllm/evaluate.py, _latency).
    for label, row in data["v5c_kv_cache_latency"].items():
        if isinstance(row, dict):
            speeds[label] = {"tokens_per_second_total": 96000 / row["total_median_ms"],
                             "tokens_per_second_decode_only": 96000 / row["dec_median_ms"]}
    old = score(RESULTS / "04/E09.0.npz")
    new = data["v5d_reproduction_run04"]["reproduced_nll"]
    return {"v5a_norm_weight_decay": decay, "v5b_multidraw_noise": noise, "v5c_kv_cache_latency": speeds,
            "v5d_reproduction_run04": {"published_nll": old, "nll_diff": new - old}}


def differences(actual, saved, name):
    """Identify numeric deviations without replacing historical results."""
    if isinstance(actual, (dict, list)):
        for k, value in (actual.items() if isinstance(actual, dict) else enumerate(actual)):
            yield from differences(value, saved[k], f"{name}/{k}")
    elif actual != saved and (not isinstance(actual, float) or abs(actual - saved) > 1e-10):
        yield {"field": name, "recorded": saved, "recomputed": actual}


def main():
    v1b = json.loads((SUPPLEMENT / "v1b_paradox_resolution.json").read_text(encoding="utf-8"))
    v5 = json.loads((SUPPLEMENT / "v5_confounders.json").read_text(encoding="utf-8"))
    result = {"v1b": variants(v1b), "v5": controls(v5)}
    original = {"v1b": v1b["summary"], "v5": v5}
    result["differences_above_1e-10"] = list(differences(result, original, "results/audit"))
    result["limitations"] = [
        "V1b additional fits use recorded per-fit means. No per-story predictions or training histories are implied.",
        "The 200-step summaries lack per-seed values, so their means, signs and tests remain unverified.",
        "V5a lacks per-story ablation scores. Only seed intervals and mean effects can be recomputed.",
        "V5b additional draws have summary deltas only. V5c has no raw traces or logits. Throughput uses the saved medians.",
        "V5d lacks the replay score array and weights. Only the difference from the original pooled loss is checked.",
        "The paired t-tests assume independent, normally distributed seed effects. These exploratory p-values are unadjusted.",
    ]
    (RESULTS / "independent-supplements.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["differences_above_1e-10"])


if __name__ == "__main__":
    main()
