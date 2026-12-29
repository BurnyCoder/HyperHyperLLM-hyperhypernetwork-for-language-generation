"""Recalculate the archived study without importing its analysis, model or evaluator.

Run from the root with CUDA_VISIBLE_DEVICES=-1 and uv run --no-sync python
scripts/verify_archive_statistics.py. See reports/preregistration.md (frozen at
907f5a62) and reports/amendment-{initialization,tuning,tuning-extension}.md.
Use analysis.json only for the final comparison. Never edit archived inputs.
"""

import hashlib
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SEED, DRAWS = 20261217, 10_000
TOL = 1e-10
DIRECT = ["02", "06", "10"]
PROMPT = ["01", "05", "09"]
BASE = {"two": PROMPT, "one": ["04", "08", "12"], "direct": DIRECT, "matched": ["03", "07", "11"]}
SWAPS = {"E11.0", "E18.0", "E23.0"}


def read(path):
    """Parse only the explicitly named archive files."""
    return json.loads(path.read_bytes())


def compare(actual, expected, location):
    """Check all requested fields, failing on absent keys or changed decisions."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare(actual[key], value, f"{location}/{key}")
    elif isinstance(expected, (float, np.floating, np.ndarray)):
        np.testing.assert_allclose(actual, expected, rtol=TOL, atol=TOL, err_msg=location)
    elif actual != expected:
        raise ValueError(f"{location}: observed {actual}, expected {expected}")


def score(arrays, counts, prefix=""):
    """Check bounds on each story before pooling valid-token sums."""
    loss, hit = arrays[prefix + "loss"], arrays[prefix + "correct"]
    if not (
        np.array_equal(arrays["count"], counts)
        and loss.shape == hit.shape == counts.shape
        and np.all(np.isfinite(loss) & (loss >= 0))
        and np.all((hit >= 0) & (hit <= counts) & (np.floor(hit) == hit))
    ):
        raise ValueError("Invalid story counts, loss or accuracy numerator")
    total = int(counts.sum())
    return {
        "nll": math.fsum(loss) / total,
        "accuracy": math.fsum(hit) / total,
        "stories": len(counts),
        "tokens": total,
    }


def endpoint(run):
    """Map the run ledger to primary scores, excluding controls and early checkpoints."""
    mode, level = run["mode"], run["levels"]
    if run.get("large"):
        return "scale"
    if run.get("generator") == "dense":
        return "E21" if level == 2 else "E22"
    return {
        "direct": "E02",
        "prompt": "E09",
        "static": "E03",
        "token": "E16" if level == 2 else "E14",
        "staged": f"E0{level + 4}",
    }[mode]


def load_runs(design):
    """Check recorded lineage, hashes, masks, accuracy, loss, perplexity and timing."""
    data = read(R / "data.json")
    manifest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    splits = data["splits"]
    counts = {}
    for split, sub in (("dev", "dev"), ("test", "")):
        with np.load(R / "01" / sub / "E09.0.npz", allow_pickle=False) as raw:
            n = counts[split] = raw["count"]
        if not (n.dtype.kind in "iu" and np.all((n > 0) & (n <= 96))):
            raise ValueError(f"Invalid {split} target counts")
        compare(splits[split], {"stories": len(n), "targets": int(n.sum())}, split)
    # Token swaps truncate both continuations to the valid length shared by each pair.
    n = counts["test"]
    counts["swap"] = np.minimum(n, n[np.arange(len(n)) ^ 1])
    totals, failures, losses, metrics, linked = Counter(), {}, {}, {}, {}
    registered = Counter()
    trained = {i: read(R / i / "train.json") for i in design if (R / i / "train.json").exists()}
    # One optional scale run was allowed. All numbered runs through the first
    # extension rung were required, subject to the budget and failure rules.
    missing = {f"{i:02}" for i in range(1, 159)} - trained.keys()
    if missing or [i for i in trained if i.startswith("L")] != ["L01"]:
        raise ValueError(f"Check completeness of required runs {missing} and optional scale run")
    for i, t in trained.items():
        folder, run = R / i, design[i]
        steps = 4096 if run["mode"] == "staged" else 2048
        compare(t, {"id": i, "manifest": manifest, "updates": steps, "sha256": t["checkpoints"][str(steps)]}, i)
        if t["config"] != run:
            raise ValueError(f"Run {i} differs from design.json")
        parents = {
            p: trained[p]["checkpoints" if run.get("source_step") else "sha256"] for p in run.get("parents", [])
        }
        if t["parents"] != parents:
            raise ValueError(f"Run {i} has inconsistent parent hashes")
        if (folder / "failure.json").exists():
            failures[i] = len(read(folder / "failure.json"))
        for split, file in (("test", "eval.json"), ("dev", "dev.json")):
            if split == "dev" and not (folder / file).exists():
                continue
            saved, identities = read(folder / file), splits[split]
            where = f"{i}/{file}"
            if split == "test":
                compare(
                    saved,
                    {
                        "id": i,
                        "lineage": {
                            "manifest": manifest,
                            "model": t["sha256"],
                            "windows": identities["sha256"],
                            "stories": identities["story_ids_sha256"],
                            "tokenizer": data["tokenizer"]["sha256"],
                        },
                    },
                    where,
                )
                rows, source = saved["endpoints"], folder
            else:
                compare(
                    saved,
                    {
                        "id": i,
                        "model": t["sha256"],
                        "windows": identities["sha256"],
                        "stories_sha256": identities["story_ids_sha256"],
                    },
                    where,
                )
                rows, source = {saved["label"]: saved}, folder / "dev"
            files, main = {}, []
            for label, row in rows.items():
                key = f"{i}-{label}"
                if split == "test" and i.isdigit() and int(i) <= 73:
                    registered[label.removeprefix("early:").split(".")[0]] += 1
                if label.startswith(("E20.", "E24.")):
                    traces = np.array(row["traces"])
                    if traces.shape != (32, 2) or not np.all(np.isfinite(traces) & (traces >= 0)):
                        raise ValueError(f"{key} invalid timing traces")
                    med, p95 = np.percentile(traces, [50, 95], axis=0)
                    compare(row, {"median": med, "p95": p95, "tokens_per_second": 96 / med[1]}, key)
                    totals["latency_endpoints"] += 1
                    continue
                name = label.replace(":", "-") + ".npz"
                path = source / name
                files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
                with np.load(path, allow_pickle=False) as raw:
                    arrays = dict(raw)
                mask = counts["swap"] if label == "E18.0" else counts[split]
                result = score(arrays, mask)
                if split == "test":
                    result.update(ppl=math.exp(result["nll"]), scores=name)
                    losses[key] = arrays["loss"]
                    if label == "E18.0":
                        score(arrays, mask, "reference_")
                        losses[i + "-aligned"] = arrays["reference_loss"]
                        with np.load(folder / "E16.0.npz", allow_pickle=False) as full:
                            for field in ("loss", "correct"):
                                removed = full[field] - arrays["reference_" + field]
                                if np.any(removed < 0) or np.any(removed[n == mask] != 0):
                                    raise ValueError(f"{key} misaligned reference {field}")
                                if field == "correct" and np.any(removed > n - mask):
                                    raise ValueError(f"{key} too many hits removed")
                    if "vs_original" in row:
                        linked[key] = row
                compare(row, result, where + "/" + label)
                totals[split + "_arrays"] += 1
                if label.split(".")[0] == endpoint(run):
                    main.append((result["nll"], result["accuracy"]))
                    if split == "test" and len(main) == 1:
                        losses[i] = arrays["loss"]
            if files != saved["scores"] or set(files) != {p.name for p in source.glob("*.npz")}:
                raise ValueError(f"{where} score files or checksums differ")
            expected = len(run["parents"]) if endpoint(run) == "E06" else 1
            compare(len(main), expected, where + "/primary endpoint count")
            loss, accuracy = np.mean(main, axis=0)
            compare(saved, {"nll": loss, "accuracy": accuracy}, where)
            metrics[i, split] = loss
            if split == "test":
                compare(saved, {"ppl": math.exp(loss)}, where)
                metrics[i, "accuracy"] = accuracy
    # E01 to E24 from the original reports/runs.md at 907f5a62.
    frozen = [3, 6, 8, 12, 21, 51, 6, 6, 8, 6, 3, 3, 6, 3, 3, 5, 3, 3, 6, 14, 3, 3, 3, 2]
    if registered != {f"E{i:02}": value for i, value in enumerate(frozen, 1)}:
        raise ValueError(f"Endpoint counts differ from the frozen ledger: {registered}")
    # evaluate.py accumulates batch sums for comparison references, unlike NPZ
    # story losses. Report the observed error separately from score reproduction.
    errors = []
    for key, row in linked.items():
        if sorted(row["vs_original"]) != DIRECT:
            raise ValueError(f"{key} original comparison matrix is incomplete")
        for ref, comparison in row["vs_original"].items():
            errors.append(abs(comparison["delta_nll"] - (row["nll"] - metrics[ref, "test"])))
            hits = comparison["agreement"] * n.sum()
            if not (0 <= hits <= n.sum() and abs(hits - round(hits)) < 1e-8 and comparison["kl"] >= 0):
                raise ValueError(f"{key} invalid agreement or KL divergence")
        if "vs_one_stage" in row:
            # Run 45 uses early inner networks. Its early outer control uses final ones.
            ref = "45-early:E05." + key[-1] if key.startswith("45-E06.") else row["target_id"]
            errors.append(abs(row["vs_one_stage"]["delta_nll"] - (row["nll"] - losses[ref].sum() / n.sum())))
    if max(errors) > np.finfo(np.float32).eps:
        raise ValueError("Staged reference discrepancy above one float32 epsilon in nats/token")
    totals.update(runs=len(trained), staged_endpoints=len(linked))
    summary = {
        "totals": totals,
        "registered_counts": registered,
        "retries": failures,
        "targets": {k: int(v.sum()) for k, v in counts.items()},
    }
    summary["staged_delta_nll"] = {
        "references": len(errors),
        "max_absolute_error": max(errors),
        "tolerance": float(np.finfo(np.float32).eps),
    }
    return counts, losses, metrics, trained, summary


@lru_cache(maxsize=3)
def weights(counts):
    """Draw common story multiplicities once and divide by each draw's token total.

    https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.integers.html
    """
    rng = np.random.Generator(np.random.PCG64(SEED))
    size = len(counts)
    result = np.empty((DRAWS, size))
    for row in result:
        row[:] = np.bincount(rng.integers(size, size=size), minlength=size)
    result /= (result @ np.asarray(counts))[:, None]
    return result


def estimate(diff, counts, *, pairs=False, relative=False):
    """Token-weighted paired percentile bootstrap. Transform each draw before taking limits."""
    if pairs:
        diff, counts = (v.reshape(-1, 2).sum(axis=1) for v in (diff, counts))
    central = math.fsum(diff) / counts.sum()
    draws = weights(tuple(counts)) @ diff
    if relative:
        central, draws = np.expm1(central), np.expm1(draws)
    # https://numpy.org/doc/stable/reference/generated/numpy.percentile.html
    low, high = np.percentile(draws, [2.5, 97.5], method="linear")
    return {"delta": central, "low": low, "high": high}


def choose(means):
    """Apply the registered tie rule to development losses only."""
    return min(lr for lr, dev in means.items() if dev <= min(means.values()) + 1e-4)


def contrast(diff, counts):
    """Keep variability over stories separate from variability over three seeds."""
    out = estimate(np.mean(diff, axis=0), counts)
    values = np.sum(diff, axis=1) / counts.sum()
    mean, sd = values.mean(), values.std(ddof=1)
    # Exact inverse Student CDF for df=2. The rounded value is 4.303.
    # https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm
    half = 0.95 * math.sqrt(2 / (1 - 0.95**2)) * sd / math.sqrt(3)
    verdict = (
        "contradicts lower NLL" if out["low"] > 0 else "supports lower NLL" if out["high"] < 0 else "inconclusive"
    )
    return dict(
        **out,
        values=values,
        seeds=[0, 1, 2],
        verdict=verdict,
        seed_interval={"mean": mean, "low": mean - half, "high": mean + half, "sd": sd, "df": 2},
    )


def differences(losses, left, right):
    """Pair corresponding seeds without combining them into extra stories."""
    return np.stack([losses[i] - losses[j] for i, j in zip(left, right, strict=True)])


def original(losses, n):
    """Rebuild the registered contrasts and per-target relative perplexity changes."""
    diffs = {
        name: differences(losses, PROMPT, BASE[arm])
        for name, arm in (("Prompt", "one"), ("Prompt vs direct", "direct"), ("Prompt vs matched", "matched"))
    }
    for name, start in (("Static", 52), ("Token", 60), ("Dense", 68)):
        diffs[name] = np.stack([losses[str(i)] - losses[str(i + 1)] for i in range(start, start + 6, 2)])
    diffs["Mean across schedules"] = np.mean([diffs[k] for k in ("Prompt", "Static", "Token")], axis=0)
    comparisons = {}
    for name, diff in diffs.items():
        result = contrast(diff, n)
        v = result["values"]
        comparisons[name] = dict(
            **result, sd=v.std(ddof=1), minimum=v.min(), maximum=v.max(), negative=int(np.count_nonzero(v < 0))
        )
    changes = {i: estimate(losses[f"18-E06.{k}"] - losses[i], n, relative=True) for k, i in enumerate(DIRECT)}
    status = (
        "contradicted"
        if any(r["low"] > 0.05 for r in changes.values())
        else "supported"
        if all(r["high"] <= 0.05 for r in changes.values())
        else "inconclusive"
    )
    return comparisons, dict(**changes, verdict=status)


def assignments(losses, n):
    """Evaluate the amended diagonal-minus-other-rows contrast separately per stage."""
    inner = [["15", "16", "17"], ["74", "75", "76"], ["77", "78", "79"]]
    outer = [[f"{i}-E06.{j}" for j in range(3)] for i in ("18", "80", "81")]
    results = {}
    for stage, grid, targets in (("inner", inner, DIRECT), ("outer", outer, inner[0])):
        x = np.array([[losses[i] for i in row] for row in grid])
        diff = np.array([x[j, j] - x[[j - 1, j - 2], j].mean(axis=0) for j in range(3)])
        targets_ci = {target: estimate(diff[j], n) for j, target in enumerate(targets)}
        results[stage] = dict(
            **estimate(diff.mean(axis=0), n), per_target=targets_ci, nll_grid=x.sum(axis=2) / n.sum()
        )
    return results


def interventions(losses, counts):
    """Use aligned references for token swaps and resample whole adjacent pairs for all swaps."""
    results = {}
    for key, changed in losses.items():
        i, _, label = key.partition("-")
        if label not in SWAPS and not label.startswith(("E08.", "E12.", "E13.", "E19.")):
            continue
        token = label == "E18.0"
        n = counts["swap" if token else "test"]
        diff = changed - losses[i + "-aligned" if token else i]
        pairs = label in SWAPS
        units = diff.reshape(-1, 2).sum(axis=1) if pairs else diff
        results[key] = dict(**estimate(diff, n, pairs=pairs), raised=int((units > 0).sum()), units=len(units))
    return results


def grid(design, trained, metrics, extension):
    """Reconstruct cell membership independently of the saved analysis selection."""
    base = {i for ids in BASE.values() for i in ids} | {"52", "53", "68", "69"}
    rates = defaultdict(lambda: defaultdict(dict))
    needed = {}
    # Process both extension rungs only after the preceding grid is complete.
    for i, run in sorted(design.items(), key=lambda p: p[1].get("extension", 0)):
        if i not in base and not run.get("tuning"):
            continue
        rung = run.get("extension", 0)
        if rung and not extension:
            continue
        mode = run["mode"]
        family = "dense" if run.get("generator") == "dense" else "static" if mode == "static" else "primary"
        arm = (
            ("matched" if run.get("matched") else "direct")
            if mode == "direct"
            else ("two" if run["levels"] == 2 else "one")
        )
        lr = run["lr"]
        group = rates[family, arm]
        if rung == 2:
            first = {
                rate: np.mean([metrics[j, "dev"] for j in seeds.values()])
                for rate, seeds in group.items()
                if rate < lr
            }
            needed[i] = choose(first) == lr / 2
            compare(i in trained, needed[i], i + " extension")
            if not needed[i]:
                continue
        history = trained[i]["history"]
        if history[-1]["dev_loss"] >= history[0]["dev_loss"]:
            raise ValueError(f"{i} did not improve on development, review +infinity rule")
        if run["seed"] in group[lr]:
            raise ValueError(f"Duplicated tuning cell {i}")
        group[lr][run["seed"]] = i
    # Check that every first-grid arm received five rates. The extension adds
    # a doubling precisely for arms whose preceding selection hit the upper edge.
    for (family, arm), group in rates.items():
        start = 0.00025 if family == "dense" else 0.001
        expected = [start * 2**k for k in range(5)]
        if extension:
            for _ in range(2):
                means = {rate: np.mean([metrics[j, "dev"] for j in group[rate].values()]) for rate in expected}
                if choose(means) != expected[-1]:
                    break
                expected.append(2 * expected[-1])
        compare(sorted(group), expected, f"{family}/{arm} grid")
    return rates, needed


def tuning(design, trained, metrics, losses, n, extension):
    """Apply the selection rule before looking up test performance of each selected fit."""
    rates, needed = grid(design, trained, metrics, extension)
    selection, arms, cells = defaultdict(dict), defaultdict(dict), {}
    for (family, arm), group in rates.items():
        for seeds in group.values():
            compare(sorted(seeds), [0, 1, 2] if family == "primary" else [0], family)
        means = {lr: np.mean([metrics[i, "dev"] for i in seeds.values()]) for lr, seeds in group.items()}
        chosen = choose(means)
        ids = [group[chosen][k] for k in sorted(group[chosen])]
        selection[family][arm] = {
            "lr": chosen,
            "dev": means[chosen],
            "edge": chosen in (min(means), max(means)),
            "means": {str(lr): x for lr, x in means.items()},
        }
        arms[family][arm] = {
            "ids": ids,
            "lr": chosen,
            "test": np.mean([metrics[i, "test"] for i in ids]),
            "accuracy": np.mean([metrics[i, "accuracy"] for i in ids]),
        }
        for lr, seeds in group.items():
            for seed, i in seeds.items():
                cells[i] = {
                    "seed": seed,
                    "arm": arm,
                    "family": family,
                    "lr": lr,
                    "dev": metrics[i, "dev"],
                    "test": metrics[i, "test"],
                    "accuracy": metrics[i, "accuracy"],
                    "status": "complete",
                }
    main = arms["primary"]
    comparisons = {}
    for other in ("one", "direct", "matched"):
        diff = differences(losses, main["two"]["ids"], main[other]["ids"])
        name = "Tuned prompt" + ("" if other == "one" else " vs " + other)
        comparisons[name] = dict(**contrast(diff, n), lr=[main["two"]["lr"], main[other]["lr"]])
    # Primary cell means have no ties. Verify that property before using ordinal ranks.
    primary = [cell for cell in cells.values() if cell["family"] == "primary"]
    ranks = []
    for split in ("dev", "test"):
        values = [cell[split] for cell in primary]
        if len(set(values)) != len(values):
            raise ValueError("Tied values require average ranks")
        ranks.append(np.argsort(np.argsort(values)))
    selected = {arm: x["lr"] for arm, x in main.items()}
    output = {
        "selection": selection,
        "arms": arms,
        "comparisons": comparisons,
        "agreement": {"cells": len(primary), "spearman": np.corrcoef(ranks)[0, 1]},
    }
    if extension:
        dense = {arm: x["lr"] for arm, x in arms["dense"].items()}
        output["needed"] = needed
        output["hypotheses"] = {
            "P1": {"holds": all(x["low"] > 0 for x in comparisons.values())},
            "P2": {"holds": max(selected.values()) < 0.064, "selected": selected},
            "P3": {"holds": min(dense.values()) >= 0.008, "selected": dense},
        }
    else:
        fixed = {arm: np.mean([metrics[i, "test"] for i in ids]) for arm, ids in BASE.items()}
        before, after = np.ptp(list(fixed.values())), np.ptp([x["test"] for x in main.values()])
        dense_one = np.mean([metrics[i, "test"] for i in ("69", "71", "73")])
        threshold = (fixed["direct"] + dense_one) / 2
        output["hypotheses"] = {
            "H1": {"holds": min(selected.values()) > 0.001, "selected": selected},
            "H2": {"holds": bool(after < before), "registered": before, "tuned": after},
            "H3": {"holds": bool(main["direct"]["test"] <= threshold), "threshold": threshold},
        }
        checks = {}
        for i, ref in (("82", "14"), ("146", "02")):
            diff = abs(metrics[i, "test"] - metrics[ref, "test"])
            checks[i] = {"reference": ref, "difference": diff, "holds": bool(diff <= 0.005)}
        output["repeats"] = checks
    return output, cells


def reconcile(result, grids, effects):
    """Only now access the published summary as a comparator, never as input to estimates."""
    saved = read(R / "analysis.json")
    for key in ("preservation", "assignments"):
        compare(saved[key], result[key], key)
    for key in ("original", "tuning", "tuning_extension"):
        if key == "original":
            reference = saved["comparisons"]
            expected = result[key]
            interventions_saved = saved["interventions"]
            subset = {k: v for k, v in effects.items() if int(k.split("-")[0]) <= 73}
        else:
            published = saved[key]
            reference = published["contrasts"]
            expected = result[key]["comparisons"]
            compare(published, {k: v for k, v in result[key].items() if k not in ("comparisons", "repeats")}, key)
            cells = {x["id"]: x for x in published["cells"]}
            compare(sorted(cells), sorted(grids[key]), key)
            compare(cells, grids[key], key)
            if key == "tuning":
                compare({x["id"]: x for x in published["checks"]}, result[key]["repeats"], key)
            interventions_saved = published["swaps"]
            subset = {k: v for k, v in effects.items() if k.split("-")[0] in cells and k.endswith(tuple(SWAPS))}
        compare({x["name"]: x for x in reference}, expected, key)
        compare(sorted(interventions_saved), sorted(subset), key)
        compare(interventions_saved, subset, key)


def main():
    """Write a separate, deterministic receipt only after the comparisons pass."""
    design = {r["id"]: r for r in read(ROOT / "design.json")["runs"]}
    counts, losses, metrics, trained, summary = load_runs(design)
    n = counts["test"]
    contrasts, preservation = original(losses, n)
    result = {
        "coverage": summary,
        "original": contrasts,
        "preservation": preservation,
        "assignments": assignments(losses, n),
    }
    cells = {}
    for key in ("tuning", "tuning_extension"):
        result[key], cells[key] = tuning(design, trained, metrics, losses, n, key == "tuning_extension")
    effects = interventions(losses, counts)
    reconcile(result, cells, effects)
    result["verification"] = {
        "comparator": "results/analysis.json",
        "matched": True,
        "unique_interventions": len(effects),
        "grid_cells": {key: len(rows) for key, rows in cells.items()},
        "numpy": np.__version__,
        "bootstrap": "PCG64, linear percentile 95%, paired, conditional on fitted models",
        "draws": DRAWS,
        "seed": SEED,
        "relative_and_absolute_tolerance": TOL,
        "limits": "Split hashes and story count vectors agree across files. The archive lacks row identities "
        "and per-token scores. No model execution or independent confirmation of original data, "
        "checkpoint contents, exact token masks, KL values or prediction agreement.",
    }
    content = json.dumps(result, indent=2, allow_nan=False, default=lambda a: a.tolist())
    (R / "archive-statistics.json").write_text(content + "\n", encoding="utf-8", newline="\n")
    print(summary, result["verification"])


if __name__ == "__main__":
    main()
