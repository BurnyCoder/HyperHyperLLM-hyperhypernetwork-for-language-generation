"""Rebuild HyperHyperLLM score statistics without loading a model or the study code.

Run from the checkout with uv run --no-sync python scripts/check_study_scores.py.
The numerical contracts are in reports/preregistration.md and reports/amendment-*.md.
All inputs come from design.json and results/. Published aggregates serve as checks only.
"""

import hashlib
import json
import math
import statistics
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
DRAWS, SEED = 10_000, 20261217
LIMIT = 1e-10
DIRECT = ["02", "06", "10"]
PRIMARY = {"E02", "E03", "E05", "E06", "E09", "E14", "E16", "E21", "E22", "scale"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, context):
    """Keep the checks active even when Python runs with optimization."""
    if not ok:
        raise ValueError(context)


def compare(actual, published, where):
    """Check all reconstructed fields, including nested seed estimates and decisions."""
    if isinstance(actual, dict):
        for key, value in actual.items():
            compare(value, published[key], f"{where}/{key}")
    elif isinstance(actual, list):
        for idx, (x, y) in enumerate(zip(actual, published, strict=True)):
            compare(x, y, f"{where}/{idx}")
    else:
        same = (math.isclose(actual, published, abs_tol=LIMIT, rel_tol=LIMIT)
                if isinstance(actual, float) else actual == published)
        require(same, f"{where} recomputed {actual}, recorded {published}")


def summarize(loss, correct, count):
    """Sum masked losses before dividing, as required for corpus perplexity.

    https://huggingface.co/docs/transformers/en/perplexity
    """
    require(count.ndim == 1 and count.shape == loss.shape and count.size > 0
            and ((count >= 1) & (count <= 96) & (count == np.floor(count))).all()
            and np.isfinite(loss).all() and (loss >= 0).all(), "Invalid story totals")
    tokens = int(count.sum())
    nll = math.fsum(loss) / tokens
    result = {"stories": len(count), "tokens": tokens, "nll": nll, "ppl": math.exp(nll)}
    if correct is not None:
        require(correct.shape == count.shape and
                ((correct >= 0) & (correct <= count) & (correct == np.floor(correct))).all(),
                "Invalid correct-token count")
        result["accuracy"] = math.fsum(correct) / tokens
    return result


def swap_counts(n):
    """Only score positions with a real token in both members of each donor pair."""
    return np.minimum(n, n[np.arange(n.size) ^ 1])


def arrays(path, sha=None):
    """Read numeric data only. See https://numpy.org/doc/stable/reference/generated/numpy.load.html."""
    if sha:
        require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, path)
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def timing(row):
    """Recover latency quantiles from retained traces, apart from measurement validity."""
    traces = np.array(row["traces"])
    require(traces.shape == (32, 2) and (traces > 0).all(), "Latency traces")
    med, tail = np.quantile(traces, [.5, .95], axis=0)
    return {"median": med.tolist(), "p95": tail.tolist(), "tokens_per_second": 96 / float(med[1])}


def load_records(runs):
    """Check each run's identities, score files, denominators, primary means and latency."""
    data = read(R / "data.json")
    manifest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    test, dev = (data["splits"][s] for s in ("test", "dev"))
    totals, raw, development, latencies, means = {}, {}, {}, {}, {}
    counts = {}
    for rid, spec in runs.items():
        folder = R / rid
        if not (folder / "eval.json").exists():
            require(rid in ("L02", "L03") or spec.get("extension") == 2, rid)
            continue
        train, ev = read(folder / "train.json"), read(folder / "eval.json")
        steps = 4096 if spec["mode"] == "staged" else 2048
        require(train["config"] == spec and train["id"] == rid == ev["id"], rid)
        require(train["manifest"] == manifest and train["updates"] == steps
                and train["checkpoints"][str(steps)] == train["sha256"], rid)
        compare({"model": train["sha256"], "manifest": manifest, "windows": test["sha256"],
                     "stories": test["story_ids_sha256"], "tokenizer": data["tokenizer"]["sha256"]},
                ev["lineage"], rid)
        rows = {}
        for label, recorded in ev["endpoints"].items():
            tag = f"{rid}-{label}"
            if label.startswith(("E20.", "E24.")):
                latencies[tag] = timing(recorded)
                compare(latencies[tag], recorded, tag)
                continue
            name = label.replace(":", "-") + ".npz"
            require(name == recorded["scores"], tag)
            row = arrays(folder / name, ev["scores"][name])
            n = row["count"]
            require(n.size == test["stories"], tag)
            summary = summarize(row["loss"], row["correct"], n)
            compare(summary, recorded, tag)
            if label == "E18.0":
                summary["aligned"] = summarize(row["reference_loss"], row["reference_correct"], n)
            else:
                require(n.sum() == test["targets"] and np.array_equal(n, counts.setdefault("test", n)), tag)
            rows[label] = row
            totals[tag] = summary
        require({k.replace(":", "-") + ".npz" for k in rows} == set(ev["scores"])
                == {f.name for f in folder.glob("*.npz")}, rid)
        if "E18.0" in rows:
            check_swap(rows["E18.0"], rows["E16.0"])
        raw[rid] = rows
        labels = [k for k in rows if k.split(".")[0] in PRIMARY]
        require(len(labels) == len(spec.get("parents", [rid])), rid)
        means[rid] = {key: statistics.mean(totals[f"{rid}-{l}"][key] for l in labels)
                      for key in ("nll", "accuracy")}
        means[rid].update(ppl=math.exp(means[rid]["nll"]),
                          eos_rate=statistics.mean(int(item["eos"]) for item in ev["examples"]))
        compare(means[rid], ev, rid)
        if (folder / "dev.json").exists():
            record = read(folder / "dev.json")
            label, = labels
            compare({"id": rid, "label": label, "windows": dev["sha256"], "model": train["sha256"],
                         "stories_sha256": dev["story_ids_sha256"]}, record, rid)
            name = label + ".npz"
            require(set(record["scores"]) == {name} == {f.name for f in (folder / "dev").glob("*.npz")}, rid)
            row = arrays(folder / "dev" / name, record["scores"][name])
            n = row["count"]
            require(n.size == dev["stories"] and n.sum() == dev["targets"]
                    and np.array_equal(n, counts.setdefault("dev", n)), rid)
            result = summarize(row["loss"], row["correct"], n)
            compare({k: v for k, v in result.items() if k != "ppl"}, record, rid)
            development[rid] = result
            curve = [p["dev_loss"] for p in train["history"] if "dev_loss" in p]
            require(curve[-1] < curve[0] and all(map(math.isfinite, curve)), f"Review eligibility of {rid}")
    return raw, {"test": totals, "dev": development, "latency": latencies, "runs": means}


def check_swap(swap, reference):
    """Where no token was dropped, both original and aligned reference totals must agree."""
    n = swap["count"]
    require(np.array_equal(n, swap_counts(reference["count"])), "Token-swap mask")
    dropped = reference["count"] - n
    for key in ["correct", "loss"]:
        delta = reference[key] - swap["reference_" + key]
        require((delta >= 0).all() and (delta[dropped == 0] == 0).all(), key)
        if key == "correct":
            require((delta <= dropped).all(), key)


@lru_cache(maxsize=4)
def multiplicities(size):
    """Count the number of copies of each unit in every paired bootstrap resample.

    Use common indices across arms. See https://aclanthology.org/W04-3250/ §6 and
    https://numpy.org/doc/stable/reference/random/bit_generators/pcg64.html.
    """
    rng = np.random.Generator(np.random.PCG64(SEED))
    weights = np.empty((DRAWS, size))
    for row in weights:
        row[:] = np.bincount(rng.integers(size, size=size), minlength=size)
    return weights


def interval(change, n, pairs=False, relative=False):
    """Use token-weighted ratios on each resample. Relative PPL is transformed before quantiles."""
    if pairs:
        change, n = (v[::2] + v[1::2] for v in (change, n))
    weights = multiplicities(len(n))
    draw = (weights @ change) / (weights @ n)
    delta = math.fsum(change) / math.fsum(n)
    if relative:
        delta, draw = math.expm1(delta), np.expm1(draw)
    lo, hi = np.quantile(draw, [.025, .975])
    return {"delta": delta, "low": float(lo), "high": float(hi)}


def panel(changes, n):
    """Describe seed variability separately from conditional story resampling."""
    values = [math.fsum(row) / math.fsum(n) for row in changes]
    center, sd = statistics.mean(values), statistics.stdev(values)
    df = len(values) - 1
    lo, hi = stats.t.interval(.95, df, loc=center, scale=sd / math.sqrt(len(values)))
    result = interval(np.mean(changes, axis=0), n)
    verdict = ("contradicts lower NLL" if result["low"] > 0 else
               "supports lower NLL" if result["high"] < 0 else "inconclusive")
    result.update(values=values, verdict=verdict,
                  seed_interval={"mean": center, "sd": sd, "df": df, "low": float(lo), "high": float(hi)})
    return result


def choose(values):
    """Apply the registered absolute tolerance to the lowest development mean."""
    means = {rate: statistics.mean(scores) for rate, scores in values.items()}
    best = min(means.values())
    lr = min(rate for rate, mean in means.items() if mean <= best + 1e-4)
    return {"lr": lr, "dev": means[lr], "means": {str(k): v for k, v in means.items()},
                "edge": lr in (min(means), max(means))}


def original(raw, loss, n):
    """Reconstruct original arms, assignment contrasts and intervention denominators."""
    groups = {"Prompt": ([1, 5, 9], [4, 8, 12]), "Static": ([52, 54, 56], [53, 55, 57]),
              "Token": ([60, 62, 64], [61, 63, 65]), "Dense": ([68, 70, 72], [69, 71, 73]),
              "Prompt vs direct": ([1, 5, 9], [2, 6, 10]),
              "Prompt vs matched": ([1, 5, 9], [3, 7, 11])}
    changes = {name: np.array([loss[f"{x:02}"] - loss[f"{y:02}"]
                               for x, y in zip(left, right, strict=True)])
               for name, (left, right) in groups.items()}
    changes["Mean across schedules"] = np.mean([changes[k] for k in ("Prompt", "Static", "Token")], axis=0)
    comparisons = []
    for name, delta in changes.items():
        row = panel(delta, n)
        values = row["values"]
        comparisons.append(dict(row, name=name, seeds=[0, 1, 2], minimum=min(values), maximum=max(values),
                                sd=statistics.stdev(values), negative=sum(x < 0 for x in values)))

    effects = {}
    for rid, endpoints in raw.items():
        for label, score in endpoints.items():
            if label[:3] not in ("E08", "E11", "E12", "E13", "E18", "E19", "E23"):
                continue
            swap = label[:3] in ("E11", "E18", "E23")
            delta = score["loss"] - score.get("reference_loss", loss[rid])
            estimate = interval(delta, score["count"], pairs=swap)
            units = delta[::2] + delta[1::2] if swap else delta
            effects[f"{rid}-{label}"] = dict(estimate, units=len(units), raised=int((units > 0).sum()))
    preservation = {key: interval(raw["18"][f"E06.{j}"]["loss"] - loss[key], n, relative=True)
                    for j, key in enumerate(DIRECT)}
    preservation["verdict"] = ("preserved" if all(r["high"] <= .05 for r in preservation.values())
                               else "contradicted" if any(r["low"] > .05 for r in preservation.values())
                               else "inconclusive")
    grids = {"inner": [[15, 16, 17], [74, 75, 76], [77, 78, 79]],
             "outer": [[r] * 3 for r in (18, 80, 81)]}
    assignments = {}
    for stage, grid in grids.items():
        targets = DIRECT if stage == "inner" else ["15", "16", "17"]
        table = np.array([[loss[str(r)] if stage == "inner" else raw[str(r)][f"E06.{j}"]["loss"]
                           for j, r in enumerate(row)] for row in grid])
        contrasts = [table[i, i] - np.delete(table[:, i], i, axis=0).mean(axis=0) for i in range(3)]
        assignments[stage] = dict(interval(np.mean(contrasts, axis=0), n), targets=targets,
                                  stories=len(n), tokens=int(n.sum()), runs=[list(map(str, row)) for row in grid],
                                  nll_grid=(table.sum(axis=2) / n.sum()).tolist(),
                                  per_target={k: interval(v, n) for k, v in zip(targets, contrasts, strict=True)})
    return {"comparisons": comparisons, "preservation": preservation, "assignments": assignments,
                "interventions": {k: v for k, v in effects.items() if int(k.split("-")[0]) < 82}}, effects


def tuning(runs, metrics, loss, n, effects, extended):
    """Rebuild the development grid and classify the two sets of post hoc predictions."""
    grid, needed, cells = {}, {}, []
    main = metrics["runs"]
    for rid, spec in runs.items():
        if rid == "146" or (rid not in metrics["dev"] and not spec.get("tuning")):
            continue
        if spec.get("extension") and not extended:
            continue
        level, lr = spec["levels"], spec["lr"]
        family = "dense" if spec.get("generator") == "dense" else "static" if spec["mode"] == "static" else "primary"
        arm = ["matched" if spec.get("matched") else "direct", "one", "two"][level]
        rates = grid.setdefault(family, {}).setdefault(arm, {})
        if spec.get("extension") == 2:
            first = {k: [metrics["dev"][r]["nll"] for r in v] for k, v in rates.items() if k < lr}
            needed[rid] = choose(first)["lr"] == lr / 2
            require(needed[rid] == (rid in metrics["dev"]), rid)
            if not needed[rid]:
                continue
        rates.setdefault(lr, []).append(rid)
        cells.append({"family": family, "arm": arm, "seed": spec["seed"], "lr": lr, "id": rid,
                          "dev": metrics["dev"][rid]["nll"], "test": main[rid]["nll"],
                          "accuracy": main[rid]["accuracy"], "status": "complete"})
    selection, arms = {}, {}
    for family, members in grid.items():
        selection[family], arms[family] = {}, {}
        for arm, rates in members.items():
            for ids in rates.values():
                require([runs[i]["seed"] for i in ids] == ([0, 1, 2] if family == "primary" else [0]), ids)
            best = choose({k: [metrics["dev"][r]["nll"] for r in v] for k, v in rates.items()})
            selection[family][arm] = best
            ids, base = rates[best["lr"]], rates[.001]
            arms[family][arm] = {"lr": best["lr"], "ids": ids, "registered_ids": base,
                                     "test": statistics.mean(main[i]["nll"] for i in ids),
                                     "accuracy": statistics.mean(main[i]["accuracy"] for i in ids),
                                     "registered_test": statistics.mean(main[i]["nll"] for i in base)}
    primary = arms["primary"]
    contrasts = []
    for other in ("one", "direct", "matched"):
        x, y = primary["two"], primary[other]
        result = panel([loss[i] - loss[j] for i, j in zip(x["ids"], y["ids"], strict=True)], n)
        contrasts.append(dict(result, name="Tuned prompt" + ("" if other == "one" else f" vs {other}"),
                              seeds=[0, 1, 2], lr=[x["lr"], y["lr"]]))
    rates = {k: v["lr"] for k, v in primary.items()}
    checks = []
    if extended:
        dense = {k: v["lr"] for k, v in arms["dense"].items()}
        verdicts = {row["name"]: row["verdict"] for row in contrasts}
        hypotheses = {"P1": {"holds": set(verdicts.values()) == {"contradicts lower NLL"}, "verdicts": verdicts},
                          "P2": {"holds": .064 not in rates.values(), "selected": rates},
                          "P3": {"holds": min(dense.values()) >= .008, "selected": dense}}
    else:
        for rid, ref in [("82", "14"), ("146", "02")]:
            delta = main[rid]["nll"] - main[ref]["nll"]
            checks.append({"id": rid, "reference": ref, "nll": main[rid]["nll"], "reference_nll": main[ref]["nll"],
                               "difference": delta, "holds": abs(delta) <= .005})
        old, new = (float(np.ptp([r[k] for r in primary.values()])) for k in ("registered_test", "test"))
        base, tuned = primary["direct"]["registered_test"], primary["direct"]["test"]
        dense = statistics.mean(main[i]["nll"] for i in ("69", "71", "73"))
        threshold = (base + dense) / 2
        hypotheses = {"H1": {"holds": min(rates.values()) > .001, "selected": rates},
                          "H2": {"holds": new < old, "registered": old, "tuned": new},
                          "H3": {"holds": tuned <= threshold, "threshold": threshold, "direct_registered": base,
                                  "dense_one": dense, "direct_tuned": tuned}}
    xy = [(r["dev"], r["test"]) for r in cells if r["family"] == "primary"]
    agreement = {"cells": len(xy), "spearman": float(stats.spearmanr(xy).statistic)}
    swaps = {k: dict(v, lr=r["lr"], seed=r["seed"]) for r in cells for k, v in effects.items()
             if k in (r["id"] + "-E11.0", r["id"] + "-E23.0")}
    out = {"cells": cells, "selection": selection, "arms": arms, "contrasts": contrasts, "hypotheses": hypotheses,
               "checks": checks, "agreement": agreement, "swaps": swaps,
               "grid": {f: sorted({r["lr"] for r in cells if r["family"] == f}) for f in grid}}
    if extended:
        out["needed"] = needed
    return out


def analysis(runs, metrics, raw):
    """Recreate all study contrasts before opening the published comparison file."""
    loss = {rid: next(row["loss"] for k, row in table.items() if k.split(".")[0] in PRIMARY)
            for rid, table in raw.items()}
    n = raw["01"]["E09.0"]["count"]
    rebuilt, effects = original(raw, loss, n)
    for key in ["tuning", "tuning_extension"]:
        rebuilt[key] = tuning(runs, metrics, loss, n, effects, key == "tuning_extension")
    published = read(R / "analysis.json")
    compare(rebuilt, published, "analysis")
    for key in ("interventions", "preservation", "assignments"):
        require(rebuilt[key].keys() == published[key].keys(), key)
    for key in ["tuning", "tuning_extension"]:
        require(rebuilt[key]["swaps"].keys() == published[key]["swaps"].keys(), key)
    return rebuilt, loss, n


def extra_panel(values, n, left, right, recorded):
    """Recompute exploratory paired t-tests and story intervals from the additional arrays."""
    row = panel([values[i] - values[j] for i, j in zip(left, right, strict=True)], n)
    if "verdict" not in recorded:
        del row["verdict"]
    t, p = stats.ttest_1samp(row["values"], 0.)
    row["seed_interval"].update(n=len(left), t_stat=float(t), p_two_sided=float(p))
    compare(row, recorded, f"{left} vs {right}")
    return row


def exploratory(loss, n):
    """Separate later raw data stored in results/audit from the study's registered runs."""
    folder = R / "audit"
    v1, v2, v3 = (read(folder / f"{name}.json")
                  for name in ("v1_direct_matched", "v2_dense_multiseed", "v3_fresh_test"))
    manifest = read(folder / "fresh_test_manifest.json")
    fresh, original, totals = {}, dict(loss), {}
    fresh_n = None
    for path in sorted(folder.glob("v*_npz/*.npz")):
        row, key = arrays(path), path.stem
        summary = summarize(row["loss"], None, row["count"])
        totals[path.relative_to(folder).as_posix()] = summary
        if path.parent.name == "v3_npz":
            fresh[key] = row["loss"]
            if fresh_n is None:
                fresh_n = row["count"]
            require(np.array_equal(fresh_n, row["count"]) and len(fresh_n) == manifest["stories"]
                    and fresh_n.sum() == manifest["targets"], key)
            compare(summary["nll"], v3["scores"][key]["fresh_nll"], key)
        else:
            original[key] = row["loss"]
            require(np.array_equal(n, row["count"]), key)
            record = v1 if path.parent.name == "v1_npz" else v2
            compare(summary["nll"], record["runs"][key]["nll"], key)
    require(fresh.keys() == v3["scores"].keys(), "Separate test panel")
    for k, row in fresh.items():
        base = math.fsum(original[k]) / n.sum()
        compare({"orig_test_nll": float(base), "fresh_minus_orig": float(math.fsum(row) / fresh_n.sum() - base)},
                v3["scores"][k], k)

    # Reuse the main per-story files for the overlapping seeds in each comparison.
    replications, p_differences = {}, []
    for rate, base_ids in [("0.001", (2, 6, 10)), ("0.032", (148, 151, 154))]:
        for seed, rid in enumerate(base_ids):
            for offset, arm in enumerate(("direct", "matched")):
                original[f"lr{rate}_s{seed}_{arm}"] = loss[f"{rid + offset:02}"]
        rows = [original[f"lr{rate}_s{i}_direct"] - original[f"lr{rate}_s{i}_matched"] for i in range(8)]
        result = {"all_8seeds_story_bootstrap": interval(np.mean(rows, axis=0), n)}
        for name, group in [("registered_3seeds", rows[:3]), ("fresh_5seeds", rows[3:]), ("all_8seeds", rows)]:
            fit = panel(group, n)
            t, p = stats.ttest_1samp(fit["values"], 0.)
            result[name] = dict(fit["seed_interval"], n=len(group), t_stat=float(t), p_two_sided=float(p))
        published = v1["summary"][rate]
        for label, item in result.items():
            saved = published[label]
            for field, value in item.items():
                if field == "p_two_sided" and abs(value - saved[field]) > LIMIT:
                    p_differences.append({"rate": rate, "panel": label, "scipy": value,
                                              "recorded": saved[field], "difference": value - saved[field]})
                else:
                    compare(value, saved[field], f"{rate}/{label}/{field}")
        replications[rate] = result

    one = ["158", "dense_L1_s1", "dense_L1_s2"]
    two = ["157", "dense_L2_s1", "dense_L2_s2"]
    direct, wider = ["120", "124", "128"], ["148", "151", "154"]
    dense = {}
    for label, (a, b) in zip(v2["summary"]["contrasts_3seed"],
                             [(two, one), (one, direct), (one, wider), (two, direct)], strict=True):
        dense[label] = extra_panel(original, n, a, b, v2["summary"]["contrasts_3seed"][label])
    control = original["dense_L1_s0_constprompt"]
    const = {"const_minus_prompt": interval(control - loss["158"], n),
                 "const_minus_direct16": interval(control - loss["120"], n)}
    compare(const, v2["summary"]["seed0_const_prompt_control"], "constant prompt")
    fresh_rows = {}
    p, q = ["01", "05", "09"], ["106", "110", "114"]
    matches = [(p, ["04", "08", "12"]), (p, DIRECT), (p, ["03", "07", "11"]),
               (q, ["119", "123", "127"]), (q, direct), (q, ["121", "125", "129"]),
               (q, wider), (wider, direct), (two, one), (one, direct)]
    for label, (a, b) in zip(v3["contrasts"], matches, strict=True):
        fresh_rows[label] = extra_panel(fresh, fresh_n, a, b, v3["contrasts"][label])
    return {"files": totals, "direct_minus_matched": replications, "dense": dense, "constant": const,
                "fresh": fresh_rows, "p_differences": p_differences}


def later_reconstructions(means):
    """Check only the arithmetic recoverable from the later staged summaries."""
    data = read(R / "audit/v4_staged_lr.json")["runs"]
    extra = read(R / "audit/v4b_staged_e2e.json")
    grouped = {k: v["targets"] for k, v in data.items()}
    grouped["stage2"] = [dict(t, original_id=k) for k, t in extra["stage2"].items()]
    grouped["stage3"] = extra["stage3"]["targets"]
    result = {}
    for key, group in grouped.items():
        margins = []
        for row in group:
            ref = row["original_id"]
            change = math.expm1(row["nll"] - means[ref]["nll"])
            compare({"ppl": math.exp(row["nll"]), "rel_ppl_change": {"delta": change}}, row, key)
            passes = row["rel_ppl_change"]["high"] <= .05
            if "passes_5pct" in row:
                require(row["passes_5pct"] == passes, key)
            margins.append({"reference": ref, "change": change, "passes_reported_bound": passes})
        if key in data:
            require(data[key]["passes_5pct_preservation"] == all(t["passes_reported_bound"] for t in margins), key)
        result[key] = margins
    return result


def staged_checks(metrics):
    """Compare reference losses reduced during evaluation to sums of stored story losses.

    The evaluator sums some float32 batches before storing float64 totals. Independent
    story sums reduce the same quantities in a different order. Retain the discrepancy.
    """
    errors = {}
    for rid in metrics["runs"]:
        for label, row in read(R / rid / "eval.json")["endpoints"].items():
            if "vs_original" not in row:
                continue
            observed = metrics["test"][f"{rid}-{label}"]["nll"]
            for ref, comparison in row["vs_original"].items():
                ref_nll = metrics["runs"][ref]["nll"]
                errors[f"{rid}-{label}/{ref}"] = observed - ref_nll - comparison["delta_nll"]
            if "vs_one_stage" in row:
                # The shortened target in run 45 differs from the shortened outer
                # optimization in early:E06, which uses full-duration target HNs.
                base = (f"45-early:E05.{label[-1]}" if rid == "45" and label.startswith("E06.")
                        else row["target_id"] + "-E05.0")
                reference = metrics["test"][base]["nll"]
                errors[f"{rid}-{label}/{base}"] = observed - reference - row["vs_one_stage"]["delta_nll"]
    return {"comparisons": len(errors), "max_difference": max(map(abs, errors.values())),
                "largest_at": max(errors, key=lambda key: abs(errors[key]))}


def report(m, analysis, extra, later, staged):
    """Build the public review directly from reconstructed numbers."""
    tune, extension = analysis["tuning"], analysis["tuning_extension"]
    threshold = tune["hypotheses"]["H3"]
    text = [
        "# Independent reconstruction of saved scores",
        "",
        ("This retrospective check started after the published results were visible. It reads "
        "[run definitions](../../design.json), [data commitments](../../results/data.json) and "
        "[primary records](../../results/01/eval.json). It imports no model or study code. "
        "From the project root run `uv run --no-sync python scripts/check_study_scores.py` to recreate "
        "[the calculations](../../results/independent-scores.json) and this report with the "
        "[independent script](../../scripts/check_study_scores.py)."),
        "",
        "## What the saved scores establish",
        "",
        (f"Recalculated {len(m['test'])} test and {len(m['dev'])} development score files across "
        f"{len(m['runs'])} completed runs. The SHA-256 commitments, token totals, token accuracy, "
        "negative log likelihood (NLL) and available perplexities agree with the corresponding records. "
        "The script checks the declared input and checkpoint identities, not the physical origin of each row. "
        f"It also reconstructs medians and 95th percentiles for {len(m['latency'])} sets of latency traces "
        "and the fraction of saved development examples marked as ending with the end token. "
        "Timing traces cannot establish current throughput or isolate hardware interference."),
        "",
        ("NLL equals the sum of negative log probabilities divided by the total scored tokens. "
        "[Perplexity](https://huggingface.co/docs/transformers/en/perplexity) is its exponential. "
        "For runs with multiple reconstruction targets, exponentiating their mean NLL gives the "
        "geometric mean of their perplexities. The score files contain no logits, so they cannot "
        "establish the prediction at each position or reproduce the full probability distributions."),
        "",
        "## Paired contrasts",
        "",
        ("Positive NLL differences favor the comparator. The first row is the sole primary contrast "
        "in the [original protocol](../preregistration.md). The last two groups use the same test stories "
        "after the [tuning](../amendment-tuning.md) and [extension](../amendment-tuning-extension.md) "
        "decisions. They add no independent test sample."),
        "",
        "|Analysis|Two generators minus comparator|Nats per token|Story 95% interval|Seed 95% interval|",
        "|---|---|---:|---:|---:|",
    ]
    for group, rows in [("Original", analysis["comparisons"]), ("Tuning", tune["contrasts"]),
                        ("Extension", extension["contrasts"])]:
        for r in rows:
            s = r["seed_interval"]
            text.append(f"|{group}|{r['name']}|{r['delta']:+.6f}|[{r['low']:+.6f}, {r['high']:+.6f}]"
                        f"|[{s['low']:+.6f}, {s['high']:+.6f}]|")
    text += [
        "",
        ("The original prompt comparison contradicts lower NLL with two generators for these fitted models. "
        "For each matched seed the contrast divides summed story loss differences by all valid tokens. "
        f"The [paired bootstrap](https://aclanthology.org/W04-3250/) uses {DRAWS:,} draws from "
        f"[NumPy PCG64](https://numpy.org/doc/stable/reference/random/bit_generators/pcg64.html) with seed {SEED}. "
        "The script counts how often each story appears in a draw and weights both numerator and denominator "
        "by those counts. It averages seeds equally and takes [percentile bounds](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html). "
        "These intervals describe story sampling conditional on fixed fits, assuming independent story units."),
        "",
        ("[Student t intervals](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm) use the "
        "paired seed differences and hold the test set fixed. Only the tuning amendments specified this "
        "interval in advance. With so few seeds, independence and approximate normality cannot be checked "
        "reliably. Neither interval captures both sources of uncertainty or corrects for selection or multiplicity."),
        "",
        (f"The [published analysis](../../results/analysis.json) agrees on {len(analysis['interventions'])} "
        f"original interventions and {len(extension['swaps'])} swaps across the extended grid. "
        "The groups overlap. Swaps resample adjacent donor pairs, and the token swap compares only positions "
        f"available in both stories ({m['test']['60-E18.0']['tokens']:,} tokens versus "
        f"{m['test']['60-E16.0']['tokens']:,} ordinarily). Where the mask is shorter, the retained aligned "
        "reference sums cannot be derived from the longer sums alone."),
        "",
        "## Reconstruction and assignment",
        "",
        ("Each target must have an upper bound no higher than 5% for preservation. The paired statistic is "
        "exp(generated NLL − original NLL) − 1, applied within each draw. "
        f"The registered preservation prediction is **{analysis['preservation']['verdict']}**."),
        "",
        "|Direct run|Relative perplexity change|Story 95% interval|",
        "|---|---:|---:|",
    ]
    for key in DIRECT:
        r = analysis["preservation"][key]
        text.append(f"|[{key}](../../results/{key}/eval.json)|{r['delta']:+.2%}|[{r['low']:+.2%}, {r['high']:+.2%}]|")
    text += [
        "",
        ("The [initialization amendment](../amendment-initialization.md) compares each designated assignment "
        "with the mean of the other assignments for that target. The outer rotation changes the assignments "
        "jointly. Its average benefit does not transfer to every target."),
        "",
        "|Assignment|Target A|Target B|Target C|Mean NLL change|Mean story 95% interval|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, r in analysis["assignments"].items():
        columns = "|".join(f"{row['delta']:+.5f}" for row in r["per_target"].values())
        text.append(f"|{label}|{columns}|{r['delta']:+.5f}|[{r['low']:+.5f}, {r['high']:+.5f}]|")
    text += [
        "",
        (f"Across {staged['comparisons']} staged reference differences in the [evaluator](../../src/hyperhyperllm/evaluate.py), "
        f"the largest absolute difference from summing per-story files was {staged['max_difference']:.3g} "
        f"nats per token at `{staged['largest_at']}`. The [run 45](../../results/45/eval.json) main comparison "
        "uses shortened inner training. Its early outer evaluation uses the original full-duration inner targets. "
        "KL divergence and prediction agreement require data beyond story loss totals."),
        "",
        "## Development selection",
        "",
        ("The grid search takes the lowest mean development NLL across seeds, breaking ties within "
        "0.0001 nats toward the smaller rate. Both grids reproduce the selections, "
        "[Spearman correlations](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html), "
        "repeat decisions, extension stopping decisions and hypothesis outcomes. A repeat matching the "
        "recorded test NLL alone does not demonstrate bitwise reproducibility."),
        "",
        "|Grid|Primary cells|Development/test rank correlation|Predictions that met their criteria|",
        "|---|---:|---:|---|",
    ]
    for label, block in [("Initial", tune), ("Extended", extension)]:
        passed = ", ".join(k for k, v in block["hypotheses"].items() if v["holds"])
        text.append(f"|{label}|{block['agreement']['cells']}|{block['agreement']['spearman']:.6f}|{passed}|")
    text += [
        "",
        (f"The [H3 criterion](../amendment-tuning.md#predictions-and-falsification) prints 2.6743. "
        f"The unrounded midpoint of {threshold['direct_registered']:.9f} and {threshold['dense_one']:.9f} "
        f"is {threshold['threshold']:.9f}, which rounds to **{threshold['threshold']:.4f}**. "
        f"The tuned direct NLL of {threshold['direct_tuned']:.6f} satisfies both. This checks a numerical "
        "threshold and cannot establish how much of the difference optimization caused."),
        "",
        "## Separate exploratory records",
        "",
        (f"The extra {len(extra['files'])} raw score files for [additional seeds](../../results/audit/v1_npz), "
        "[dense models](../../results/audit/v2_npz) and [another story panel](../../results/audit/v3_npz) "
        "contain loss and count only. Their NLLs and the paired story intervals reconstructed in the "
        "[calculation file](../../results/independent-scores.json) agree with the corresponding records. "
        "No per-story accuracy, complete checkpoint identity or independent ordering proof follows from those "
        "arrays. The dense swap summaries without raw swap scores cannot be re-bootstrapped."),
        "",
        ("For the [additional direct versus matched fits](../../results/audit/v1_direct_matched.json), "
        "[SciPy’s two-sided paired difference tests](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html) "
        f"give the following corrections beyond {LIMIT:g} absolute difference. Treat these p-values as exploratory."),
        "",
        "|Rate|Seed group|Recorded p|Recomputed p|",
        "|---:|---|---:|---:|",
    ]
    for r in extra["p_differences"]:
        text.append(f"|{r['rate']}|{r['panel']}|{r['recorded']:.12f}|{r['scipy']:.12f}|")
    text += [
        "",
        (f"The later [staged grid](../../results/audit/v4_staged_lr.json) and [follow-up](../../results/audit/v4b_staged_e2e.json) "
        f"allow arithmetic checks of {sum(map(len, later.values()))} target-level perplexity changes and "
        "preservation decisions against recorded upper bounds. Their per-story scores are absent. "
        "The intervals therefore remain unverified and these experiments cannot revise the original verdict."),
        "",
    ]
    return "\n".join(text)


def main():
    """Regenerate only the independent evidence and report after all checks pass."""
    runs = {r["id"]: r for r in read(ROOT / "design.json")["runs"]}
    raw, metrics = load_records(runs)
    rebuilt, loss, n = analysis(runs, metrics, raw)
    extra = exploratory(loss, n)
    later = later_reconstructions(metrics["runs"])
    staged = staged_checks(metrics)
    review = report(metrics, rebuilt, extra, later, staged)
    out = {"draws": DRAWS, "seed": SEED, "metrics": metrics, "analysis": rebuilt, "exploratory": extra,
               "staged_reference_checks": staged, "additional_staged": later}
    (R / "independent-scores.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (ROOT / "reports/reviews/independent-scores.md").write_text(review, encoding="utf-8")
    print({k: len(v) for k, v in metrics.items()}, staged)


if __name__ == "__main__":
    main()
