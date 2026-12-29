"""Audit saved run metadata using only the standard library. Run from the project root.

The model contracts in reports/plan.md and reports/preregistration.md supply the
equations. This script reads no checkpoints and imports no model or reporting code.
"""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

RESULTS = Path("results")


def read(path):
    """Use the archived JSON values as written, without loading the training environment."""
    return json.loads(path.read_bytes())


def check(ok, *context):
    """Keep checks active even when Python runs with optimization enabled."""
    if not ok:
        raise ValueError(context)


def parameters(run, design, vocab):
    """Count optimized scalars, including each ID's codes and both GRU bias vectors.

    https://docs.pytorch.org/docs/2.15/generated/torch.nn.GRU.html
    """
    depth, mode = run["levels"], run["mode"]
    layers, width = (4, 128) if run.get("large") else (2, 64)
    size = 2 * vocab * width + layers * (12 * width**2 + 2 * width) + width
    if not depth:
        return size
    if mode == "staged":
        if depth == 2:
            size = parameters(design[run["parents"][0]], design, vocab)
        c, h = run.get("chunk", 32), run.get("hidden", 64)
        return len(run["parents"]) * 32 * math.ceil(size / c) + h * (32 + c)
    encoder = 32 * vocab + 3 * 32 * (32 + 32 + 2)
    if run.get("generator") == "dense":
        return encoder + ((32 + size) * 64 if depth == 1 else (32 + 8 * (size + 1)) * 8)
    return size + depth * 2 * 32 * 64 + (0 if mode == "static" else encoder + 32 * 64)


def history(run, record):
    """Check all logged rates and gradient norms. Unlogged steps remain unobserved."""
    rid = run["id"]
    total = 4096 if run["mode"] == "staged" else 2048
    warm = round(total / 20)
    rows = record["history"]
    steps = [row["step"] for row in rows]
    saved = {0, 256, 512, 1024, 2048, total}
    check(
        record["updates"] == steps[-1] == total and sorted(set(steps)) == steps,
        rid,
        "steps",
    )
    check(set(record["checkpoints"]) == set(map(str, saved)), rid, "snapshots")
    check(record["checkpoints"][str(total)] == record["sha256"], rid, "final digest")
    check((saved - {0}) | {1} <= set(steps) and rows[-1]["lr"] == 0, rid, "schedule")
    for row in rows:
        step = row["step"]
        if step:
            phase = (step - warm) / (total - warm)
            rate = step / warm if step <= warm else (1 + math.cos(math.pi * phase)) / 2
            check(
                math.isclose(run["lr"] * rate, row["lr"], rel_tol=0, abs_tol=1e-15),
                rid,
                step,
            )
            check(
                math.isfinite(row["loss"]) and 0 < row["grad"] < math.inf,
                rid,
                step,
                "loss/grad",
            )
    return len(steps) - int(0 in steps)


def initial_groups(runs, train):
    """Group by all architecture choices and training seed, allowing different rates."""
    groups = defaultdict(list)
    for rid in sorted(train, key=lambda x: (x.startswith("L"), int(x.lstrip("L")))):
        r = runs[rid]
        if r["mode"] != "staged":
            groups[
                (
                    r["mode"],
                    r["levels"],
                    r.get("generator"),
                    r["seed"],
                    r.get("large"),
                    r.get("matched"),
                )
            ].append(rid)
    mismatch = []
    for group in groups.values():
        by_digest = defaultdict(list)
        diagnostics = set()
        for rid in group:
            by_digest[train[rid]["checkpoints"]["0"]].append(rid)
            start, first = train[rid]["history"][:2]
            check(start["step"] == 0 and first["step"] == 1, rid, "initialization")
            diagnostics.add(
                (
                    start["dev_loss"],
                    first["loss"],
                    first["logit_rms"],
                    first["grad"],
                    tuple(first["decoder_stds"]),
                )
            )
        check(len(diagnostics) == 1, group, "different initial diagnostics")
        if len(by_digest) > 1:
            mismatch.append(
                {"by_file_sha256": dict(by_digest), "initial_diagnostics_equal": True}
            )
    return {
        "repeated_groups": sum(len(ids) > 1 for ids in groups.values()),
        "groups_with_different_file_hashes": len(mismatch),
        "different_step_zero_file_hashes": mismatch,
    }


def controls(evals):
    """Compare initial test losses for the matched two, direct and one generator arms."""
    rows = []
    for seed, base in enumerate((1, 5, 9)):
        scores = {
            f"{base + j:02}": evals[f"{base + j:02}"]["endpoints"][key]["nll"]
            for j, key in [(0, "E10.0"), (2, "E04.0"), (3, "E10.0")]
        }
        rows.append(
            {
                "seed": seed,
                "nll": scores,
                "spread": max(scores.values()) - min(scores.values()),
            }
        )
    return rows


def diagnostics(evals, counts):
    """Check independent identities that need neither logits nor weight tensors."""
    errors = []
    for rid, run in evals.items():
        for label, item in run["endpoints"].items():
            if label.startswith(("E20.", "E24.")):
                # Linear interpolation at (n - 1) * .95, matching NumPy's default.
                # https://numpy.org/doc/stable/reference/generated/numpy.percentile.html
                check(
                    len(item["traces"]) == 32
                    and all(
                        len(row) == 2 and all(0 < x < math.inf for x in row)
                        for row in item["traces"]
                    ),
                    rid,
                    label,
                    "trace shape and times",
                )
                for j, column in enumerate(zip(*item["traces"], strict=True)):
                    x = sorted(column)
                    check(
                        math.isclose(median(x), item["median"][j]), rid, label, "median"
                    )
                    check(
                        math.isclose(0.55 * x[29] + 0.45 * x[30], item["p95"][j]),
                        rid,
                        label,
                        "p95",
                    )
                counts["latency_endpoints"] += 1
            if label.removeprefix("early:").startswith(("E05.", "E06.", "E07.")):
                check(
                    set(item["vs_original"]) == {"02", "06", "10"},
                    rid,
                    label,
                    "references",
                )
                for key, ref in item["vs_original"].items():
                    # The harness sums each batch in FP32 before accumulation in FP64.
                    error = abs(ref["delta_nll"] - (item["nll"] - evals[key]["nll"]))
                    check(error < 1e-6 and 0 <= ref["kl"] < math.inf, rid, label, key)
                    errors.append(error)
                    hits = ref["agreement"] * item["tokens"]
                    check(
                        0 <= hits <= item["tokens"] and abs(hits - round(hits)) < 1e-6,
                        rid,
                        label,
                        key,
                        "agreement",
                    )
    counts["staged_reference_comparisons"] = len(errors)
    return max(errors)


def verify():
    """Read each completed fit and cross-check its configuration, exposures and parents."""
    runs = {r["id"]: r for r in read(Path("design.json"))["runs"]}
    train = {p.parent.name: read(p) for p in sorted(RESULTS.glob("*/train.json"))}
    check(
        set(train) == {p.parent.name for p in RESULTS.glob("*/eval.json")},
        "paired records",
    )
    evals = {rid: read(RESULTS / rid / "eval.json") for rid in train}
    data = read(RESULTS / "data.json")
    sizes = {
        i: parameters(runs[i], runs, data["tokenizer"]["vocab_size"]) for i in train
    }
    counts = Counter(fits=len(train))
    for rid, record in train.items():
        r = runs[rid]
        check(
            r == record["config"] and record["params"] == sizes[rid],
            rid,
            "configuration",
        )
        counts["logged_updates"] += history(r, record)
        if r["mode"] == "staged":
            targets = sum(sizes[j] for j in r["parents"])
            check(
                record["weights_fitted"] == targets * record["updates"],
                rid,
                "weight exposure",
            )
            for parent in r["parents"]:
                key = "checkpoints" if "source_step" in r else "sha256"
                check(
                    record["parents"][parent] == train[parent][key],
                    rid,
                    parent,
                    "lineage",
                )
            counts["staged"] += 1
        else:
            rows = record["history"]
            check(
                record["supervised_tokens"] == data["splits"]["train"]["targets"],
                rid,
                "exposure",
            )
            check(
                rows[-1]["dev_loss"] < rows[0]["dev_loss"],
                rid,
                "development improvement",
            )
            counts["language_models"] += 1
            if r["levels"] == 2:
                for key in ("generator_grad", "decoder_grad"):
                    check(
                        0 < rows[1][key] < math.inf, rid, "first-step intermediate", key
                    )
                counts["two_generator_language_models"] += 1
    error = diagnostics(evals, counts)
    return {
        "counts": dict(counts),
        "initialization": initial_groups(runs, train),
        "matched_initial_scores": controls(evals),
        "max_staged_delta_error": error,
        "original_decoder_parameters": sum(sizes[rid] for rid in ("02", "06", "10")),
        "parameter_counts": sizes,
    }


if __name__ == "__main__":
    summary = verify()
    (RESULTS / "archive-methods.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(summary["counts"])
