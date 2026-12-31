"""Reconcile training records with the frozen design, without importing the model.

The inputs are design.json, results/data.json, results/scaling.json and individual
train.json / eval.json files. No generated summaries or previous reviews are read.
"""
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(path):
    """Keep these checks independent of the project's loader and environment."""
    return json.loads(path.read_bytes())


def require(condition, label):
    """Stop at a discrepancy, even when Python assertions are disabled."""
    if not condition:
        raise ValueError(label)


def layout(run, runs):
    """Count scalars from architectural dimensions in the original reports/plan.md."""
    width, blocks = (128, 4) if run.get("large") else (64, 2)
    # Each attention and feed-forward sublayer has one gain vector and no biases.
    block = [width, *([width**2] * 4), width, 4 * width**2, 4 * width**2]
    decoder = [1024 * width, *(block * blocks), width, 1024 * width]
    size = sum(decoder)
    depth = run["levels"]
    if depth == 0:
        return decoder
    if run["mode"] == "staged":
        parents = run["parents"]
        target = layout(runs[parents[0]], runs)
        require(all(layout(runs[p], runs) == target for p in parents), run["id"])
        h, c = run.get("hidden", 64), run.get("chunk", 32)
        # A separate code table for every target, with both projections shared.
        return [32 * math.ceil(sum(target) / c) * len(parents), 32 * h, h * c]
    # https://docs.pytorch.org/docs/2.15/generated/torch.nn.GRU.html#gru
    encoder = 1024 * 32 + 3 * 32 * (32 + 32 + 2)
    if run.get("generator") == "dense":
        h = 8 if depth == 2 else 64
        out = h * (1 + size) if depth == 2 else size
        return [encoder, 32 * h, h * out]
    # Each standard generator contributes two projections. Codes occupy one
    # scalar per output since the output chunk and code dimensions are equal.
    require(size % 32 == 0, run["id"])
    root = [size, *([32 * 64, 64 * 32] * depth)]
    return root if run["mode"] == "static" else [*root, encoder, 32 * 64]


def check_history(run, train):
    """Compare every logged rate with warmup and cosine decay, including the endpoint."""
    rid, history = run["id"], train["history"]
    staged = run["mode"] == "staged"
    budget = 4096 if staged else 2048
    require(train["updates"] == history[-1]["step"] == budget, rid)
    require(set(train["checkpoints"]) == {"0", "256", "512", "1024", "2048", str(budget)}, rid)
    require(train["checkpoints"][str(budget)] == train["sha256"], rid)
    if not staged:
        initial, *history = history
        require(initial["step"] == 0 and initial["loss"] == initial["dev_loss"], rid)
        require(history[-1]["dev_loss"] < initial["dev_loss"], rid)
        # Retained intermediate gradients are sampled on the first subbatch.
        require(history[0]["decoder_grad"] > 0, rid)
        if run["levels"] == 2:
            require(history[0]["generator_grad"] > 0, rid)
    warm = round(budget / 20)
    previous = 0
    calibration = 20 if run["mode"] == "token" else 100
    required = {1, calibration, *range(32, budget + 1, 32)}
    require(required <= {row["step"] for row in history}, f"{rid} missing log samples")
    require(history[0]["step"] == 1 and history[-1]["lr"] == 0, rid)
    for row in history:
        step = row["step"]
        require(previous < step and math.isfinite(row["loss"]) and math.isfinite(row["grad"]), rid)
        if not staged and (step in (1, calibration) or step % 256 == 0):
            require(math.isfinite(row["decoder_grad"]), rid)
            if run["levels"] == 2:
                require(math.isfinite(row["generator_grad"]), rid)
        # sin² of the remaining half-period equals the cosine decay in train.py.
        ratio = step / warm if step <= warm else math.sin(
            math.pi * (budget - step) / (2 * (budget - warm))
        ) ** 2
        require(math.isclose(row["lr"] / run["lr"], ratio, abs_tol=1e-14, rel_tol=0),
                f"{rid} learning rate at step {step}")
        previous = step
    return len(history)


def check_reconstruction(run, train, runs, records):
    """Rebuild the final loss from target errors, independently weighting tensor MSEs."""
    rid = run["id"]
    endpoints = read(RESULTS / rid / "eval.json")["endpoints"]
    losses, sizes = [], []
    for index, parent in enumerate(run["parents"]):
        sizes = layout(runs[parent], runs)
        source = records[parent]
        expected = source["checkpoints"] if "source_step" in run else source["sha256"]
        require(train["parents"][parent] == expected, f"{rid} parent {parent}")
        if "source_step" in run:
            require(str(run["source_step"]) in expected, f"{rid} missing parent checkpoint")
        point = endpoints[f"E0{4 + run['levels']}.{index}"]
        require(point["target_id"] == parent, f"{rid} target {index}")
        error = point["target_error"]
        mse = fmean(error["tensor_mse"], weights=sizes)
        # Allow single-precision reduction error across differently sized tensors.
        require(math.isclose(mse, error["mse"], rel_tol=1e-5), f"{rid} tensor MSE")
        kind = run.get("loss", "normalized")
        # Normalization uses frozen *training target* variances. Those tensors
        # are not in the tracked records, so use the recorded per-ID values.
        loss = mse if kind == "mse" else error["normalized_mse"]
        if kind == "cosine":
            loss += 0.1 * (1 - error["cosine"])
        losses.append(loss)
    require(train["weights_fitted"] == train["updates"] * sum(sizes) * len(losses), rid)
    final = train["history"][-1]["loss"]
    # The last update has zero rate. The saved model therefore has the pre-step
    # objective, up to float32 means and cancellation in the cosine term.
    require(math.isclose(fmean(losses), final, rel_tol=1e-5, abs_tol=2e-8), f"{rid} objective")
    return abs(fmean(losses) - final)


def inspect_training():
    """Check all saved fits, listing design entries with no training record separately."""
    runs = {r["id"]: r for r in read(ROOT / "design.json")["runs"]}
    split = read(RESULTS / "data.json")["splits"]["train"]
    records = {p.parent.name: read(p) for p in sorted(RESULTS.glob("*/train.json"))}
    require(records.keys() <= runs.keys(), "Unknown training records")
    missing = sorted(runs.keys() - records.keys())
    # Optional scaling selects a single model. The second grid extension is conditional.
    for rid in missing:
        r = runs[rid]
        require((r.get("large") and rid != read(RESULTS / "scaling.json")["id"])
                or r.get("extension") == 2, f"Missing required run {rid}")
    counts, objectives = Counter(), Counter()
    errors, parameters = {}, {}
    rates = 0
    for rid, train in records.items():
        run = runs[rid]
        require(train["config"] == run and train["id"] == rid, rid)
        counts[run["mode"]] += 1
        parameters[rid] = sum(layout(run, runs))
        require(train["params"] == parameters[rid], f"{rid} parameter count")
        rates += check_history(run, train)
        if run["mode"] == "staged":
            objectives[run.get("loss", "normalized")] += 1
            errors[rid] = check_reconstruction(run, train, runs, records)
        else:
            require(32 * train["updates"] == split["stories"], rid)
            require(train["supervised_tokens"] == split["targets"], rid)
    return {
        "training_records": len(records),
        "missing_design_entries": missing,
        "modes": counts,
        "logged_learning_rates": rates,
        "staged_objectives": objectives,
        "largest_absolute_staged_loss_difference": max(errors.values()),
        "calculated_root_parameters": parameters,
    }


if __name__ == "__main__":
    result = inspect_training()
    (RESULTS / "independent-training.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
