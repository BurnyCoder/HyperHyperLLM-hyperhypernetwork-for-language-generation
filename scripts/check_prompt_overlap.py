"""Reproduce the retrospective prompt and substring exclusions from raw windows.

Run with uv run --no-sync python scripts/check_prompt_overlap.py. No model is loaded.
The [original design](../reports/preregistration.md) supplies the primary pairs and
bootstrap scheme. Removing stories is a post hoc sensitivity check.
"""
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATA = Path(os.environ.get("HH_HOME", ROOT / ".private")) / "data"
RESULTS = ROOT / "results"
PAIRS = (("01", "04"), ("05", "08"), ("09", "12"))
WIDTH, SEED, DRAWS = 32, 20261217, 10000


def verified(path, digest):
    """Reject changed source windows and scores before any comparison."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected digest for {path.name}")
    return np.load(io.BytesIO(data), allow_pickle=False)


def ordinary_spans(story):
    """Index all length-32 pieces of a story before EOS, omitting the initial BOS."""
    # Each window has one leading BOS. Stop at the first other special token.
    special = np.flatnonzero(story[1:] < 3)
    stop = int(special[0]) + 1 if special.size else len(story)
    for start in range(1, stop - WIDTH + 1):
        yield story[start:start + WIDTH].tobytes()


def masks(train, test):
    """Use exact token identities and never concatenate adjacent stories."""
    if any((rows[:, 0] != 1).any() or (rows[:, 1:WIDTH] < 3).any() for rows in (train, test)):
        raise ValueError("Unexpected prompt structure")
    prompts = {row[:WIDTH].tobytes() for row in train}
    prefix = np.array([row[:WIDTH].tobytes() in prompts for row in test])
    # Keep only candidate substrings on the smaller side of the join.
    test_spans = {seq for row in test for seq in ordinary_spans(row)}
    shared = {seq for row in train for seq in ordinary_spans(row) if seq in test_spans}
    span = np.array([any(seq in shared for seq in ordinary_spans(row)) for row in test])
    return prefix, span


def loss(run, target_counts, test):
    """Check that the loss totals use the same test order and per-story denominator."""
    folder = RESULTS / run
    ev = json.loads((folder / "eval.json").read_text(encoding="utf-8"))
    if ev["lineage"]["windows"] != test["sha256"] or ev["lineage"]["stories"] != test["story_ids_sha256"]:
        raise ValueError(f"Test identity mismatch in {run}")
    path = folder / "E09.0.npz"
    with verified(path, ev["scores"][path.name]) as scores:
        if not np.array_equal(scores["count"], target_counts):
            raise ValueError(f"Target counts differ for {run}")
        return scores["loss"]


def contrast(per_seed, targets):
    """Within a draw, every model and seed receives the same resampled stories."""
    differences = per_seed.sum(axis=1) / targets.sum()
    # By linearity, averaging seed-specific numerators first gives the same statistic.
    averages = per_seed.mean(axis=0)
    # https://numpy.org/doc/stable/reference/random/generated/numpy.random.PCG64.html
    rng = np.random.Generator(np.random.PCG64(SEED))
    values = np.empty(DRAWS)
    for start in range(0, DRAWS, 200):
        block = values[start:start + 200]
        sample = rng.integers(len(targets), size=(len(block), len(targets)))
        block[:] = averages[sample].sum(axis=1) / targets[sample].sum(axis=1)
    return {"stories": len(targets), "targets": int(targets.sum()),
            "seed_nll_differences": differences.tolist(), "mean_nll_difference": float(differences.mean()),
            "paired_story_ci95": np.quantile(values, [0.025, 0.975], method="linear").tolist()}


def main():
    splits = json.loads((RESULTS / "data.json").read_text(encoding="utf-8"))["splits"]
    train, test = (verified(DATA / f"{name}.npy", splits[name]["sha256"]) for name in ("train", "test"))
    prefix, span = masks(train, test)
    keep = ~(prefix | span)
    targets = np.count_nonzero(test[:, WIDTH:], axis=1)
    paired = np.array([loss(a, targets, splits["test"]) - loss(b, targets, splits["test"]) for a, b in PAIRS])
    record = {
        "status": "post hoc sensitivity, conditional on the fitted checkpoints and retained stories",
        "numerator": "two generators minus one generator, continuation loss in nats",
        "pairs": PAIRS, "span_tokens": WIDTH, "rng": "PCG64", "seed": SEED, "draws": DRAWS,
        "test_stories": len(test), "matching_prompt_including_bos": int(prefix.sum()),
        "matching_ordinary_span": int(span.sum()), "intersection": int((prefix & span).sum()),
        "excluded_union": int((~keep).sum()), "retained": contrast(paired[:, keep], targets[keep]),
    }
    output = RESULTS / "independent-prompt-overlap.json"
    output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
