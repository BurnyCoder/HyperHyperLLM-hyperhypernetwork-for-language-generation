"""Reconcile the archived records with Git, the explorer and the review tables.

Run from the root of a full checkout. Only --rebuild also rewrites public artifacts.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

BASE = "a1b1cda757e948b98cf76bc72df4ba66d92f02ae"
REPO = "https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation"
RESULTS = Path("results")


def git(*args):
    """Use committed history for timing and the original list of evidence files."""
    return subprocess.check_output(["git", *args]).decode("utf-8").strip()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def retention(original, current):
    """Check all uses of each image and the complete HTML paragraphs with samples."""
    counts = {}
    for name, pattern in (
        ("images", r"!\[[^]]*\]\(([^)]+)\)"),
        ("examples", r"<p>.*?</p>"),
    ):
        old = Counter(re.findall(pattern, original, re.DOTALL))
        if old - Counter(re.findall(pattern, current, re.DOTALL)):
            raise ValueError(f"README {name} removed or edited")
        counts[name] = old.total()
    return counts


def preserved(before, after):
    """Reject duplicate IDs and changes to any previously registered configuration."""
    index = {r["id"]: r for r in after}
    if len(index) != len(after) or any(index.get(r["id"]) != r for r in before):
        raise ValueError("Run definitions changed or repeat an ID")


def chronology(design):
    """Compare commit clocks with archived start times. Neither proves blinding."""
    previous = []
    timeline = []
    for rev, rid in (
        ("907f5a6", "01"),
        ("7114276", "74"),
        ("3d9392e", "82"),
        ("eb21bdb", "82"),
        ("61fedc8", "147"),
    ):
        runs = json.loads(git("show", f"{rev}:design.json"))["runs"]
        preserved(previous, runs)
        stamp = datetime.fromisoformat(
            git("show", "-s", "--format=%cI", rev)
        ).astimezone(UTC)
        start = datetime.fromisoformat(read(RESULTS / rid / "train.json")["started"])
        if start <= stamp:
            raise ValueError(f"Run {rid} does not follow {rev}")
        timeline.append(
            {
                "commit": rev,
                "utc": stamp.isoformat(),
                "first": rid,
                "started": start.isoformat(),
                "definitions": len(runs),
                "added": len(runs) - len(previous),
            }
        )
        previous = runs
    preserved(previous, design)
    return timeline


def coverage():
    """Compare every public run payload, including complete samples and histories."""
    design = read("design.json")["runs"]
    timeline = chronology(design)
    rows = read("docs/study.json")["runs"]
    configs = {r["id"]: r for r in design}
    if len(rows) != len(design) or {r["id"] for r in rows} != configs.keys():
        raise ValueError("Incomplete or duplicated explorer records")
    dev, early, prior = [], [], []
    for row in rows:
        rid = row["id"]
        root = RESULTS / rid
        if row["status"] != "evaluated":
            if (root / "eval.json").exists() or (root / "train.json").exists():
                raise ValueError(f"Hidden run {rid}")
            continue
        if configs[rid] != row["train"]["config"] or any(
            row[k] != read(root / f"{k}.json") for k in ("train", "eval")
        ):
            raise ValueError(f"Unexpected explorer record {rid}")
        if (root / "dev.json").exists():
            date = datetime.fromisoformat(read(root / "dev.json")["finished"])
            dev.append(rid)
            if date < datetime.fromisoformat(timeline[2]["utc"]):
                early.append(rid)
            if datetime.fromisoformat(row["eval"]["finished"]) < date:
                prior.append(rid)

    # Ignore newly added derived files. No edits to previously tracked evidence are expected.
    files = git("ls-tree", "-r", "--name-only", BASE).splitlines()
    changed = set(git("diff", "--name-only", BASE, "--", "results").splitlines())
    # report() writes the derived analysis with native newlines. Allow a CRLF-only
    # change there on POSIX. The original measurements remain byte-checked by Git.
    analysis = "results/analysis.json"
    if analysis in changed and not git("diff", "--ignore-cr-at-eol", BASE, "--", analysis):
        changed.remove(analysis)
    if changed.intersection(files):
        raise ValueError("Previously tracked evidence changed")
    return {
        "base": BASE,
        "inventory": Counter(p.split("/")[0] if "/" in p else "root" for p in files),
        "timeline": timeline,
        "status": Counter(r["status"] for r in rows),
        "dev": len(dev),
        "before_amendment": early,
        "test_before_dev": len(prior),
        "readme": retention(
            git("show", f"{BASE}:README.md"), Path("README.md").read_text("utf-8")
        ),
    }


def tables(c):
    """Publish point estimates and the distinct units of uncertainty together."""
    stats = read(RESULTS / "archive-statistics.json")
    sensitivity = read(RESULTS / "archive-sensitivity.json")
    lines = [
        "|Comparison|Δ nats/token|95% paired story interval|95% paired seed t-interval|",
        "|---|---:|---:|---:|",
    ]

    def contrast(label, delta, story, seed):
        lines.append(
            f"|{label}|{delta:+.5f}|[{story[0]:+.5f}, {story[1]:+.5f}]|"
            f"[{seed[0]:+.5f}, {seed[1]:+.5f}]|"
        )

    for label, r in stats["original"].items():
        seed = r["seed_interval"]
        contrast(label, r["delta"], (r["low"], r["high"]), (seed["low"], seed["high"]))
    for label, key, grid in (
        ("Initial", "tuning", "initial"),
        ("Extended", "tuning_extension", "extended"),
    ):
        for name, r in stats[key]["comparisons"].items():
            seed = r["seed_interval"]
            contrast(
                f"{label} · {name}",
                r["delta"],
                (r["low"], r["high"]),
                (seed["low"], seed["high"]),
            )
        r = sensitivity["grids"][grid]["direct_minus_matched"]
        contrast(f"{label} · direct minus matched", r["delta"], r["story"], r["seed_t"])
    fresh = sensitivity["followups"]["fresh"]["prompt"]
    contrast(
        "Follow-up stories · prompt", fresh["delta"], fresh["story"], fresh["seed_t"]
    )
    lines += [
        "",
        "|Reconstruction target|Relative perplexity change|95% paired story interval|",
        "|---|---:|---:|",
    ]
    for rid in ("02", "06", "10"):
        r = stats["preservation"][rid]
        lines.append(f"|{rid}|{r['delta']:+.2%}|[{r['low']:+.2%}, {r['high']:+.2%}]|")

    h, p = stats["tuning"]["hypotheses"], stats["tuning_extension"]["hypotheses"]
    decisions = ", ".join(
        f"{k} {'met' if v['holds'] else 'failed'}" for k, v in (h | p).items()
    )
    lines += [
        "",
        (
            f"Numerical rules — {decisions}. The spread fell from {h['H2']['registered']:.5f} to "
            f"{h['H2']['tuned']:.5f} nats/token. The H3 midpoint using full precision was {h['H3']['threshold']:.7f}."
        ),
    ]
    counts = stats["coverage"]["totals"]
    media = c["readme"]
    timing = [
        "|Commit|UTC|Definitions added|First relevant run|Start UTC|",
        "|---|---|---:|---|---|",
    ]
    for row in c["timeline"]:
        rev, rid = row["commit"], row["first"]
        timing.append(
            f"|[{rev}]({REPO}/commit/{rev})|{row['utc'][:19]}|{row['added']}|"
            f"[{rid}](../../results/{rid}/train.json)|{row['started'][:19]}|"
        )
    timing += [
        "",
        (
            f"The explorer agrees with the full training and test records for all {c['status']['evaluated']} "
            f"evaluated runs. The registered archive includes {counts['test_arrays']} test arrays, "
            f"{counts['latency_endpoints']} timing endpoints and {c['dev']} development records. "
            f"Test scoring finished before development scoring in {c['test_before_dev']} of these. "
            f"Development records already completed before the tuning amendment — {', '.join(c['before_amendment']) or 'none'}. "
            f"The README retains all {media['images']} original image placements and "
            f"{media['examples']} opening, reference and sample paragraphs."
        ),
    ]
    return {"estimates": lines, "chronology": timing}


def rebuild():
    """Recompute statistics, then render with model and accelerator imports blocked."""
    os.environ.update(
        HH_RESULTS="results",
        CUDA_VISIBLE_DEVICES="-1",
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    for script in (
        "verify_archive_statistics",
        "verify_archive_methods",
        "archive_sensitivity",
    ):
        subprocess.run([sys.executable, f"scripts/{script}.py"], check=True)
    for module in (
        "torch",
        "pynvml",
        "hyperhyperllm.model",
        "hyperhyperllm.networks",
        "hyperhyperllm.train",
        "hyperhyperllm.runtime",
        "hyperhyperllm.evaluate",
    ):
        sys.modules[module] = None
    from hyperhyperllm.report import report

    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="also recompute score analysis and render publications",
    )
    if parser.parse_args().rebuild:
        rebuild()
    record = coverage()
    review = Path("reports/reviews/archive-review.md")
    text = review.read_text("utf-8")
    for key, lines in tables(record).items():
        start, end = f"<!-- {key}:start -->", f"<!-- {key}:end -->"
        before, rest = text.split(start)
        _, after = rest.split(end)
        text = "\n".join([before + start, "", *lines, "", end + after])
    review.write_text(text, encoding="utf-8", newline="\n")
    (RESULTS / "archive-coverage.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(record)
