"""Reconstruct the archived sample and post hoc rate choices without running a model.

Run from the repository root with uv run --no-sync python scripts/check_study_inputs.py.
The source is the cached TinyStories revision. Neither stories nor tokens are published.
"""
import hashlib
import heapq
import json
import os
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from statistics import mean

import numpy as np
import pyarrow.parquet as pq
from dotenv import load_dotenv
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
HOME = Path(os.environ.get("HH_HOME", ROOT / ".private"))
SOURCE = Path(os.environ.get("TINYSTORIES_DIR", HOME.parent / "shared" / "TinyStories"))
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "independent-inputs.json"
REPORT = ROOT / "reports" / "reviews" / "independent-inputs.md"
N = {"train": 65536, "dev": 512, "test": 2048}  # Original protocol, Data boundary.


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(ok, context):
    """Keep these checks active even when Python runs under -O."""
    if not ok:
        raise ValueError(f"Evidence mismatch: {context}")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized(text):
    return " ".join(text.casefold().split())


def reconstruct(manifest, split, size, seen, counts):
    """Check if hash ordering and exact deduplication alone reproduce membership.

    Stream original data with https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetFile.html
    and then check the shingle criterion independently on every accepted record.
    """
    def candidates():
        for name, digest in manifest["source_sha256"].items():
            if not name.startswith(split + "-"):
                continue
            path = SOURCE / manifest["revision"] / "data" / name
            check(file_hash(path) == digest, name)
            print(f"Reading {name}", flush=True)
            with pq.ParquetFile(path) as table:
                for batch in table.iter_batches(columns=["text"], batch_size=4096):
                    for text in batch.column(0).to_pylist():
                        counts["rows"] += 1
                        folded = normalized(text or "")
                        if folded.count(" ") < 31:
                            counts["too_short"] += 1
                            continue
                        yield hashlib.sha256(folded.encode()).hexdigest(), text

    chosen = {}
    for key, text in heapq.nsmallest(2 * size, candidates()):
        if key in seen:
            counts["heldout_repeat_rows"] += 1
        elif key in chosen:
            counts["within_split_repeat_rows"] += 1
        else:
            chosen[key] = text
        if len(chosen) == size:
            break
    check(len(chosen) == size, split)
    return chosen


def refit(texts):
    """Independently fit the registered byte BPE using only selected training stories.

    See https://huggingface.co/docs/tokenizers/en/training_from_memory
    """
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=1024, show_progress=False,
                                  special_tokens=["<pad>", "<bos>", "<eos>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer=trainer, length=len(texts))
    tok.encode_special_tokens = True
    check(json.loads(tok.to_str()) == read(HOME / "data" / "tokenizer.json"), "BPE refit")
    return tok


def windows(name, manifest, selected, tok):
    """Reconstruct every padded row, compare story order and collect decoded windows."""
    data = HOME / "data"
    ids, array = data / f"{name}.sha256", data / f"{name}.npy"
    record = manifest["splits"][name]
    check(file_hash(ids) == record["story_ids_sha256"], ids)
    check(ids.read_text().splitlines() == list(selected), f"{name} ordered story identities")
    check(file_hash(array) == record["sha256"], array)
    rows = np.load(array, allow_pickle=False)
    check(rows.shape == (N[name], 128) and rows.dtype == "<u2", array)
    check(int(np.count_nonzero(rows[:, 32:])) == record["targets"], f"{name} targets")
    recovered = []
    for block in batched(selected.values(), 512):
        batch = tok.encode_batch(list(block), add_special_tokens=False)
        expected = np.zeros((len(batch), 128), dtype="<u2")
        for i, encoding in enumerate(batch):
            ids = [1, *encoding.ids, 2][:128]
            expected[i, :len(ids)] = ids
        start = len(recovered)
        check(np.array_equal(rows[start:start + len(batch)], expected), f"{name} rows at {start}")
        recovered.extend(tok.decode_batch(expected.tolist(), skip_special_tokens=True))
    return rows, recovered


def jaccard(texts):
    """Count all shared five-word shingles, independently of the project's prefix filter.

    A pair with positive similarity shares a posting. Counting each posting once per
    distinct shingle gives the intersection size. Index only development and test.
    """
    index = defaultdict(list)
    lengths, seen = [], set()
    pairs = Counter()
    for split in ("dev", "test", "train"):
        for text in texts[split]:
            folded = normalized(text)
            check(folded not in seen, "normalized duplicate")
            seen.add(folded)
            words = folded.split()
            grams = {" ".join(words[i:i + 5]) for i in range(len(words) - 4)}
            check(bool(grams), "empty shingle set")
            overlaps = Counter(j for gram in grams for j in index.get(gram, ()))
            for j, overlap in overlaps.items():
                union = len(grams) + lengths[j] - overlap
                if 5 * overlap >= 4 * union:
                    pairs["train_heldout" if split == "train" else "heldout_heldout"] += 1
            if split != "train":
                for gram in grams:
                    index[gram].append(len(lengths))
                lengths.append(len(grams))
    return {"unique": len(seen), "train_heldout": pairs["train_heldout"],
            "heldout_heldout": pairs["heldout_heldout"]}


def spans(rows, width):
    """An exact substring diagnostic. Ignore BOS, EOS and PAD. Never cross stories."""
    def pieces(row):
        sequence = row[row > 2].tobytes()
        for i in range(0, len(sequence) - 2 * width + 1, 2):
            yield sequence[i:i + 2 * width]

    # Build the smaller (held-out) side of the join, then look up only exact hits.
    wanted = {s for split in ("test", "dev") for row in rows[split] for s in pieces(row)}
    hits = {s for row in rows["train"] for s in pieces(row) if s in wanted}
    matches = {name: np.array([any(s in hits for s in pieces(row)) for row in rows[name]])
               for name in ("test", "dev")}
    # Post hoc sensitivity, applying the identical filter to the six primary fits.
    keep = ~matches["test"]
    counts = np.count_nonzero(rows["test"][:, 32:], axis=1)

    def nll(i):
        path = RESULTS / i / "E09.0.npz"
        check(file_hash(path) == read(path.parent / "eval.json")["scores"][path.name], path)
        with np.load(path, allow_pickle=False) as scores:
            check(np.array_equal(scores["count"], counts), f"{i} test targets")
            return float(scores["loss"][keep].sum() / counts[keep].sum())

    effects = [nll(a) - nll(b) for a, b in [("01", "04"), ("05", "08"), ("09", "12")]]
    return {"test": int(matches["test"].sum()), "dev": int(matches["dev"].sum()),
            "retained": int(keep.sum()), "targets": int(counts[keep].sum()),
            "seed_nll_differences": effects, "mean_nll_difference": mean(effects)}


def corpus():
    """Use the published manifest as the commitment and raw shards as the evidence."""
    manifest = read(RESULTS / "data.json")
    check(manifest == read(HOME / "data" / "manifest.json"), "local data manifest")
    check(file_hash(HOME / "data" / "tokenizer.json") == manifest["tokenizer"]["sha256"], "BPE")
    counts = {"validation": Counter(), "train": Counter()}
    heldout = reconstruct(manifest, "validation", N["dev"] + N["test"], {}, counts["validation"])
    train = reconstruct(manifest, "train", N["train"], heldout, counts["train"])
    for split, metadata in manifest["source_counts"].items():
        check(all(counts[split][k] == v for k, v in metadata.items()), split)
    texts = {"train": train, "dev": dict(list(heldout.items())[:N["dev"]]),
             "test": dict(list(heldout.items())[N["dev"]:])}
    print("Refitting byte BPE and verifying windows", flush=True)
    tok = refit(train.values())
    rows, visible = {}, {}
    for name in N:
        rows[name], visible[name] = windows(name, manifest, texts[name], tok)
    print("Counting shared substrings and shingle intersections", flush=True)
    return {"revision": manifest["revision"], "shards": len(manifest["source_sha256"]),
            "sources": counts, "tokenizer_sha256": manifest["tokenizer"]["sha256"],
            "splits": manifest["splits"], "full": jaccard({k: t.values() for k, t in texts.items()}),
            "windows": jaccard(visible), "shared_spans": {str(n): spans(rows, n) for n in (32, 50)}}


def git(*args):
    """This historical check needs the original Git commits, not just a ZIP."""
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def chronology(train, evaluations, dev):
    """Compare successive registrations, preserving the original and amended designs."""
    phases = [
        ("Original", "d5271c320504811fa0bfd25a97803909bf1cfe0d"),
        ("Initialization", "711427645b51cc9a51a5a146338968e42f2464da"),
        ("Tuning", "3d9392efaff4fdb0669051d42809297cfc617cac"),
        ("Extension", "61fedc8ae89206d216d6135019aba1eec3b089d2"),
    ]
    history, previous = {}, {}
    for phase, document in phases:
        matrix = "eb21bdb5da16e67c337839f071478e160c619069" if phase == "Tuning" else document
        design = json.loads(git("show", matrix + ":design.json"))
        configs = {r["id"]: r for r in design["runs"]}
        check(all(configs[i] == r for i, r in previous.items()), f"{phase} carryover")
        for i in train.keys() & configs.keys():
            check(configs[i] == train[i]["config"], f"{phase} {i} training configuration")
        new = (configs.keys() - previous.keys()) & train.keys()
        first = min(new, key=lambda i: train[i]["started"])
        def instant(commit):
            date = datetime.fromisoformat(git("show", "-s", "--format=%cI", commit))
            return date.astimezone(UTC).isoformat()
        registered = instant(document)
        history[phase] = {
            "document": document, "registered": registered, "matrix": matrix,
            "matrix_time": instant(matrix), "first_fit": first, "first_start": train[first]["started"],
            "fits": len(new), "prior_evaluations": sum(r["finished"] < registered for r in evaluations.values()),
            "prior_development_scores": sorted(i for i, r in dev.items() if r["finished"] < registered),
        }
        check(history[phase]["matrix_time"] < train[first]["started"], phase)
        previous = configs
    order = ["L01" if x == "L" else x for x in design["order"] + design["tuning"] + design["extension"]]
    check([i for i in order if i in train] == sorted(train, key=lambda i: train[i]["started"]), "order")
    check(design == read(ROOT / "design.json"), "final design")
    return history


def arm(r):
    if r["mode"] == "direct":
        return "matched direct" if r.get("matched") else "direct"
    family = "dense" if r.get("generator") == "dense" else r["mode"]
    return f"{family} × {r['levels']}"


def reselect(design, train, dev, manifest):
    """Reconstruct both grids using the development NPZ files and no test scores."""
    base = {f"{i:02}" for i in [*range(1, 13), 52, 53, 68, 69]}
    grid = {r["id"]: r for r in design["runs"] if r["id"] in base or r.get("tuning")}
    split = manifest["splits"]["dev"]
    counts = np.count_nonzero(np.load(HOME / "data" / "dev.npy", allow_pickle=False)[:, 32:], axis=1)
    losses, means, choices = {}, {}, {}
    for i, record in dev.items():
        check(record["windows"] == split["sha256"] and record["stories_sha256"] == split["story_ids_sha256"], i)
        check(record["model"] == train[i]["sha256"], f"{i} dev checkpoint")
        name = record["label"] + ".npz"
        path = RESULTS / i / "dev" / name
        check(file_hash(path) == record["scores"][name], path)
        with np.load(path, allow_pickle=False) as raw:
            check(np.array_equal(raw["count"], counts), f"{i} target counts")
            nll = float(raw["loss"].sum() / counts.sum())
        check(abs(nll - record["nll"]) < 1e-12, f"{i} development loss")
        # A non-improving candidate would require an infinite loss under the amendment.
        curve = [p["dev_loss"] for p in train[i]["history"] if "dev_loss" in p]
        check(len(curve) > 1 and curve[-1] < curve[0], f"{i} improvement")
        losses[i] = nll
    check(set(losses) == set(grid).intersection(train) | {"146"}, "dev coverage and repeat")
    for key in sorted({arm(r) for r in grid.values()}):
        table, offers = defaultdict(dict), defaultdict(list)
        for i, r in grid.items():
            if arm(r) == key:
                offers[r.get("extension", 0)].append(i)
        choices[key] = {}
        for rung in range(3):
            ids = offers[rung]
            use = rung < 2 or choices[key]["1"] == max(table)
            for i in ids:
                check((i in losses) == use, f"{i} rung {rung} eligibility")
                if use:
                    rate, seed = grid[i]["lr"], grid[i]["seed"]
                    check(seed not in table[rate], f"{key} duplicated rate/seed")
                    table[rate][seed] = losses[i]
            seeds = {0} if key.startswith(("dense", "static")) else {0, 1, 2}
            check(all(set(v) == seeds for v in table.values()), f"{key} seed coverage")
            values = {rate: mean(data.values()) for rate, data in table.items()}
            choices[key][str(rung)] = min(k for k, v in values.items() if v <= min(values.values()) + 1e-4)
        means[key] = values
    return {"selected": choices, "dev_nll": losses, "mean_nll": means,
            "not_triggered": sorted(grid.keys() - losses.keys())}


def protocol():
    """Check all run identities without loading weights or relying on publication code."""
    def records(kind):
        return {p.parent.name: read(p) for p in sorted(RESULTS.glob(f"*/{kind}.json")) if p.parent.name.isdigit()
                or p.parent.name == "L01"}

    train, ev, dev = records("train"), records("eval"), records("dev")
    manifest = read(RESULTS / "data.json")
    committed = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    test = manifest["splits"]["test"]
    check(train.keys() == ev.keys(), "paired train and evaluation records")
    for i, r in train.items():
        check(r["manifest"] == committed and ev[i]["lineage"] == {
            "manifest": committed, "model": r["sha256"], "tokenizer": manifest["tokenizer"]["sha256"],
            "windows": test["sha256"], "stories": test["story_ids_sha256"],
        }, f"{i} lineage")
    # Keep only budget aggregates. Stage seconds exclude process startup and failed attempts.
    ledgers = {}
    design = read(ROOT / "design.json")
    for phase, cap in [("tuning", 120), ("extension", 45)]:
        path = ROOT / "logs" / f"{phase}-budget.json"
        ledger = read(path) if path.exists() else read(OUTPUT)["ledgers"][phase]
        runs = set(design[phase]) & train.keys()
        development = set(dev) - set(design["extension"]) if phase == "tuning" else runs
        early = sorted(i for i in development if dev[i]["finished"] < ledger["started"])
        ledgers[phase] = {
            "started": ledger["started"], "seconds": ledger["seconds"], "cap_minutes": cap,
            "early_development": early, "early_seconds": sum(dev[i]["seconds"] for i in early),
            "completed_stage_seconds": round(sum(r[i]["seconds"] for i in sorted(runs) for r in (train, ev))
                + sum(dev[i]["seconds"] for i in sorted(development)), 3),
        }
    return {"completed": len(train), "chronology": chronology(train, ev, dev), "ledgers": ledgers,
            "selection": reselect(read(ROOT / "design.json"), train, dev, manifest),
            "failures": records("failure")}


def report(result):
    """Render the evidence record without new experiment-specific numeric literals."""
    data = result["corpus"]
    sources, selection = data["sources"]["train"], result["selection"]
    url = "https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation"
    lines = [
        "# Independent check of the data and study design",
        "",
        "This retrospective check uses the [original protocol](" + url + "/blob/"
        + result["chronology"]["Original"]["document"] + "/reports/preregistration.md), "
        "[registered configurations](../../design.json), [input commitments](../../results/data.json) "
        "and [per-run records](../../results/). The [verification script](../../scripts/check_study_inputs.py) "
        "does not import the study pipeline or execute any models. "
        "The [machine-readable record](../../results/independent-inputs.json) contains the underlying counts.",
        "",
        "## Source and split checks",
        "",
        (f"All {data['shards']} [TinyStories source shards](https://huggingface.co/datasets/roneneldan/TinyStories/tree/{data['revision']}/data) "
        "matched their SHA-256 commitments. We reapplied the minimum length rule and sorted candidates by "
        "the digest of case-folded text with whitespace normalized. The source splits are the dataset’s "
        "training and validation partitions. Both development and test stories came from validation."),
        "",
        (f"Before reaching the training quota, {sources['heldout_repeat_rows']:,} eligible training rows "
        "matched a selected validation story and "
        f"{sources['within_split_repeat_rows']:,} repeated an earlier selected training story. "
        "Those rows were excluded. These are counts in the scanned hash order up to the quota, "
        "not counts over the entire source. All retained identities matched the committed order."),
        "",
        ("We refitted [byte-level byte pair encoding](https://huggingface.co/docs/tokenizers/en/training_from_memory) "
        "from the retained training texts. The tokenizer configuration, vocabulary, merges and all "
        "reconstructed token windows matched the local files, whose hashes matched the commitments. "
        "The target counts include real end markers and exclude padding."),
        "",
        "| Split | Stories | Scored targets per pass |",
        "|---|---:|---:|",
    ]
    for name in N:
        split = data["splits"][name]
        lines.append(f"| {name} | {split['stories']:,} | {split['targets']:,} |")
    lines += [
        "", "## What the overlap checks establish", "",
        ("For full stories and decoded windows we checked exact normalized uniqueness across all splits. "
        "We independently indexed every distinct contiguous five-word sequence from the held-out texts. "
        "Words are whitespace-separated, with punctuation retained. We counted shared sequences and "
        "divided by the size of the union, the [Jaccard index](https://aclanthology.org/2022.acl-long.577.pdf#page=4). "
        "This checks all pairs involving development or test data at the registered threshold. "
        "Near matches within training alone were outside that rule."),
        "",
        "| Representation | Unique texts | Training to held-out pairs at ≥0.8 | Pairs within or across held-out splits at ≥0.8 |",
        "|---|---:|---:|---:|",
    ]
    for key in ("full", "windows"):
        counts = data[key]
        lines.append(f"| {key} | {counts['unique']:,} | {counts['train_heldout']} | {counts['heldout_heldout']} |")
    lines += [
        "",
        ("The following **post hoc** diagnostic counts held-out windows containing any exact span "
        "found in a selected training window. It excludes special tokens and never crosses a story boundary. "
        "The shorter length follows the prompt length. The longer follows "
        "[Lee et al., §4.1](https://aclanthology.org/2022.acl-long.577.pdf), with a different tokenizer "
        "and corpus. A match can involve the prompt and does not by itself demonstrate memorization. "
        "The checks cannot rule out shorter shared phrases or semantic overlap."),
        "",
        ("For each threshold we excluded every test story with a match and recomputed the "
         "[original comparison](../preregistration.md#question-and-predictions) as token-weighted "
         "loss with two generators minus loss with one, averaged equally across seeds. "
         "These descriptive estimates condition on the retained stories. The registered analysis stands."),
        "",
        "| Tokens in span | Dev matches | Test matches | Test stories retained | Retained targets | Difference (nats/target) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for width, n in data["shared_spans"].items():
        lines.append(f"| {width} | {n['dev']} | {n['test']} | {n['retained']:,} | "
                     f"{n['targets']:,} | {n['mean_nll_difference']:+.6f} |")
    lines += [
        "", "## Registration and test reuse", "",
        (f"The {result['completed']} completed configurations and recorded start order agree with the "
        "successive run matrices. The train and evaluation records carry the expected manifest, "
        "test and model identities. Metadata alone cannot prove which tensors each process consumed. "
        "Times below are Git committer and recorded process times in UTC, not independent evidence "
        "of publication or who saw results."),
        "",
        "| Phase | Document committed | First new fit started | New fits | Earlier test evaluations |",
        "|---|---|---|---:|---:|",
    ]
    for phase, event in result["chronology"].items():
        lines.append(f"| [{phase}]({url}/commit/{event['document']}) | {event['registered'][:19]} "
                     f"| [{event['first_start'][:19]}](../../results/{event['first_fit']}/train.json) "
                     f"| {event['fits']} | {event['prior_evaluations']} |")
    tuning = result["chronology"]["Tuning"]
    prior = ", ".join(f"[{i}](../../results/{i}/dev.json)" for i in tuning["prior_development_scores"])
    lines += [
        "",
        (f"The development score for {prior} predates the tuning document and its "
        f"[matrix commit]({url}/commit/{tuning['matrix']}). The later amendments followed inspection "
        "of earlier test outcomes. Choosing rates with development data cannot restore a fresh test set. "
        "Interpret those comparisons separately from the original question."),
        "", "## Learning-rate selection", "",
        (f"We verified the {len(selection['dev_nll'])} [development archives](../../results/) against their "
        "recorded file hashes, model identities, split metadata and per-story target counts. "
        "We divided total loss by total target count for each fit, averaged over seeds and chose "
        "the lowest rate within the [registered tie tolerance](../amendment-tuning.md#selection-rule-development-stories-only) "
        "of the minimum. Every included fit finished with lower monitored development loss than at initialization. "
        "The separate repeat check did not add a grid cell. The multiplier denotes generator depth."),
        "",
        "| Arm | First grid | After first extension | Final selection |",
        "|---|---:|---:|---:|",
    ]
    for key, rates in selection["selected"].items():
        lines.append(f"| {key} | {rates['0']} | {rates['1']} | {rates['2']} |")
    failed = ", ".join(f"[{i}](../../results/{i}/failure.json)" for i in result["failures"])
    lines += [
        "",
        (f"The [conditional extension rule](../amendment-tuning-extension.md) left "
        f"{', '.join(selection['not_triggered'])} untriggered. All required fits were present. "
        f"Recorded failed attempts ({failed}) preceded completed records. The timing table separates "
        "per-stage seconds for successful records, including any earlier development scores, from "
        "[driver](../../src/hyperhyperllm/release.py) process wall time, which includes startup and "
        "retries inside its accounting period. Neither measure is GPU utilization."),
        "",
        "| Phase | Successful stages (s) | Driver ledger (s) | Cap (min) | Development scoring before ledger (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for phase, ledger in result["ledgers"].items():
        lines.append(f"| {phase} | {ledger['completed_stage_seconds']:.3f} | {ledger['seconds']:.3f} "
                     f"| {ledger['cap_minutes']} | {ledger['early_seconds']:.3f} |")
    lines += [
        "", "## Reproduction", "",
        ("From the full Git history, run `uv run --no-sync python scripts/check_study_inputs.py` "
        "with the [prepared data](../../docs/guide.md) under `HH_HOME/data` and Parquet files under "
        "`TINYSTORIES_DIR/<revision>/data`. This refits the tokenizer on CPU. The private ledgers "
        "supply aggregate start times and seconds. When absent, the script reads their published "
        "aggregates, so an external reader can recompute the successful stage times but cannot "
        "independently reconstruct driver overhead from the public records."),
    ]
    return "\n".join(lines) + "\n"


def main():
    result = protocol()
    result["corpus"] = corpus()
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT.write_text(report(read(OUTPUT)), encoding="utf-8")


if __name__ == "__main__":
    main()
