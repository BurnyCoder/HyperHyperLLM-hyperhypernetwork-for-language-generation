"""Verify TinyStories split commitments using the pinned data and existing tokenizer.

Run from the root as described in reports/reviews/archive-data.md. This independent
check has no project imports, model calls, tokenizer fitting or network access.
"""
import argparse
import hashlib
import heapq
import io
import json
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

RESULTS = Path("results")


def check(condition, message):
    """Keep checks active also under python -O."""
    if not condition:
        raise ValueError(message)


def read(path):
    """Read public JSON only, never serialized Python objects."""
    return json.loads(path.read_text(encoding="utf-8"))


def digest(blob):
    """Commit to bytes, independently of platform line endings."""
    return hashlib.sha256(blob).hexdigest()


def normalized(text):
    return " ".join(text.casefold().split())


def select(paths, size, seen, counts):
    """Reconstruct this archive under its recorded exact-only exclusion pattern."""
    def eligible():
        # https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetFile.html
        for path in paths:
            with pq.ParquetFile(path) as shard:
                for batch in shard.iter_batches(columns=["text"], batch_size=8192):
                    for text in batch.column(0).to_pylist():
                        counts["rows"] += 1
                        if len(text.split()) < 32:
                            counts["too_short"] += 1
                            continue
                        yield digest(normalized(text).encode()), text

    chosen = []
    for key, text in heapq.nsmallest(2 * size, eligible()):
        if key in seen:
            counts["story_exact"] += 1
            continue
        chosen.append((key, text))
        seen.add(key)
        if len(chosen) == size:
            return chosen
    raise ValueError("Insufficient unique records")


def near_pairs(heldout, train):
    """Count five-word Jaccard matches at 0.8, excluding within-train pairs.

    Query every shingle against rare items of the indexed stories. At least
    floor(n/5)+1 items would have to be absent to miss an indexed set of size n,
    which bounds Jaccard strictly below 4/5. Verify candidates by set arithmetic.
    """
    def grams(text):
        words = normalized(text).split()
        return {" ".join(words[j:j + 5]) for j in range(len(words) - 4)}

    sets = list(map(grams, heldout))
    frequency = Counter(word for group in sets for word in group)
    postings = defaultdict(list)

    def matches(group):
        candidates = {i for item in group for i in postings.get(item, ())}
        return sum(5 * len(group & sets[i]) >= 4 * len(group | sets[i]) for i in candidates)

    internal = 0
    for i, group in enumerate(sets):
        internal += matches(group)
        for item in sorted(group, key=frequency.get)[:len(group) // 5 + 1]:
            postings[item].append(i)
    return {"within_heldout": internal, "train_vs_heldout": sum(matches(grams(t)) for t in train)}


def tokenize(tokenizer, records):
    """Rebuild the registered token windows with the archived BPE vocabulary.

    https://huggingface.co/docs/tokenizers/main/en/api/tokenizer
    """
    rows = np.zeros((len(records), 128), dtype="<u2")
    rows[:, 0] = 1
    visible = []
    for indexes in batched(range(len(records)), 256):
        batch = [records[i][1] for i in indexes]
        for i, encoded in zip(indexes, tokenizer.encode_batch(batch, add_special_tokens=False), strict=True):
            ids = (encoded.ids + [2])[:127]
            rows[i, 1:len(ids) + 1] = ids
        visible.extend(tokenizer.decode_batch(rows[list(indexes)].tolist(), skip_special_tokens=True))
    return rows, visible


def commitment(records, rows):
    """Compare the complete NPY payload including the header, plus ordered IDs."""
    stream = io.BytesIO()
    np.save(stream, rows, allow_pickle=False)
    ids = "".join(key + "\n" for key, _ in records)
    return {"stories": len(records), "story_ids_sha256": digest(ids.encode()),
            "sha256": digest(stream.getvalue()), "targets": int(np.count_nonzero(rows[:, 32:]))}


def spans(rows, width):
    """Yield exact aligned byte strings, excluding special tokens and row crossings."""
    for i, row in enumerate(rows):
        tokens = row[row >= 3].tobytes()
        for start in range(0, len(tokens) - 2 * width + 1, 2):
            yield i, tokens[start:start + 2 * width]


def shared_spans(train, test, width):
    """Find test stories sharing at least one full span with any training window."""
    index = defaultdict(set)
    for i, span in spans(test, width):
        index[span].add(i)
    matched = set()
    for _, span in spans(train, width):
        if span in index:
            matched.update(index.pop(span))
    return matched


def sensitivity(split, rows, exclude):
    """Post hoc analysis applying the registered paired ratios to unflagged stories."""
    keep = np.array([i not in exclude for i in range(len(rows))])
    counts = np.count_nonzero(rows[keep, 32:], axis=1)

    def losses(run):
        path = (RESULTS / run / "E09.0.npz" if split == "test"
                else RESULTS / f"audit/v3_npz/{run}.npz")
        with np.load(path, allow_pickle=False) as archive:
            check(np.array_equal(archive["count"][keep], counts), str(path))
            return archive["loss"][keep]

    differences = np.array([losses(a) - losses(b) for a, b in [("01", "04"), ("05", "08"), ("09", "12")]])
    # Identical denominators for all six runs let us average paired sums first.
    average = differences.mean(axis=0)
    rng = np.random.Generator(np.random.PCG64(20261217))
    draws = []
    for _ in range(100):
        idx = rng.integers(len(counts), size=(100, len(counts)))
        draws.extend(average[idx].sum(axis=1) / counts[idx].sum(axis=1))
    return {"excluded_union": len(exclude), "retained": len(counts), "targets": int(counts.sum()),
            "two_minus_one_nll": float(average.sum() / counts.sum()),
            "seed_differences": (differences.sum(axis=1) / counts.sum()).tolist(),
            "story_interval_95": np.percentile(draws, [2.5, 97.5]).tolist()}


def verify_records(manifest, rows, tokenizer):
    """Match the actual target count at each position in all score archives."""
    counts = {key: np.count_nonzero(batch[:, 32:], axis=1) for key, batch in rows.items()}
    # Token swaps require common support within each adjacent pair.
    counts["swap"] = counts["test"].reshape(-1, 2).min(axis=1).repeat(2)
    stats = Counter()
    for path in RESULTS.rglob("*.npz"):
        split = {"v3_npz": "fresh", "dev": "dev"}.get(path.parent.name, "test")
        if path.name.startswith("E18."):
            split = "swap"
        with np.load(path, allow_pickle=False) as archive:
            check(np.array_equal(archive["count"], counts[split]), str(path))
        stats[f"{split}_arrays"] += 1

    identity = digest(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    prompts = [(tokenizer.decode(r[:32].tolist()), tokenizer.decode(r[32:].tolist())) for r in rows["dev"][:3]]
    for path in RESULTS.glob("*/train.json"):
        train = read(path)
        check(train["manifest"] == identity, str(path))
        if train["supervised_tokens"] is not None:
            check(train["supervised_tokens"] == counts["train"].sum(), str(path))
            stats["language_runs"] += 1
        stats["train_records"] += 1
        evaluation = read(path.with_name("eval.json"))
        dev_path = path.with_name("dev.json")
        for split, record in [("test", evaluation["lineage"]), ("dev", read(dev_path) if dev_path.exists() else None)]:
            if record is None:
                continue
            expected = manifest["splits"][split]
            check(record["windows"] == expected["sha256"], str(path))
            check(record["stories" if split == "test" else "stories_sha256"] == expected["story_ids_sha256"], str(path))
            check(record["model"] == train["sha256"], str(path))
            stats[f"{split}_records"] += 1
        check(evaluation["lineage"]["manifest"] == identity, str(path))
        check(evaluation["lineage"]["tokenizer"] == manifest["tokenizer"]["sha256"], str(path))
        for record in (train, evaluation):
            for j, example in enumerate(record["examples"]):
                check((example["prompt"], example["reference"]) == prompts[j % 3], str(path))
                stats["example_pairs"] += 1
    return stats


def verify(shards, vocabulary):
    """Reconstruct the original splits first. Use fresh rows only as a later check."""
    data = read(RESULTS / "data.json")
    fresh = read(RESULTS / "audit/fresh_test_manifest.json")
    check(data["revision"] == fresh["source_revision"], "source revision")
    for name, sha in data["source_sha256"].items():
        with (shards / name).open("rb") as f:
            check(hashlib.file_digest(f, "sha256").hexdigest() == sha, name)
    check(digest(vocabulary.read_bytes()) == data["tokenizer"]["sha256"], "vocabulary")
    tokenizer = Tokenizer.from_file(str(vocabulary))
    tokenizer.encode_special_tokens = True
    check(tokenizer.get_vocab_size() == 1024, "vocabulary size")

    summary = {"revision": data["revision"], "shards": len(data["source_sha256"]),
               "tokenizer_sha256": data["tokenizer"]["sha256"], "source_counts": {}}
    def select_split(split, n, seen):
        counts = Counter()
        paths = [shards / name for name in data["source_sha256"] if name.startswith(split)]
        records = select(paths, n, seen, counts)
        check(counts == data["source_counts"][split] | data["excluded"][split], split)
        summary["source_counts"][split] = counts
        return records

    heldout = select_split("validation", 512 + 2048 + 2048, set())
    records = {"dev": heldout[:512], "test": heldout[512:2560], "fresh": heldout[2560:],
               "train": select_split("train", 65536, {key for key, _ in heldout[:2560]})}
    rows, visible, summary["splits"] = {}, {}, {}
    for split, chosen in records.items():
        rows[split], visible[split] = tokenize(tokenizer, chosen)
        actual = commitment(chosen, rows[split])
        expected = fresh if split == "fresh" else data["splits"][split]
        check(actual.items() <= expected.items(), split)
        summary["splits"][split] = actual
    summary["verified_records"] = verify_records(data, rows, tokenizer)
    all_text = [text for chosen in records.values() for _, text in chosen]
    decoded = [text for chosen in visible.values() for text in chosen]
    for label, texts in (("story", all_text), ("window", decoded)):
        summary[f"{label}_exact_duplicates"] = len(texts) - len(set(map(normalized, texts)))
        summary[f"{label}_near_pairs"] = near_pairs(texts[:len(heldout)], texts[len(heldout):])

    # Exploratory exact-substring diagnostics. Width equals the context length.
    train_prefixes = {k: {r[:32+k].tobytes() for r in rows["train"] if r[31+k] != 0}
                      for k in (0, 1, 8)}
    for split in ("test", "fresh"):
        matching = {k: {i for i, r in enumerate(rows[split]) if r[:32+k].tobytes() in prefixes}
                    for k, prefixes in train_prefixes.items()}
        spans32 = shared_spans(rows["train"], rows[split], 32)
        summary["splits"][split].update(
            prefixes_seen_in_train=len(matching[0]),
            same_prefix_and_first_target=len(matching[1]),
            same_prefix_and_first_eight_targets=len(matching[8]),
            stories_with_32_token_train_span=len(spans32),
            post_hoc_exclusion=sensitivity(split, rows[split], matching[0] | spans32),
        )
    return summary


def refresh_table(result):
    """Keep the text and numerical findings in sync without touching raw files."""
    lines = [
        ("|Held-out panel|Stories|Prefix|+1 target|+8 targets|32-token span|Excluded|Retained|"
         "Two minus one, nats/token [95% story interval]|"),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, label in (("test", "Original"), ("fresh", "Follow-up")):
        row = result["splits"][split]
        stats = row["post_hoc_exclusion"]
        low, high = stats["story_interval_95"]
        lines.append(
            f"|{label}|{row['stories']:,}|{row['prefixes_seen_in_train']}|{row['same_prefix_and_first_target']}|"
            f"{row['same_prefix_and_first_eight_targets']}|{row['stories_with_32_token_train_span']}|"
            f"{stats['excluded_union']}|{stats['retained']:,}|{stats['two_minus_one_nll']:+.5f} "
            f"[{low:+.5f}, {high:+.5f}]|"
        )
    review = Path("reports/reviews/archive-data.md")
    start, end = "<!-- archive-data:start -->", "<!-- archive-data:end -->"
    before, rest = review.read_text(encoding="utf-8").split(start)
    _, after = rest.split(end)
    body = "\n".join([before + start, "", *lines, "", end + after])
    review.write_text(body, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path, help="directory containing the five original Parquet files")
    parser.add_argument("tokenizer", type=Path, help="archived tokenizer.json")
    args = parser.parse_args()
    result = verify(args.shards, args.tokenizer)
    output = RESULTS / "archive-data.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    refresh_table(read(output))
    print(f"Verified the pinned data and archived records. See {output}.")
