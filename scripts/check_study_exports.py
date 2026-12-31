"""Reconcile local checkpoints with manifests, timing traces and development examples on CPU."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

from hyperhyperllm.study import HOME, RESULTS

REVISION = "12dbfe20ad64065572e48d2376dd5e788c4e3424"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(f"Evidence mismatch: {label}")


def compare(a, b):
    """Compare named values, including changes smaller than a typical allclose tolerance.

    https://huggingface.co/docs/safetensors/index#usage
    """
    changed = {}
    with safe_open(a, framework="numpy") as left, safe_open(b, framework="numpy") as right:
        require(sorted(left.keys()) == sorted(right.keys()), b)
        for key in sorted(left.keys()):
            x, y = left.get_tensor(key), right.get_tensor(key)
            require(x.shape == y.shape and x.dtype == y.dtype, (b, key))
            if not np.array_equal(x, y):
                require(np.isfinite(x).all() and np.isfinite(y).all(), (b, key))
                changed[key] = {"changed": int(np.count_nonzero(x != y)), "size": x.size,
                                    "max_abs": float(np.max(np.abs(x.astype(float) - y)))}
    return changed


def group_key(config):
    """Only scheduling, run ID and peak rate may vary within a comparison."""
    ignore = {"id", "lr", "tuning", "extension", "check", "profile"}
    return tuple(sorted((k, v) for k, v in config.items() if k not in ignore))


def blob(content):
    """Git object ID for non-LFS files. https://git-scm.com/book/en/v2/Git-Internals-Git-Objects"""
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content, usedforsecurity=False).hexdigest()


def hub_manifest():
    """Compare published LFS metadata without downloading or executing any model."""
    from huggingface_hub import HfApi
    info = HfApi().model_info("BurnyCoder/HyperHyperLLM", revision=REVISION, files_metadata=True)
    require(info.sha == REVISION and not info.private, "Hub revision")
    return {f.rfilename: f.lfs.sha256 if f.lfs else f.blob_id
            for f in info.siblings if f.rfilename.startswith("runs/")}


def check_records():
    """Check all measured runs. No deserialization of optimizer states or use of accelerators."""
    data = read(RESULTS / "data.json")
    source = HOME / "data"
    require(digest(source / "tokenizer.json") == data["tokenizer"]["sha256"], "tokenizer")
    require(digest(source / "dev.npy") == data["splits"]["dev"]["sha256"], "dev")
    tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    dev = np.load(source / "dev.npy")[:3]
    panel = [(tok.decode(row[:32].tolist()), tok.decode(row[32:].tolist())) for row in dev]
    saved = {p.parent.name: read(p) for p in RESULTS.glob("*/train.json") if p.parent.name != "audit"}
    design = {r["id"]: r for r in read(Path("design.json"))["runs"]}
    files = hub_manifest()
    counts = {"runs": len(saved), "hub_files": len(files), "examples": 0, "training_examples": 0}
    groups = {}
    for rid, tr in sorted(saved.items()):
        cfg = design[rid]
        prefix = f"runs/{rid}/"
        # Windows releases used CRLF when writing the run settings.
        config = (json.dumps(cfg, indent=2) + "\n").replace("\n", "\r\n").encode()
        require(cfg == tr["config"] and files.pop(prefix+"run.json") == blob(config), (rid, "configuration"))
        require(files.pop(prefix+"tokenizer.json") == blob((source / "tokenizer.json").read_bytes()), rid)
        for parent in cfg.get("parents", []):
            ref = saved[parent]
            expected = ref["sha256"] if "source_step" not in cfg else ref["checkpoints"]
            require(tr["parents"][parent] == expected, (rid, parent))
        require(files.pop(prefix+"model.safetensors") == tr["sha256"] == tr["checkpoints"][str(tr["updates"])], rid)
        for step, sha in tr["checkpoints"].items():
            key = prefix + f"step-{step}.safetensors"
            if key in files:
                require(files.pop(key) == sha, (rid, step))
        if cfg["mode"] != "staged":
            groups.setdefault(group_key(cfg), []).append(rid)
        ev = read(RESULTS / rid / "eval.json")
        examples = ev["examples"]
        require(len(examples) == len(panel) * len(cfg.get("parents", [rid])), rid)
        for j, item in enumerate(examples):
            require((item["prompt"], item["reference"]) == panel[j % len(panel)], (rid, j))
            require(item["target_index"] == j // len(panel), (rid, j))
        require(math.isclose(ev["eos_rate"], sum(x["eos"] for x in examples)/len(examples)), rid)
        counts["examples"] += len(examples)
        for j, item in enumerate(tr["examples"]):
            require(item.items() <= examples[j].items(), (rid, "training example", j))
            counts["training_examples"] += 1

    # Identify the original rate by its registered ID, independent of the order of directory traversal.
    require(not files, list(files))
    comparisons, verified, differences_by_pair = [], {}, {}
    for ids in groups.values():
        if len(ids) < 2:
            continue
        base = next(i for i in ids if design[i]["lr"] == .001 and "check" not in design[i])
        for rid in sorted(set(ids) - {base}):
            a, b = saved[base], saved[rid]
            different = a["checkpoints"]["0"] != b["checkpoints"]["0"]
            differences = {}
            if different:
                pair = (a["checkpoints"]["0"], b["checkpoints"]["0"])
                for sha, i in zip(pair, (base, rid), strict=True):
                    if sha not in verified:
                        path = HOME / "checkpoints" / i / "step-0.safetensors"
                        require(digest(path) == sha, (i, "initial weights"))
                        verified[sha] = i
                if pair not in differences_by_pair:
                    paths = [HOME / "checkpoints" / verified[s] / "step-0.safetensors" for s in pair]
                    differences_by_pair[pair] = compare(*paths)
                differences = differences_by_pair[pair]
            metrics = ("dev_loss", "dev_accuracy")
            equal = all(a["history"][0][k] == b["history"][0][k] for k in metrics)
            comparisons.append({"base": base, "run": rid, "file_differs": different,
                                    "step_zero_dev_equal": equal, "tensors": differences})
    return {"counts": counts, "revision": REVISION, "checked_start_files": verified, "comparisons": comparisons}


if __name__ == "__main__":
    record = check_records()
    (RESULTS / "independent-exports.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(record["counts"])
