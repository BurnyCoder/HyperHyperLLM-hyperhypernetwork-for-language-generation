"""Reconcile current publications with the evidence without running a model."""

import json
import re
from pathlib import Path

import pymupdf

from hyperhyperllm.release import model_card
from hyperhyperllm.verification import findings, review


def test_review_and_publications_share_results():
    study = json.loads(Path("docs/study.json").read_bytes())
    readme = Path("README.md").read_text(encoding="utf-8")
    saved = Path("reports/reviews/independent-study.md").read_text(encoding="utf-8")
    assert saved == review()
    assert "independent-study.md" in readme
    with pymupdf.open("reports/paper.pdf") as pdf:
        paper = " ".join(" ".join(page.get_text() for page in pdf).split())
        scheduled = [r for r in study["runs"] if not r.get("large") and r["status"] != "not needed"]
        done = sum(r["status"] == "evaluated" for r in scheduled)
        assert paper.count(f"{done} of {len(scheduled)} scheduled runs evaluated") == len(pdf)
    for key, text in findings().items():
        assert study["archive"][key] == text
        assert text in readme and text in model_card(study) and text in saved and text in paper
    assert "archive-replay" in Path("docs/index.html").read_text(encoding="utf-8")


def test_ledger_and_samples_have_primary_sources():
    study = json.loads(Path("docs/study.json").read_bytes())
    card = model_card(study)
    for row in study["runs"]:
        rid = row["id"]
        if "eval" not in row:
            continue
        for stage in ("train", "eval"):
            record = Path("results", rid, stage + ".json")
            assert row[stage] == json.loads(record.read_bytes())
        report = Path("reports/experiments", rid, "experiment.md").read_text(encoding="utf-8")
        for label in row["eval"]["endpoints"]:
            assert label in report
        assert f"/runs/{rid})" in card
        assert f"continuation NLL {row['eval']['nll']}, accuracy {row['eval']['accuracy']}." in card
        assert f"results/{rid}/eval.json" in report
    markdown = Path("README.md").read_text(encoding="utf-8")
    for src in re.findall(r'!\[[^]]*\]\((docs/[^)]+)\)', markdown):
        assert Path(src).is_file()
