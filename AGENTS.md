# Working with the HyperHyperLLM archive

The [preregistration](reports/preregistration.md), [dated amendments](reports/runs.md) and [run definitions](design.json) distinguish the original comparison from later questions. Preserve the recorded attempts and decisions. Label any new analysis by when it was proposed and what results were already visible.

Use the [reproduction guide](docs/guide.md) for the locked environment. The [archive review](reports/reviews/archive-review.md) describes the scope of the model-free checks and the evidence missing from the release. A new training or inference study is separate from verifying this archive.

Edit [the README template](templates/README.md.in) and [report generators](src/hyperhyperllm/report.py) for publication changes. In a separate full clone, `uv run --no-sync python scripts/archive_review.py --rebuild` regenerates the analysis and publication files from saved scores. Check the [reconstructed statistics](results/archive-statistics.json), [overlap analysis](reports/reviews/archive-data.md), [method limitations](reports/reviews/archive-methods.md) and [coverage record](results/archive-coverage.json) before interpreting the results. Keep story uncertainty, seed uncertainty and exploratory controls separate.
