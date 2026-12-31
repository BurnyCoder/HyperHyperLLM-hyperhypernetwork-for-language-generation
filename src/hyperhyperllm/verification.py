"""Publish the scope and limits of the independent checks from their saved records."""
from math import comb

from .study import RESULTS, read


def sensitivity():
    """Keep story resampling, seed signs and selection frequency separate."""
    overlap = read(RESULTS / "independent-prompt-overlap.json")
    rates = read(RESULTS / "independent-rate-sensitivity.json")
    primary = read(RESULTS / "independent-scores.json")["analysis"]["comparisons"][0]
    fitted = primary["values"]
    positive = sum(x > 0 for x in fitted)
    if not all(fitted):
        raise ValueError("A zero difference needs explicit handling in the sign test")
    # Exact two-sided binomial tail under independent fair signs.
    n = len(fitted)
    tail = sum(comb(n, k) for k in range(min(positive, n-positive) + 1))
    sign_p = min(1., 2 * tail / 2**n)
    seed = primary["seed_interval"]
    retained = overlap["retained"]
    low, high = retained["paired_story_ci95"]
    grid, freq = rates["initial_grid"], rates["expanded_direct"]
    left, right = grid["seed_interval_95"]
    return {
        "seed": (
            f"The main two-minus-one loss difference was {primary['delta']:+.5f} nats per token. "
            f"The 95% story interval [{primary['low']:+.5f}, {primary['high']:+.5f}] holds the fits fixed. "
            f"The paired seed t-interval [{seed['low']:+.5f}, {seed['high']:+.5f}] assumes independent, "
            "normally distributed seed effects. With "
            f"{positive} positive differences in {n} seeds, an exact two-sided sign test gives p = {sign_p:.2f} "
            "under independent equiprobable signs. It tests direction across seeds. The registered "
            "decision concerns mean loss over stories."
        ),
        "overlap": (
            f"No test story or complete test window duplicated a training item. Of {overlap['test_stories']:,} "
            f"test stories, {overlap['matching_prompt_including_bos']} shared their full opening with training "
            f"and {overlap['matching_ordinary_span']} shared a {overlap['span_tokens']}-token passage. "
            f"Excluding the {overlap['excluded_union']} stories in either group left a two-minus-one "
            f"loss difference of {retained['mean_nll_difference']:+.5f} nats per token "
            f"(95% paired story interval {low:+.5f} to {high:+.5f})."
        ),
        "selection": (
            "With the fitted models and expanded grid fixed, resampling development stories selected "
            f"0.032 for the direct model in {freq['0.032']['fraction']:.2%} of {rates['draws']:,} draws and "
            f"0.016 in {freq['0.016']['fraction']:.2%}. The direct model had the lowest mean loss on the initial "
            f"tuned grid but beat the matched start on only {grid['direct_wins']} of "
            f"{len(grid['direct_minus_matched'])} seeds. Its paired seed interval for direct minus matched "
            f"included zero ({left:+.4f} to {right:+.4f})."
        ),
    }


def findings():
    """Keep archived checks out of unrelated reproduction directories."""
    exports = read(RESULTS / "independent-exports.json")
    replay = read(RESULTS / "independent-initial-predictions.json")
    if not exports or not replay:
        return {}
    rows = exports["comparisons"]
    changed = [r for r in rows if r["tensors"]]
    largest = max((x["max_abs"] for r in changed for x in r["tensors"].values()), default=0.)
    checks = replay["checks"]
    outside = sum(row[field]["outside_tolerance"] for row in checks for field in ("weights", "logits"))
    exact = sum(all(row[k]["unequal"] == 0 for k in ("weights", "logits")) for row in checks)
    if outside:
        raise ValueError("A matched start failed the CPU tolerance. Review before publishing.")
    return {
        "starts": (
            f"Within the same architecture and seed, {len(changed)} of {len(rows)} comparisons with "
            f"the original rate had different initial tensor values. This affected "
            f"{len({r['base'] for r in changed})} of {len({r['base'] for r in rows})} groups. "
            f"The largest absolute difference was {largest:.3g}. The initial development loss and "
            f"accuracy matched in {sum(r['step_zero_dev_equal'] for r in rows)} comparisons. "
            "The effect on later training is unknown."
        ),
        "replay": (
            f"Across architectures at the original rate, {exact} of {len(checks)} comparisons "
            "gave identical initial decoder weights and next-token scores on the first development "
            "story in CPU float32. This checks the matched initialization on one example. "
            "It cannot establish identical behavior on other devices or after training."
        ),
    }


def review():
    """Generate the evidence index and numerical tables from the primary checks."""
    exports = read(RESULTS / "independent-exports.json")
    comparisons = exports["comparisons"]
    pred = read(RESULTS / "independent-initial-predictions.json")
    training = read(RESULTS / "independent-training.json")
    scores = read(RESULTS / "independent-scores.json")
    extra = read(RESULTS / "independent-supplements.json")
    corrections = extra["differences_above_1e-10"]
    if any(not c["field"].endswith("/p_two_sided") for c in corrections):
        raise ValueError("Review supplementary discrepancies before publishing")
    max_error = max((abs(c["recorded"] - c["recomputed"]) for c in corrections), default=0.)
    main = scores["analysis"]["comparisons"][0]
    counts = exports["counts"]
    text = {**sensitivity(), **findings()}
    lines = [
        "# Independent scientific review of HyperHyperLLM", "",
        ("This retrospective review started with the [published source](https://github.com/BurnyCoder/"
        "HyperHyperLLM-hyperhypernetwork-for-language-generation/tree/4e48791be820559e1e063ed136440e267db11d2c), "
        "the frozen protocol, dated changes and original measurements. All published outcomes were "
        "visible. Earlier reviews supplied no verdicts for these checks. We used CPU only."), "",
        "## What survived the checks", "",
        (f"The [original prompt comparison](../preregistration.md#question-and-predictions) gave "
        f"**{main['delta']:+.6f} nats per target token** for two generators minus one "
        f"(95% paired story interval {main['low']:+.6f} to {main['high']:+.6f}). "
        "The extra generator increased loss for these fitted models. The design also changes "
        "optimization, the conditioning path, parameter count and compute. It cannot isolate "
        "the effect of depth or establish a general ranking of architectures."), "",
        (f"- [Scores and intervals](independent-scores.md) cover {len(scores['metrics']['test'])} test, "
        f"{len(scores['metrics']['dev'])} development and {len(scores['exploratory']['files'])} "
        "additional score files. The registered decisions stand. See the corrections to the printed "
        "midpoint and exploratory p-values in that report."),
        ("- [Input and selection checks](independent-inputs.md) separate shared training passages, "
        "post hoc exclusions, data reuse and selection by development loss."),
        (f"- [Architecture and training](independent-architecture.md) cover {training['training_records']} "
        f"training records and {training['logged_learning_rates']:,} logged rates. The checks found "
        "no architecture defect requiring retraining. Exact optimizer trajectories are unavailable."), "",
        "## Sensitivity checks", "",
        text["seed"] + " [Exact binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)", "",
        text["overlap"] + " [Exclusions](../../results/independent-prompt-overlap.json) · "
        "[Procedure](../../scripts/check_prompt_overlap.py)", "",
        text["selection"] + " [Rate sensitivity](../../results/independent-rate-sensitivity.json) · "
        "[Procedure](../../scripts/check_rate_sensitivity.py)", "",
        "## What matched at initialization", "",
        text["starts"], "",
        ("The [comparison](../../scripts/check_study_exports.py) groups non-staged fits by model "
        "configuration and seed, ignoring rate and scheduling fields. Each extra fit is compared with "
        "its original-rate fit. Repeated comparisons can share the same starting file. For differing "
        f"digests we verified one local file per distinct SHA-256 value ({len(exports['checked_start_files'])} "
        "files) and compared [named tensors](https://huggingface.co/docs/safetensors/index) element by "
        "element. The [full record](../../results/independent-exports.json) lists pairs and digests. "
        "These intermediate tensors are not all public."), "",
        "|Original fit|Other fits with differences|Tensor|Maximum absolute change|",
        "|---|---|---|---:|",
    ]
    for base in sorted({r["base"] for r in comparisons if r["tensors"]}):
        subset = [r for r in comparisons if r["base"] == base and r["tensors"]]
        for key in sorted({k for r in subset for k in r["tensors"]}):
            ids = sorted((r["run"] for r in subset if key in r["tensors"]), key=int)
            maximum = max(r["tensors"][key]["max_abs"] for r in subset if key in r["tensors"])
            lines.append(f"|[{base}](../../results/{base}/train.json)|{', '.join(ids)}|{key}|{maximum:.8g}|")
    lines.extend([
        "", "### A separate question about matching across architectures", "", text["replay"], "",
        ("The original development losses differed slightly across matched architectures. We "
        "[specified the check before replay](initialization-protocol.md) and loaded only the "
        "relevant step-zero checkpoints. [Fresh CPU results](../../results/independent-initial-predictions.json) "
        "compare scores before softmax, also called logits. The original measurements used a "
        "[different numerical path](../../src/hyperhyperllm/model.py#L258-L271). The replay does "
        "not identify the source of the historical differences."), "",
        "|Two generators|Control|Weights compared|Logits compared|Largest weight difference|Largest logit difference|Changed top predictions|",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in pred["checks"]:
        w, z = row["weights"], row["logits"]
        lines.append(f"|{row['reference']}|{row['control']}|{w['total']:,}|{z['total']:,}|"
                     f"{w['max_abs']:.6g}|{z['max_abs']:.6g}|{row['top_changes']}/{row['targets']}|")
    lines.extend([
        "", "## Publication and evidence limits", "",
        (f"The [pinned Hub release](https://huggingface.co/BurnyCoder/HyperHyperLLM/tree/{exports['revision']}/runs) "
        f"contained {counts['hub_files']} files for {counts['runs']} trained models. We compared "
        "[Hub file identifiers](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api) "
        "with the recorded weight digests, serialized configurations and tokenizer. This checks "
        "the manifest without downloading every remote weight. We checked the prompts, target "
        f"indices and references of {counts['examples']} evaluation examples against the original "
        f"development panel and matched {counts['training_examples']} final training examples to their "
        "evaluation records. This does not independently regenerate the trained completions."), "",
        ("The later staged refit is exploratory. Its reported interval bounds meet the preservation "
        "rule, but the per-story scores needed to reproduce those intervals are missing. Releasing "
        "the paired scores, checkpoint identities and evaluation settings would make that check possible. "
        "Changing both seeds and learning rates prevents attribution to either factor alone."), "",
        (f"The [supplementary checks](../../scripts/check_supplements.py) found {len(corrections)} "
        f"additional two-sided p-values differing by more than 1e-10 (maximum absolute change "
        f"{max_error:.3g}). The [recalculated values and limitations](../../results/independent-supplements.json) "
        "cover the additional seed comparisons, weight decay, noise, latency and repeat fit. "
        "The early training panel lacks individual seed values. Raw timings for the cache comparison "
        "and per-story scores for the weight decay ablation are also missing."), "",
        ("Rebuild from the [reproduction guide](../../docs/guide.md#independent-cpu-checks). "
        "The distinction between repeatable calculations and missing evidence follows the "
        "[NeurIPS reproducibility checklist](https://neurips.cc/public/guides/PaperChecklist)."),
    ])
    return "\n".join(lines) + "\n"
