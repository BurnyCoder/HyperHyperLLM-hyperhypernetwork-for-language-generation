# Independent review of HyperHyperLLM

29 December 2026 · Retrospective review of the [archived study](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/tree/a1b1cda757e948b98cf76bc72df4ba66d92f02ae) · [Scope and analysis decisions](archive-protocol.md)

**Recommendation. Retain the narrow negative result. Major revisions would be required for a causal or general architecture claim.** On the tested short-story continuations, the implemented two-generator prompt model predicted the next token less accurately by log loss than its one-generator comparator. The ordering survives a fresh panel of stories, removal of stories with substantial training overlap and the subsequent learning-rate searches. These checks use the same fitted models or training seeds. They do not measure replication across new training pipelines.

I found no scoring or architecture defect requiring retraining of the primary comparison. The most serious threats concern how far to generalize the result, knowledge of test outcomes before later design decisions, and the evidence for identical initializations. No model was loaded or run in this review. All calculations, tests and rendering used CPU. Earlier review verdicts were excluded as evidence. Historical follow-up measurements are identified separately.

## Evidence and decision rules

The [protocol](../preregistration.md) asks whether adding a generator lowers token-weighted negative log-likelihood (NLL). Sum each model's losses and divide by valid tokens, then give paired seeds equal weight. Positive differences favor the comparator. The first row is the sole primary depth test. Unless a comparator is named, subtract one generator from two. The schedule mean equally weights prompt, static and token conditioning. The last row uses the same primary fits on other TinyStories validation stories.

<!-- estimates:start -->

|Comparison|Δ nats/token|95% paired story interval|95% paired seed t-interval|
|---|---:|---:|---:|
|Prompt|+0.04551|[+0.04350, +0.04753]|[+0.02347, +0.06755]|
|Prompt vs direct|+0.14186|[+0.13925, +0.14452]|[+0.08262, +0.20109]|
|Prompt vs matched|+0.17521|[+0.17245, +0.17796]|[+0.15771, +0.19270]|
|Static|+0.06703|[+0.06504, +0.06907]|[+0.04244, +0.09163]|
|Token|+0.04050|[+0.03826, +0.04280]|[+0.01976, +0.06124]|
|Dense|+0.01863|[+0.01622, +0.02096]|[-0.02053, +0.05779]|
|Mean across schedules|+0.05101|[+0.04941, +0.05261]|[+0.03476, +0.06727]|
|Initial · Tuned prompt|+0.08521|[+0.08280, +0.08761]|[+0.06867, +0.10174]|
|Initial · Tuned prompt vs direct|+0.10754|[+0.10490, +0.11014]|[+0.07079, +0.14429]|
|Initial · Tuned prompt vs matched|+0.10219|[+0.09952, +0.10487]|[+0.07451, +0.12986]|
|Initial · direct minus matched|-0.00535|[-0.00773, -0.00296]|[-0.05079, +0.04009]|
|Extended · Tuned prompt|+0.08521|[+0.08280, +0.08761]|[+0.06867, +0.10174]|
|Extended · Tuned prompt vs direct|+0.10581|[+0.10318, +0.10835]|[+0.08654, +0.12508]|
|Extended · Tuned prompt vs matched|+0.10219|[+0.09952, +0.10487]|[+0.07451, +0.12986]|
|Extended · direct minus matched|-0.00362|[-0.00595, -0.00129]|[-0.03948, +0.03224]|
|Follow-up stories · prompt|+0.04484|[+0.04262, +0.04702]|[+0.02255, +0.06714]|

|Reconstruction target|Relative perplexity change|95% paired story interval|
|---|---:|---:|
|02|+14.08%|[+13.80%, +14.35%]|
|06|+433.59%|[+427.32%, +439.82%]|
|10|+168.52%|[+166.54%, +170.51%]|

Numerical rules — H1 met, H2 met, H3 met, P1 met, P2 met, P3 met. The spread fell from 0.17521 to 0.10754 nats/token. The H3 midpoint using full precision was 2.6742426.

<!-- estimates:end -->

[Reconstructed statistics](../../results/archive-statistics.json) · [Independent score verifier](../../scripts/verify_archive_statistics.py) · [Additional contrasts and development resampling](../../results/archive-sensitivity.json) · [Resampling code](../../scripts/archive_sensitivity.py)

- **Uncertainty.** The [paired bootstrap](https://aclanthology.org/W04-3250/) draws stories with replacement, using common indices across seeds and models and recomputing the token denominator. It conditions on the fitted models and selected rates. The paired t-interval across seeds instead fixes the stories and assumes independent approximately normal seed differences. Neither covers both sources of uncertainty. Under independent equiprobable signs, all three differences in either direction occur with probability 2/8 = 0.25. This [exploratory sign test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) assesses direction across seeds. It neither tests the registered mean nor establishes equivalence. The dense seed interval includes zero. Secondary intervals are unadjusted and descriptive. See [Bouthillier et al.](https://arxiv.org/abs/2103.03098).
- **Preservation.** Transform the paired NLL difference with $\exp(\Delta)-1$ on every draw. Each original target's lower bound exceeds the registered 5% tolerance, contradicting preservation. [The later refit](../../results/audit/v4b_staged_e2e.json) meets the rule using the saved upper bounds, but changes rates and seeds at both stages. Its story arrays are unavailable. It shows a feasible fit on known targets and cannot identify why it succeeded. Neither result evaluates unseen weights.
- **Initialization.** In the [assignment crossover](../amendment-initialization.md), the designated inner assignment lowered loss on every target. The outer assignment lowered the mean but **raised** loss for target C. The [per-target estimates](../../results/archive-statistics.json) rule out a uniform benefit in those fits. Rotating multiple blocks together, shared random draws and a small set of targets limit causal attribution.
- **Tuning.** [H1–H3](../amendment-tuning.md) describe selected rates, the range of four test means and gap closure against an untuned dense reference. The overall range shrank while the main depth gap grew. The rounded H3 cutoff of 2.6743 gives the same decision as the computed midpoint. Gap closure alone cannot show that optimization caused most of the dense advantage. Both repeat checks matched their reference NLLs. [P1–P3](../amendment-tuning-extension.md) are met under the specified conditional search. Only direct reached the highest primary rung. The initial grid equalizes the rate search across primary arms, the extension allocates additional fits adaptively, and neither establishes a continuous optimum. The token schedule received no equivalent search. See [Dodge et al.](https://arxiv.org/abs/1909.03004).
- **Sensitivity.** The [development resamples](../../results/archive-sensitivity.json) split almost evenly between the top two direct settings in the expanded grid. On the initial grid, direct had a lower mean than matched while losing on two seeds. Both direct-minus-matched seed intervals span zero. Reusing the available fits conditions on which cells were trained. These frequencies quantify sensitivity to development stories alone and give no basis for changing the original selection.

## Timing, completeness and possible selection bias

<!-- chronology:start -->

|Commit|UTC|Definitions added|First relevant run|Start UTC|
|---|---|---:|---|---|
|[907f5a6](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/commit/907f5a6)|2026-12-17T01:09:31|76|[01](../../results/01/train.json)|2026-12-17T01:29:50|
|[7114276](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/commit/7114276)|2026-12-17T01:57:52|8|[74](../../results/74/train.json)|2026-12-17T01:59:30|
|[3d9392e](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/commit/3d9392e)|2026-12-17T16:28:03|0|[82](../../results/82/train.json)|2026-12-17T16:31:29|
|[eb21bdb](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/commit/eb21bdb)|2026-12-17T16:28:04|65|[82](../../results/82/train.json)|2026-12-17T16:31:29|
|[61fedc8](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/commit/61fedc8)|2026-12-17T19:00:04|24|[147](../../results/147/train.json)|2026-12-17T19:02:28|

The explorer agrees with the full training and test records for all 164 evaluated runs. The registered archive includes 284 test arrays, 16 timing endpoints and 98 development records. Test scoring finished before development scoring in 98 of these. Development records already completed before the tuning amendment — 01. The README retains all 17 original image placements and 21 opening, reference and sample paragraphs.

<!-- chronology:end -->

The [coverage check](../../results/archive-coverage.json) compares successive designs, frozen result paths and publication payloads. The rows above give the original registration, initialization amendment, tuning text, tuning definitions and extension, in order. All prior run definitions survived. The [reconstruction result](../../results/18/eval.json) preceded the initialization amendment. The [development record](../../results/01/dev.json) predates the tuning text. The original grid reused prior test outcomes, and [the new grid was motivated by test sensitivity](../amendment-tuning.md). Git and run clocks establish recorded sequence only. They cannot establish who saw which values or prove a sealed holdout.

I recovered the selections from development records alone, including tie handling, edge cases and the conditional second rung. Test loss is absent from that numerical selection rule. Knowledge of earlier results could still influence which families and grids to study. Treat the amendments as separate, adaptive analyses under [test reuse](https://arxiv.org/abs/1506.02629). The [follow-up panel](../../results/audit/fresh_test_manifest.json) helps assess this risk within the same corpus. It provides no cross-domain test. The [ledger](../runs.md) distinguishes skipped cells from failures. [03](../../results/03/failure.json) and [98](../../results/98/failure.json) each recorded an error and both have final scores. A missing off-ledger attempt cannot be detected from this archive.

## Adversarial checks

1. **Leakage and shortcuts.** The [data reconstruction](archive-data.md) reproduces the pinned splits and target counts using the archived tokenizer. It detects shared prefixes and internal passages despite passing the full-story and full-window checks. Excluding their union on both panels leaves the ordering intact. That filter was chosen after seeing overlap. Shorter phrases and template dependence could still narrow the story intervals. The [shift and mask review](archive-methods.md) finds no future target supplied for a scored prediction. Earlier, unscored prompt logits would be unsafe for an all-position loss.
2. **Fairness and ablations.** The [run matrix](../../design.json) includes a direct decoder, a matched direct start, one generator, a training bigram, initial checkpoints, alternative schedules and dense projections. They address different comparisons. Decoder and training-data matching leave optimized size, conditioning pathways and compute unequal. The [ablation ledger](../experiments/experiments.md) varies losses, width, target count and assignments. Target count also changes variance normalization and code-table size. A single larger fit cannot establish scaling. Greedy samples illustrate behavior and cannot measure coherence.
3. **Measurement integrity.** The [methods review](archive-methods.md) traces the attention mask, generated parameters, calibration, gradients, optimizer, normalized reconstruction objective, KL direction, noise and timing to code and reference implementations. The [initial file digests](../../results/archive-methods.json) disagree in some repeated groups despite agreeing recorded diagnostics. Recover the original files and compare tensor values before claiming exact matching. If a substantial discrepancy is confirmed, retrain affected comparisons from a single verified start per pair. There is no current evidence justifying a blanket rerun.
4. **Endpoint substitution.** Conditioning swaps exchange generator inputs while holding decoder inputs fixed. For per-token swaps the valid mask is the intersection within each donor pair. The [reference and intervention](../progress.md#token-conditioning-swaps) must share that denominator, and uncertainty must resample pairs. An increase in pair loss establishes dependence under this manipulation. It cannot establish semantic reasoning or a benefit for each individual story. Fixed noise directions and a repeated timing trace limit generality.
5. **Manipulation and reporting.** I found no evidence in the checked paths of fabricated improvements, scoring a model against its own generated targets, picking a rate by test NLL, dropping a failed endpoint to reverse a verdict, or replacing the negative result with the best exploratory run. Intent and unlogged choices are unobservable. Public files lack logits, per-token provenance and individual loss-to-story identifiers. Checksums cannot exclude consistent upstream fabrication or equal-length row permutations. The [follow-up analysis](../../scripts/archive_sensitivity.py) distinguishes array-based recomputation from checks of saved aggregates. Unavailable per-story bounds, hardware readings and historical execution claims remain conditional on those records.

## Corrections and reproducibility

The [analysis path](../../src/hyperhyperllm/analysis.py) now verifies development score files and their provenance before selection. [Mutation tests](../../tests/test_archive_selection.py) exercise corrupt inputs. The [explorer](../../docs/app.js) distinguishes initial development values from training observations, reports swap uncertainty by pair and shows the repeat in its execution position. The [paper](../paper.pdf), [README](../../README.md), [experiment log](../experiments/experiments.md) and [card generator](../../src/hyperhyperllm/release.py) now state the limits of matching and tuning. The [literature](../literature-review.md), [related implementations](../state-of-the-art-review.md) and [methods](../standardized-methods-review.md) give primary sources. The inventory counts files, not individually certified statements. Historical reports remain historical.

From a full Git checkout with the [locked environment](../../docs/guide.md), run `uv run --no-sync python scripts/archive_review.py` to check chronology, records and retention and regenerate these tables. Append `--rebuild` in a dedicated checkout to recompute the statistical and methods records and regenerate the site data, figures, README, reports and PDF. This writes publication files. It reuses the saved overlap analysis. To reconstruct that analysis first, supply the pinned source shards and tokenizer to the [data command](archive-data.md#reproduce-the-checks). None of these commands requires model execution. The original score archive is the boundary of this reproduction.

**Most informative next experiment.** Freeze a new analysis before seeing further scores. Specify a meaningful minimum difference and choose independent training seeds for adequate precision at that scale. Separate initialization from data order, preserve per-tensor initial digests, match compute in a separate comparison, tune under equal budgets, then open a fresh test set once. For reconstruction, cross seed sharing with learning rate independently at each stage and include held-out target networks. These are proposed experiments. No training was started.
