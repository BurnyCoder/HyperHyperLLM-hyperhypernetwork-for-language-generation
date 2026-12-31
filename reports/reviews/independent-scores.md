# Independent reconstruction of saved scores

This retrospective check started after the published results were visible. It reads [run definitions](../../design.json), [data commitments](../../results/data.json) and [primary records](../../results/01/eval.json). It imports no model or study code. From the project root run `uv run --no-sync python scripts/check_study_scores.py` to recreate [the calculations](../../results/independent-scores.json) and this report with the [independent script](../../scripts/check_study_scores.py).

## What the saved scores establish

Recalculated 284 test and 98 development score files across 164 completed runs. The SHA-256 commitments, token totals, token accuracy, negative log likelihood (NLL) and available perplexities agree with the corresponding records. The script checks the declared input and checkpoint identities, not the physical origin of each row. It also reconstructs medians and 95th percentiles for 16 sets of latency traces and the fraction of saved development examples marked as ending with the end token. Timing traces cannot establish current throughput or isolate hardware interference.

NLL equals the sum of negative log probabilities divided by the total scored tokens. [Perplexity](https://huggingface.co/docs/transformers/en/perplexity) is its exponential. For runs with multiple reconstruction targets, exponentiating their mean NLL gives the geometric mean of their perplexities. The score files contain no logits, so they cannot establish the prediction at each position or reproduce the full probability distributions.

## Paired contrasts

Positive NLL differences favor the comparator. The first row is the sole primary contrast in the [original protocol](../preregistration.md). The last two groups use the same test stories after the [tuning](../amendment-tuning.md) and [extension](../amendment-tuning-extension.md) decisions. They add no independent test sample.

|Analysis|Two generators minus comparator|Nats per token|Story 95% interval|Seed 95% interval|
|---|---|---:|---:|---:|
|Original|Prompt|+0.045508|[+0.043504, +0.047529]|[+0.023469, +0.067547]|
|Original|Static|+0.067032|[+0.065035, +0.069075]|[+0.042439, +0.091625]|
|Original|Token|+0.040500|[+0.038255, +0.042803]|[+0.019765, +0.061236]|
|Original|Dense|+0.018629|[+0.016221, +0.020959]|[-0.020534, +0.057792]|
|Original|Prompt vs direct|+0.141857|[+0.139250, +0.144518]|[+0.082623, +0.201091]|
|Original|Prompt vs matched|+0.175207|[+0.172446, +0.177963]|[+0.157715, +0.192699]|
|Original|Mean across schedules|+0.051013|[+0.049415, +0.052614]|[+0.034762, +0.067265]|
|Tuning|Tuned prompt|+0.085206|[+0.082796, +0.087614]|[+0.068668, +0.101743]|
|Tuning|Tuned prompt vs direct|+0.107539|[+0.104898, +0.110143]|[+0.070786, +0.144291]|
|Tuning|Tuned prompt vs matched|+0.102185|[+0.099518, +0.104875]|[+0.074514, +0.129856]|
|Extension|Tuned prompt|+0.085206|[+0.082796, +0.087614]|[+0.068668, +0.101743]|
|Extension|Tuned prompt vs direct|+0.105809|[+0.103176, +0.108348]|[+0.086536, +0.125082]|
|Extension|Tuned prompt vs matched|+0.102185|[+0.099518, +0.104875]|[+0.074514, +0.129856]|

The original prompt comparison contradicts lower NLL with two generators for these fitted models. For each matched seed the contrast divides summed story loss differences by all valid tokens. The [paired bootstrap](https://aclanthology.org/W04-3250/) uses 10,000 draws from [NumPy PCG64](https://numpy.org/doc/stable/reference/random/bit_generators/pcg64.html) with seed 20261217. The script counts how often each story appears in a draw and weights both numerator and denominator by those counts. It averages seeds equally and takes [percentile bounds](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html). These intervals describe story sampling conditional on fixed fits, assuming independent story units.

[Student t intervals](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm) use the paired seed differences and hold the test set fixed. Only the tuning amendments specified this interval in advance. With so few seeds, independence and approximate normality cannot be checked reliably. Neither interval captures both sources of uncertainty or corrects for selection or multiplicity.

The [published analysis](../../results/analysis.json) agrees on 30 original interventions and 22 swaps across the extended grid. The groups overlap. Swaps resample adjacent donor pairs, and the token swap compares only positions available in both stories (195,926 tokens versus 196,252 ordinarily). Where the mask is shorter, the retained aligned reference sums cannot be derived from the longer sums alone.

## Reconstruction and assignment

Each target must have an upper bound no higher than 5% for preservation. The paired statistic is exp(generated NLL − original NLL) − 1, applied within each draw. The registered preservation prediction is **contradicted**.

|Direct run|Relative perplexity change|Story 95% interval|
|---|---:|---:|
|[02](../../results/02/eval.json)|+14.08%|[+13.80%, +14.35%]|
|[06](../../results/06/eval.json)|+433.59%|[+427.32%, +439.82%]|
|[10](../../results/10/eval.json)|+168.52%|[+166.54%, +170.51%]|

The [initialization amendment](../amendment-initialization.md) compares each designated assignment with the mean of the other assignments for that target. The outer rotation changes the assignments jointly. Its average benefit does not transfer to every target.

|Assignment|Target A|Target B|Target C|Mean NLL change|Mean story 95% interval|
|---|---:|---:|---:|---:|---:|
|inner|-0.04645|-0.04923|-0.04925|-0.04831|[-0.04896, -0.04765]|
|outer|-0.10147|-0.42397|+0.30338|-0.07402|[-0.07856, -0.06947]|

Across 330 staged reference differences in the [evaluator](../../src/hyperhyperllm/evaluate.py), the largest absolute difference from summing per-story files was 3.76e-08 nats per token at `32-E06.0/29-E05.0`. The [run 45](../../results/45/eval.json) main comparison uses shortened inner training. Its early outer evaluation uses the original full-duration inner targets. KL divergence and prediction agreement require data beyond story loss totals.

## Development selection

The grid search takes the lowest mean development NLL across seeds, breaking ties within 0.0001 nats toward the smaller rate. Both grids reproduce the selections, [Spearman correlations](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html), repeat decisions, extension stopping decisions and hypothesis outcomes. A repeat matching the recorded test NLL alone does not demonstrate bitwise reproducibility.

|Grid|Primary cells|Development/test rank correlation|Predictions that met their criteria|
|---|---:|---:|---|
|Initial|60|0.998222|H1, H2, H3|
|Extended|72|0.998392|P1, P2, P3|

The [H3 criterion](../amendment-tuning.md#predictions-and-falsification) prints 2.6743. The unrounded midpoint of 2.916922349 and 2.431562945 is 2.674242647, which rounds to **2.6742**. The tuned direct NLL of 2.363710 satisfies both. This checks a numerical threshold and cannot establish how much of the difference optimization caused.

## Separate exploratory records

The extra 58 raw score files for [additional seeds](../../results/audit/v1_npz), [dense models](../../results/audit/v2_npz) and [another story panel](../../results/audit/v3_npz) contain loss and count only. Their NLLs and the paired story intervals reconstructed in the [calculation file](../../results/independent-scores.json) agree with the corresponding records. No per-story accuracy, complete checkpoint identity or independent ordering proof follows from those arrays. The dense swap summaries without raw swap scores cannot be re-bootstrapped.

For the [additional direct versus matched fits](../../results/audit/v1_direct_matched.json), [SciPy’s two-sided paired difference tests](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html) give the following corrections beyond 1e-10 absolute difference. Treat these p-values as exploratory.

|Rate|Seed group|Recorded p|Recomputed p|
|---:|---|---:|---:|
|0.001|fresh_5seeds|0.036903183253|0.036903181227|
|0.001|all_8seeds|0.005980738032|0.005980737178|
|0.032|fresh_5seeds|0.300854587875|0.300854585035|
|0.032|all_8seeds|0.035571832401|0.035571829651|

The later [staged grid](../../results/audit/v4_staged_lr.json) and [follow-up](../../results/audit/v4b_staged_e2e.json) allow arithmetic checks of 27 target-level perplexity changes and preservation decisions against recorded upper bounds. Their per-story scores are absent. The intervals therefore remain unverified and these experiments cannot revise the original verdict.
