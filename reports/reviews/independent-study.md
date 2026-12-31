# Independent scientific review of HyperHyperLLM

This retrospective review started with the [published source](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/tree/4e48791be820559e1e063ed136440e267db11d2c), the frozen protocol, dated changes and original measurements. All published outcomes were visible. Earlier reviews supplied no verdicts for these checks. We used CPU only.

## What survived the checks

The [original prompt comparison](../preregistration.md#question-and-predictions) gave **+0.045508 nats per target token** for two generators minus one (95% paired story interval +0.043504 to +0.047529). The extra generator increased loss for these fitted models. The design also changes optimization, the conditioning path, parameter count and compute. It cannot isolate the effect of depth or establish a general ranking of architectures.

- [Scores and intervals](independent-scores.md) cover 284 test, 98 development and 58 additional score files. The registered decisions stand. See the corrections to the printed midpoint and exploratory p-values in that report.
- [Input and selection checks](independent-inputs.md) separate shared training passages, post hoc exclusions, data reuse and selection by development loss.
- [Architecture and training](independent-architecture.md) cover 164 training records and 15,420 logged rates. The checks found no architecture defect requiring retraining. Exact optimizer trajectories are unavailable.

## Sensitivity checks

The main two-minus-one loss difference was +0.04551 nats per token. The 95% story interval [+0.04350, +0.04753] holds the fits fixed. The paired seed t-interval [+0.02347, +0.06755] assumes independent, normally distributed seed effects. With 3 positive differences in 3 seeds, an exact two-sided sign test gives p = 0.25 under independent equiprobable signs. It tests direction across seeds. The registered decision concerns mean loss over stories. [Exact binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)

No test story or complete test window duplicated a training item. Of 2,048 test stories, 79 shared their full opening with training and 102 shared a 32-token passage. Excluding the 111 stories in either group left a two-minus-one loss difference of +0.04506 nats per token (95% paired story interval +0.04297 to +0.04716). [Exclusions](../../results/independent-prompt-overlap.json) · [Procedure](../../scripts/check_prompt_overlap.py)

With the fitted models and expanded grid fixed, resampling development stories selected 0.032 for the direct model in 51.08% of 10,000 draws and 0.016 in 48.92%. The direct model had the lowest mean loss on the initial tuned grid but beat the matched start on only 1 of 3 seeds. Its paired seed interval for direct minus matched included zero (-0.0508 to +0.0401). [Rate sensitivity](../../results/independent-rate-sensitivity.json) · [Procedure](../../scripts/check_rate_sensitivity.py)

## What matched at initialization

Within the same architecture and seed, 35 of 88 comparisons with the original rate had different initial tensor values. This affected 7 of 17 groups. The largest absolute difference was 4.47e-08. The initial development loss and accuracy matched in 88 comparisons. The effect on later training is unknown.

The [comparison](../../scripts/check_study_exports.py) groups non-staged fits by model configuration and seed, ignoring rate and scheduling fields. Each extra fit is compared with its original-rate fit. Repeated comparisons can share the same starting file. For differing digests we verified one local file per distinct SHA-256 value (14 files) and compared [named tensors](https://huggingface.co/docs/safetensors/index) element by element. The [full record](../../results/independent-exports.json) lists pairs and digests. These intermediate tensors are not all public.

|Original fit|Other fits with differences|Tensor|Maximum absolute change|
|---|---|---|---:|
|[03](../../results/03/train.json)|85, 97, 109, 121, 149|direct|4.4703484e-08|
|[04](../../results/04/train.json)|83, 95, 107, 119, 147|root.codes|1.4901161e-08|
|[07](../../results/07/train.json)|89, 101, 113, 125, 152|direct|2.9802322e-08|
|[08](../../results/08/train.json)|87, 99, 111, 123, 150|root.codes|7.4505806e-09|
|[11](../../results/11/train.json)|93, 105, 117, 129, 155|direct|2.9802322e-08|
|[12](../../results/12/train.json)|91, 103, 115, 127, 153|root.codes|1.4901161e-08|
|[53](../../results/53/train.json)|131, 133, 135, 137, 156|root.codes|1.4901161e-08|

### A separate question about matching across architectures

Across architectures at the original rate, 6 of 6 comparisons gave identical initial decoder weights and next-token scores on the first development story in CPU float32. This checks the matched initialization on one example. It cannot establish identical behavior on other devices or after training.

The original development losses differed slightly across matched architectures. We [specified the check before replay](initialization-protocol.md) and loaded only the relevant step-zero checkpoints. [Fresh CPU results](../../results/independent-initial-predictions.json) compare scores before softmax, also called logits. The original measurements used a [different numerical path](../../src/hyperhyperllm/model.py#L258-L271). The replay does not identify the source of the historical differences.

|Two generators|Control|Weights compared|Logits compared|Largest weight difference|Largest logit difference|Changed top predictions|
|---|---|---:|---:|---:|---:|---:|
|01|04|229,696|98,304|0|0|0/96|
|01|03|229,696|98,304|0|0|0/96|
|05|08|229,696|98,304|0|0|0/96|
|05|07|229,696|98,304|0|0|0/96|
|09|12|229,696|98,304|0|0|0/96|
|09|11|229,696|98,304|0|0|0/96|

## Publication and evidence limits

The [pinned Hub release](https://huggingface.co/BurnyCoder/HyperHyperLLM/tree/12dbfe20ad64065572e48d2376dd5e788c4e3424/runs) contained 517 files for 164 trained models. We compared [Hub file identifiers](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api) with the recorded weight digests, serialized configurations and tokenizer. This checks the manifest without downloading every remote weight. We checked the prompts, target indices and references of 591 evaluation examples against the original development panel and matched 328 final training examples to their evaluation records. This does not independently regenerate the trained completions.

The later staged refit is exploratory. Its reported interval bounds meet the preservation rule, but the per-story scores needed to reproduce those intervals are missing. Releasing the paired scores, checkpoint identities and evaluation settings would make that check possible. Changing both seeds and learning rates prevents attribution to either factor alone.

The [supplementary checks](../../scripts/check_supplements.py) found 10 additional two-sided p-values differing by more than 1e-10 (maximum absolute change 3.31e-09). The [recalculated values and limitations](../../results/independent-supplements.json) cover the additional seed comparisons, weight decay, noise, latency and repeat fit. The early training panel lacks individual seed values. Raw timings for the cache comparison and per-story scores for the weight decay ablation are also missing.

Rebuild from the [reproduction guide](../../docs/guide.md#independent-cpu-checks). The distinction between repeatable calculations and missing evidence follows the [NeurIPS reproducibility checklist](https://neurips.cc/public/guides/PaperChecklist).
