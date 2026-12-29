# TinyStories data provenance and overlap

This independent check uses the [original protocol](../preregistration.md#data-boundary), [source manifest](../../results/data.json), [follow-up manifest](../../results/audit/fresh_test_manifest.json) and archived scores. The [verifier](../../scripts/verify_archive_data.py) processes data on CPU with a fixed vocabulary. It imports no project code and performs no fitting or prediction.

## Result

The [reconstructed data](../../results/archive-data.json) match the ordered story and window commitments in every split. We found no normalized full-story or window duplicates and no near-duplicate pairs involving held-out data at the registered threshold. **Some training and test stories do share the entire conditioning prefix.** Shared fragments do not imply that the full target or its score leaked into training.

<!-- archive-data:start -->

|Held-out panel|Stories|Prefix|+1 target|+8 targets|32-token span|Excluded|Retained|Two minus one, nats/token [95% story interval]|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Original|2,048|79|69|14|102|111|1,937|+0.04506 [+0.04297, +0.04716]|
|Follow-up|2,048|63|51|6|76|87|1,961|+0.04481 [+0.04261, +0.04708]|

<!-- archive-data:end -->

The prefix column counts stories whose initial tokens, including the beginning marker, match a training window. The next columns require the same prefix followed by at least the indicated number of identical, scored tokens. The span column instead allows a matching sequence anywhere. Groups overlap. Exclusion takes their union once.

Loss remained higher with two generators for every seed in both panels after these exclusions. Thus the observed ordering does not depend on retaining the flagged stories. This does not resolve possible effects of shorter shared phrases or templates.

**Exploratory sensitivity check.** After observing overlap, we removed the flagged stories from each panel and repeated the [primary comparison](../preregistration.md#question-and-predictions). The [original](../../results/01/E09.0.npz) and [follow-up](../../results/audit/v3_npz/) comparisons pair runs 01/04, 05/08 and 09/12. Each seed contributes equally to the mean of token-weighted differences. A positive difference means higher loss with two generators.

The percentile intervals follow the registered bootstrap. Each panel uses 10,000 resamples of retained stories with replacement, sharing indices across models and seeds within a panel ([NumPy PCG64](https://numpy.org/doc/stable/reference/random/bit_generators/pcg64.html), seed 20261217). They condition on the fitted models and this choice of filter. They cannot account for new seeds or other choices of overlap threshold. The original, unfiltered estimates remain primary.

## What can be verified

The [source repository](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data) contains training and validation Parquet shards. Their SHA-256 digests agree with the [repository metadata](https://huggingface.co/api/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data) and downloaded bytes. The [released tokenizer](https://huggingface.co/BurnyCoder/HyperHyperLLM/blob/61b64452403a5d676c936ba339f614b74ebb86c4/runs/01/tokenizer.json) also matches the committed hash.

The verifier sorts eligible stories by the digest of the case-folded text with whitespace collapsed. It applies the recorded exact exclusions and rebuilds the token windows from the original text. The development, original test and later test panels come from successive segments of the official validation split. The later panel plays no role in selecting training records. The verifier checks the complete ordered story digests and serialized arrays, including their NumPy headers, against the manifests.

The [loader](../../src/hyperhyperllm/data.py) fits byte-pair encoding only on selected training texts, after checking for overlap with held-out stories. The split construction therefore uses held-out text for exclusion. The verifier uses the released vocabulary as a fixed input. It cannot certify which texts the original process actually used to fit it.

## What constitutes overlap

Exact matches use the normalized full story and the decoded visible window separately. For near duplicates we form sets of contiguous five-word sequences and compute Jaccard similarity, the size of their intersection divided by the size of their union. The registered threshold is 0.8. Each indexed set of size *n* needs at least ⌈0.8*n*⌉ shared items to qualify. Therefore any qualifying pair must share at least one of its ⌊*n*/5⌋ + 1 rarest items. We query all items of the other story, then check candidates exactly. This uses a different search order from the loader's [prefix filter](https://doi.org/10.1145/1367497.1367516). Near-pair checks cover all pairs involving a held-out story, including the later test panel. They exclude training versus training.

The extra substring check is exploratory. It counts test stories with an exact span of 32 ordinary token IDs anywhere inside a training window, excluding special tokens. The span length matches the experiment's context length. We also check the actual conditioning prefixes, which include the beginning marker. [Lee et al., §4](https://aclanthology.org/2022.acl-long.577.pdf) distinguish exact substrings from near-duplicate documents and use a different length threshold. These counts describe the inputs only. They cannot establish that a model memorized a story.

## Limits of the evidence

The source is [synthetic English](https://huggingface.co/datasets/roneneldan/TinyStories/blob/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/README.md). [Eldan and Li](https://arxiv.org/pdf/2305.07759#page=17) distinguish verbatim duplication from reuse of abstract templates. Similar plots, paraphrases and shared generation prompts can survive these checks. Story resampling cannot estimate uncertainty across entirely different story generators or domains.

The [tuning amendment](../amendment-tuning.md) followed earlier comparisons on the original test set. Even if learning rates follow the specified development rule exactly, the search design was informed by prior results. Treat the extra test panel as evidence from different stories in the same source. Disjoint texts alone cannot prove that the follow-up hypotheses were specified before researchers saw the data.

The [scoring harness](../../src/hyperhyperllm/evaluate.py) sums teacher-forced continuation scores over valid positions. The verifier matches the vector of target counts for each archive against the rebuilt windows, including the shared support of adjacent pairs for token swaps. It also checks training and evaluation example prompts and references against the development panel. The files do not bind each individual loss to a story ID. Swapping losses across equal-length rows could preserve these checks. Recalculation from saved scores cannot independently verify model outputs or the absence of all leakage.

## Reproduce the checks

Use the locked environment. Put the pinned Parquet shards from the source link above into one directory and supply the released tokenizer as a separate file. The command checks those bytes, reads the local score archives, writes the [aggregate data record](../../results/archive-data.json) and refreshes the table above.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
uv run --no-sync python scripts/verify_archive_data.py path/to/data path/to/tokenizer.json
```
