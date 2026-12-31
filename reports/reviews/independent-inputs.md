# Independent check of the data and study design

This retrospective check uses the [original protocol](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/blob/d5271c320504811fa0bfd25a97803909bf1cfe0d/reports/preregistration.md), [registered configurations](../../design.json), [input commitments](../../results/data.json) and [per-run records](../../results/). The [verification script](../../scripts/check_study_inputs.py) does not import the study pipeline or execute any models. The [machine-readable record](../../results/independent-inputs.json) contains the underlying counts.

## Source and split checks

All 5 [TinyStories source shards](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data) matched their SHA-256 commitments. We reapplied the minimum length rule and sorted candidates by the digest of case-folded text with whitespace normalized. The source splits are the dataset’s training and validation partitions. Both development and test stories came from validation.

Before reaching the training quota, 221 eligible training rows matched a selected validation story and 11,763 repeated an earlier selected training story. Those rows were excluded. These are counts in the scanned hash order up to the quota, not counts over the entire source. All retained identities matched the committed order.

We refitted [byte-level byte pair encoding](https://huggingface.co/docs/tokenizers/en/training_from_memory) from the retained training texts. The tokenizer configuration, vocabulary, merges and all reconstructed token windows matched the local files, whose hashes matched the commitments. The target counts include real end markers and exclude padding.

| Split | Stories | Scored targets per pass |
|---|---:|---:|
| train | 65,536 | 6,283,883 |
| dev | 512 | 49,079 |
| test | 2,048 | 196,252 |

## What the overlap checks establish

For full stories and decoded windows we checked exact normalized uniqueness across all splits. We independently indexed every distinct contiguous five-word sequence from the held-out texts. Words are whitespace-separated, with punctuation retained. We counted shared sequences and divided by the size of the union, the [Jaccard index](https://aclanthology.org/2022.acl-long.577.pdf#page=5). This checks all pairs involving development or test data at the registered threshold. Near matches within training alone were outside that rule.

| Representation | Unique texts | Training to held-out pairs at ≥0.8 | Pairs within or across held-out splits at ≥0.8 |
|---|---:|---:|---:|
| full | 68,096 | 0 | 0 |
| windows | 68,096 | 0 | 0 |

The following **post hoc** diagnostic counts held-out windows containing any exact span found in a selected training window. It excludes special tokens and never crosses a story boundary. The shorter length follows the prompt length. The longer follows [Lee et al., §4.1](https://aclanthology.org/2022.acl-long.577.pdf), with a different tokenizer and corpus. A match can involve the prompt and does not by itself demonstrate memorization. The checks cannot rule out shorter shared phrases or semantic overlap.

For each threshold we excluded every test story with a match and recomputed the [original comparison](../preregistration.md#question-and-predictions) as token-weighted loss with two generators minus loss with one, averaged equally across seeds. These descriptive estimates condition on the retained stories. The registered analysis stands.

| Tokens in span | Dev matches | Test matches | Test stories retained | Retained targets | Difference (nats/target) |
|---:|---:|---:|---:|---:|---:|
| 32 | 27 | 102 | 1,946 | 186,477 | +0.045217 |
| 50 | 1 | 4 | 2,044 | 195,868 | +0.045512 |

## Registration and test reuse

The 164 completed configurations and recorded start order agree with the successive run matrices. The train and evaluation records carry the expected manifest, test and model identities. Metadata alone cannot prove which tensors each process consumed. Times below are Git committer and recorded process times in UTC, not independent evidence of publication or who saw results.

| Phase | Document committed | First new fit started | New fits | Earlier test evaluations |
|---|---|---|---:|---:|
| [Original](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/commit/d5271c320504811fa0bfd25a97803909bf1cfe0d) | 2026-12-17T01:09:21 | [2026-12-17T01:29:50](../../results/01/train.json) | 74 | 0 |
| [Initialization](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/commit/711427645b51cc9a51a5a146338968e42f2464da) | 2026-12-17T01:57:52 | [2026-12-17T01:59:30](../../results/74/train.json) | 8 | 10 |
| [Tuning](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/commit/3d9392efaff4fdb0669051d42809297cfc617cac) | 2026-12-17T16:28:03 | [2026-12-17T16:31:29](../../results/82/train.json) | 65 | 82 |
| [Extension](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/commit/61fedc8ae89206d216d6135019aba1eec3b089d2) | 2026-12-17T19:00:04 | [2026-12-17T19:02:28](../../results/147/train.json) | 17 | 147 |

The development score for [01](../../results/01/dev.json) predates the tuning document and its [matrix commit](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/commit/eb21bdb5da16e67c337839f071478e160c619069). The later amendments followed inspection of earlier test outcomes. Choosing rates with development data cannot restore a fresh test set. Interpret those comparisons separately from the original question.

## Learning-rate selection

We verified the 98 [development archives](../../results/) against their recorded file hashes, model identities, split metadata and per-story target counts. We divided total loss by total target count for each fit, averaged over seeds and chose the lowest rate within the [registered tie tolerance](../amendment-tuning.md#selection-rule-development-stories-only) of the minimum. Every included fit finished with lower monitored development loss than at initialization. The separate repeat check did not add a grid cell. The multiplier denotes generator depth.

| Arm | First grid | After first extension | Final selection |
|---|---:|---:|---:|
| dense × 1 | 0.004 | 0.008 | 0.008 |
| dense × 2 | 0.004 | 0.008 | 0.008 |
| direct | 0.016 | 0.032 | 0.032 |
| matched direct | 0.016 | 0.016 | 0.016 |
| prompt × 1 | 0.016 | 0.016 | 0.016 |
| prompt × 2 | 0.008 | 0.008 | 0.008 |
| static × 1 | 0.016 | 0.016 | 0.016 |
| static × 2 | 0.008 | 0.008 | 0.008 |

The [conditional extension rule](../amendment-tuning-extension.md) left 159, 161, 162, 164, 165, 167, 168 untriggered. All required fits were present. Recorded failed attempts ([03](../../results/03/failure.json), [98](../../results/98/failure.json)) preceded completed records. The timing table separates per-stage seconds for successful records, including any earlier development scores, from [driver](../../src/hyperhyperllm/release.py) process wall time, which includes startup and retries inside its accounting period. Neither measure is GPU utilization.

| Phase | Successful stages (s) | Driver ledger (s) | Cap (min) | Development scoring before ledger (s) |
|---|---:|---:|---:|---:|
| tuning | 4281.668 | 5945.370 | 120 | 2.359 |
| extension | 1249.970 | 1673.653 | 45 | 0.000 |

## Reproduction

From the full Git history, run `uv run --no-sync python scripts/check_study_inputs.py` with the [prepared data](../../docs/guide.md) under `HH_HOME/data` and Parquet files under `TINYSTORIES_DIR/<revision>/data`. This refits the tokenizer on CPU. The private ledgers supply aggregate start times and seconds. When absent, the script reads their published aggregates, so an external reader can recompute the successful stage times but cannot independently reconstruct driver overhead from the public records.
