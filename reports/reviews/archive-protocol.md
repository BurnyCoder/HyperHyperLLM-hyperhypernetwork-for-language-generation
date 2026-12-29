# Archived evidence audit · scope and analysis decisions

The starting point is [a1b1cda](https://github.com/BurnyCoder/HyperHyperLLM-hyperhypernetwork-for-language-generation/tree/a1b1cda757e948b98cf76bc72df4ba66d92f02ae). This is a retrospective audit. Scores, the published ordering and the close development result for the direct model were already visible. No new confirmatory hypothesis is being registered.

Use the [original protocol](../preregistration.md), the [initialization amendment](../amendment-initialization.md), the [tuning amendment](../amendment-tuning.md) and its [extension](../amendment-tuning-extension.md) as separate decision rules. Derive statistics from original records independently of previous reviews. Preserve the archive. Keep historical follow-ups visible with their own provenance. Use CPU only, including rendering and testing. Run no model.

## What would change the conclusions?

- Check membership, chronology, parents, denominators, split identity, numerical summaries and signs. A mismatch affecting selection, evaluation validity or the registered decision requires a correction or suspension of the affected conclusion. A copied digest is evidence of consistency only.
- Compare all registered paired loss differences and reconstruction thresholds with independently calculated values. Report uncertainty over stories separately from variability across seeds. Treat target assignment, other schedules, ablations and later tuning as descriptive. Inspect conditioning swaps at the donor-pair level.
- Inspect the implementation, tests and published examples for future-token access, split contamination, unfair baselines, hidden selection, failures and unsupported causal explanations. Flag tests that would require training, inference or artifacts that were never saved.

## Additional sensitivity checks

These are exploratory. Use the same PCG64 seed and 10,000 paired story draws as the original analysis. For **each of the four primary arms**, repeat selection with the registered lower-rate tie rule over both the initial and expanded grids, resampling development stories jointly across all seeds and rates. Hold trained fits and available grid cells fixed. Report selection frequencies without revising any selection or using test loss to choose a rate. This cannot simulate adaptive decisions about which additional models to train.

For the reported direct-versus-matched ordering, compute differences at both selected settings for every seed, paired story intervals and paired seed t-intervals. For the primary depth comparison also report a two-sided exact sign test on the nonzero seed differences under independent equally likely signs. The sign test concerns directions, not the registered mean. Do not select a test by its result.

See [Koehn on paired resampling](https://aclanthology.org/W04-3250/), [Bouthillier et al. on variation across training pipelines](https://arxiv.org/abs/2103.03098), [Dodge et al. on search budgets](https://arxiv.org/abs/1909.03004), [Dwork et al. on test reuse](https://arxiv.org/abs/1506.02629) and the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist).
