"""Publish the retrospective checks separately from the registered decisions."""
from .study import RESULTS, read
from .verification import findings, sensitivity as independent_sensitivity


def evidence():
    """Use only the current results directory, including for private reproductions."""
    if verified := findings():
        return {**independent_sensitivity(), **verified}
    # Compatibility for older snapshots with only file hashes.
    data = read(RESULTS / "archive-data.json", {})
    sensitivity = read(RESULTS / "archive-sensitivity.json")
    methods = read(RESULTS / "archive-methods.json")
    if not (data and sensitivity and methods):
        return {}
    test = data["splits"]["test"]
    trimmed = test["post_hoc_exclusion"]
    lower, upper = trimmed["story_interval_95"]
    direct = sensitivity["grids"]["extended"]["direct"]
    freq = direct["selections"]
    first = sensitivity["grids"]["initial"]["direct_minus_matched"]
    main = sensitivity["primary"]
    init = methods["initialization"]
    draws = sensitivity["resamples"]
    record = {
        "overlap": (
            f"No test story or complete test window duplicated a training item. "
            f"Of {test['stories']:,} test stories, {test['prefixes_seen_in_train']} shared their full opening "
            f"with training and {test['stories_with_32_token_train_span']} shared a 32-token passage. "
            f"Excluding the {trimmed['excluded_union']} stories in either group left a two-minus-one loss "
            f"difference of {trimmed['two_minus_one_nll']:+.5f} nats per token "
            f"(95% paired story interval {lower:+.5f} to {upper:+.5f})."
        ),
        "selection": (
            f"With the fitted models and expanded grid fixed, resampling development stories selected "
            f"0.032 for the direct model in {freq['0.032'] / draws:.2%} of {draws:,} draws and "
            f"0.016 in {freq['0.016'] / draws:.2%}. The direct model had the lowest mean loss on the initial "
            f"tuned grid but beat the matched start on only {sum(d < 0 for d in first['seeds'])} of "
            f"{len(first['seeds'])} seeds. Its paired seed interval for direct minus matched included zero "
            f"({first['seed_t'][0]:+.4f} to {first['seed_t'][1]:+.4f})."
        ),
        "seed": (
            f"The main two-minus-one loss difference was {main['delta']:+.5f} nats per token. "
            f"The 95% story interval [{main['story'][0]:+.5f}, {main['story'][1]:+.5f}] holds the fits fixed. "
            f"The paired seed t-interval [{main['seed_t'][0]:+.5f}, {main['seed_t'][1]:+.5f}] assumes "
            f"independent, normally distributed seed effects. With {len(main['seeds'])} positive differences, "
            f"the exact two-sided sign test gives p = {main['sign_p']:.2f} under independent equiprobable signs. "
            "It tests direction across seeds. The registered decision concerns mean loss over stories."
        ),
        "starts": (
            f"Initial checkpoint file hashes differed in {init['groups_with_different_file_hashes']} of "
            f"{init['repeated_groups']} repeated architecture and seed groups. First-step diagnostics agreed. "
            "File differences alone cannot identify which tensor values, if any, differed."
        ),
    }
    return record


def summary(record, root=""):
    """Keep the text and evidence links consistent across Markdown publications."""
    if not record:
        return ""
    replay = (record["replay"] + f" [CPU replay]({root}reports/reviews/independent-study.md)"
              if "replay" in record else "")
    return "\n\n".join([
        "### What the archived results establish",
        record["overlap"] + (f" [Data check]({root}results/independent-prompt-overlap.json)"
                             if replay else f" [Data check]({root}reports/reviews/archive-data.md)"),
        record["selection"] + (f" [Resampling results]({root}results/independent-rate-sensitivity.json)"
                               if replay else f" [Resampling results]({root}results/archive-sensitivity.json)"),
        record["starts"] + (f" [Tensor comparisons]({root}results/independent-exports.json)"
                            if replay else f" [Methods check]({root}reports/reviews/archive-methods.md)"),
        *([replay] if replay else []),
        (f"[Original archive checks]({root}reports/reviews/archive-review.md) · "
         f"[Methods and limitations]({root}reports/reviews/archive-methods.md)"),
    ]) + "\n\n"
