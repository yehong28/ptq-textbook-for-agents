# PTQ evaluation | paired quality, reliability and attribution

**First check.** Join predictions by stable item ID. Report losses and gains separately, identify the independent sampling unit, and verify both builds saw the same prompts and scored targets. Similar headline accuracy permits substantial behavioral change. An inconclusive difference cannot establish equivalence.

## Lock the comparison

Capture checkpoint revision, tokenizer, prompt template, quantization recipe for each tensor family, calibration sample IDs, precision exceptions, evaluation set revision, generation settings, grader and stopping rules. Exclude evaluation items and related variants from tuning, calibration and candidate selection. Freeze the primary metric, allowed regression, slices and selection rule before seeing final scores.

Retain `item_id, cluster_id, variant, draw, build, target, prediction, score, status` and any token loss totals. Assert unique composite keys and identical item coverage before pairing. Store token IDs or a digest of the scored sequence and mask. Missing predictions, parsing failures and refusals need explicit treatment. Do not silently take the intersection of successful generations.

Use a full-precision reference and an unchanged-precision round trip to expose harness drift. For attribution, hold all other choices fixed and change weights, activations and KV individually, then jointly. [Evaluating Quantized Large Language Models §3.2](https://arxiv.org/abs/2402.18158v2) compares the three tensor types. One joint score cannot locate the cause. Recheck the proposed repair after restoring natural decoding.

## Pick the estimand before computing a gap

- **Binary correctness.** For N matched items let G be newly correct and L newly wrong. Accuracy change is `(G-L)/N`. Correctness flip rate is `(G+L)/N`. Report both counts, both correct and both wrong. [Accuracy Is Not All You Need §2](https://arxiv.org/abs/2407.09141v1) excludes wrong-to-wrong answer changes from flips. Also report prediction disagreement if identity matters.
- **Language modeling.** Score each target once. For a causal model, logits at position t predict token t+1. Exclude padding, unscored context and duplicated overlap targets. Compare identical conditioning windows. Corpus mean negative log likelihood is total target NLL divided by total scored tokens. Exponentiate once for perplexity. Giving each document equal weight answers a different question. Compare token metrics only across compatible tokenization and normalization.
- **Sampling and repeated prompts.** Separate single-draw success from any success in k attempts. Match k, candidate selection and access to a verifier. If problems are equally weighted, average over draws and variants within each problem before taking the mean across problems. Publish critical slice results and denominators alongside the aggregate.

## Uncertainty and decisions

**Statistical controls.** [Adding Error Bars to Evals §§2.2 and 4.2](https://arxiv.org/abs/2411.00640v1) treats clustered questions and paired differences. For independent items use the paired candidate-minus-reference differences. For repeated prompts, questions from one passage or windows from one document, preserve complete clusters. Resample independent clusters with replacement, keeping both builds together. Recompute the full statistic per resample, including the denominator for token-weighted NLL. Report independent count, seed, method and interval. Item resampling alone omits variation across calibration draws and training runs.

For independent binary pairs, under conditional fair signs, an exact two-sided sign test sums binomial tails over G+L discordances. It tests direction under that null. It supplies neither a practical tolerance nor evidence of safety from a large p-value. Never feed repeated correlated variants into the independent-pair test. [Small-sample evaluation study §§3.1–3.2](https://arxiv.org/abs/2503.01747v3) documents poor normal-interval coverage in small samples. Few clusters or rare events can also defeat a naive bootstrap. Report counts and inconclusive evidence explicitly.

**Decision rule derived here.** For higher-is-better scores and a prespecified tolerable loss M, require a defensible lower confidence bound for the paired change above −M to support noninferiority at the chosen level. For two-sided equivalence require both bounds inside the agreed margins. Adjust interpretation for repeated selection or multiple slices. A fixed census score is descriptive unless an explicit sampling or repeat-generation population is defined.

Run [evaluation.py](../checks/evaluation.py) with Python and NumPy. The synthetic control exposes two hidden flips, duplicated prompts turning a problem-level p-value of 0.219 into a spurious tiny value, and opposite signs for token and document loss. Stop before ranking builds if item joins, scoring masks, independent units or target populations differ.

[Core ideas](../core/evaluation.md) · [Probe](../checks/evaluation.py) · [Paper index](../papers/evaluation.md)
