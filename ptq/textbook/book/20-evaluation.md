# Evaluation and reliability

Two builds pass the same number of tests. One preserves every pass. The other loses a third of the original passes and gains equally many elsewhere. To tell these stories apart, retain an observation for each item from the moment the experiment begins.

## Core

### Define the decision and its unit

Suppose a team will replace its current coding model if the new build loses at most two percentage points in pass rate and lowers cost per correct solution. Specify the prompt population, test suite, generation budget and cost measure before seeing the scores. Decide whether a timeout, empty reply or unparsable output counts as a failure. Keep those outcomes in the record.

For item $i$, write $a_i,b_i$ for the original and candidate pass indicators. With equal weight per prompt, estimate the change as

$$\hat\Delta=\frac{1}{N}\sum_i(b_i-a_i)=\frac{g-l}{N},$$

where $g$ counts newly solved items and $l$ counts lost passes. The fraction $(g+l)/N$ measures how often the outcome changes. Neither number tells you whether the failures concentrate in a critical task family. Declare those families and any separate acceptance thresholds up front.

Choose the comparator to match the claim. Compare the shipped builds to evaluate replacement. To isolate a quantization algorithm, match the source checkpoint, stored precision budget, group layout, permitted exceptions, calibration examples and tuning effort. Run the same tokenizer, prompt template, inference backend and scorer where possible. Identify any changes forced by the format.

Save the artifact and runtime revisions alongside the exact item identifiers, prompts, token IDs, seeds, raw responses, stop reasons and scores. Separate the development set used to select the method from the final comparison. A repeated search on the test items turns them into development data.

### Score exactly the same token positions

For teacher-forced evaluation let $S$ contain the target positions. With natural logarithms, mean negative log likelihood and perplexity are

$$L=-\frac{1}{|S|}\sum_{t\in S}\log p(x_t\mid x_{<t}),\qquad \mathrm{PPL}=e^L.$$

A loss increase of $0.02$ nats per target means a perplexity ratio of $e^{0.02}$, about 1.0202. Keep each sequence's loss sum and target count. The following PyTorch function expects logits of shape $[B,T,V]$, aligned token IDs and a Boolean mask marking target tokens with valid preceding context.

```python
import torch.nn.functional as F

def totals(logits, ids, target):
    z = logits[:, :-1].float()
    y = ids[:, 1:]
    use = target[:, 1:]
    loss = F.cross_entropy(z[use], y[use], reduction="sum")
    return loss, use.sum()
```

Exclude padding, repeated targets in overlapping windows and any prompt positions outside the objective. Sum both returned fields before dividing. Reject an empty evaluation. Averaging individual perplexities gives a different result.

The [GPTQ OPT evaluator, lines 127–128, 158–161 and 216–225](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/opt.py), slices full nonoverlapping segments and shifts labels within each one. A segment of length 2,048 contributes 2,047 predictions. Multiplying each mean by 2,048 and later dividing by that same common length cancels. Variable mask counts break the argument. This path also disables the KV cache. It can test weight changes while missing a defect that appears only on cached generation.

### Make the benchmark exercise the right behavior

A multiple-choice harness can score each candidate continuation directly. It can also ask the model to emit a letter. These procedures exercise different behavior. [Li et al., Appendix B.2](https://arxiv.org/pdf/2402.18158v2#page=15), distinguish scoring by likelihood from generating an answer and extracting it.

Consider continuations A and B. A has a single token with probability $0.4$. B has two tokens with conditional probabilities $0.6$ and $0.6$. Total probability favors A over B, $0.4$ against $0.36$. Mean log probability favors B. A generated letter may follow yet another ordering. Keep candidate boundaries, any length normalization and answer parsing fixed. Check whether a leading space changes tokenization at the prompt boundary.

For generation, confirm that both builds receive the intended chat template and special tokens. Keep caps, sampling controls, tool access and scoring deadlines comparable. For sampled answers, record repeated trials per prompt and decide whether the target is one-attempt accuracy or success within a fixed number of attempts. Pooling all trials as independent prompts overstates the evidence.

A useful debugging sequence starts with forced prefixes, proceeds to greedy decoding and ends with the production policy. If one completion changes, replay its first divergent prefix on both builds and compare the winning logit margin. A tiny difference on a near tie can produce a long downstream disagreement. Compare end results with the task's real scorer before assigning severity.

## Methods

### Broken on Arrival screens the actual artifact

A full benchmark on every low-bit release can be costly. In [*Broken on Arrival*, §III.B and Figure 1](https://arxiv.org/pdf/2609.05881v3#page=3), Patodiya builds a short code screen from tasks consistently solved by healthy configurations in a tuning set. It tests the downloaded artifact through the runtime users invoke.

The first stage flags scores below 9 of 15. A second stage compares each tag to the median of available high-precision siblings. A score at most 2 with a baseline of at least 8 makes a tag suspect. The study then uses fewer than 10% passes on 164 HumanEval+ tasks as its severe-failure criterion. Seven suspects among 305 official tags each solved at most six tasks. The rate applies to that census and definition. The screen can miss a whole family performing poorly together.

Two controls illustrate why the screen should trigger diagnosis. Parallel test contention caused spurious timeouts. Serial rescoring reduced the initial flag count from 50 to 39 while preserving the seven suspects. Separately, two community files lacked a chat template. Supplying the intended instruction template raised their full scores from 16 to 98 and 18 to 101 with unchanged files [§IV.B, p. 7](https://arxiv.org/pdf/2609.05881v3#page=7).

Validate a new screen on model families outside its tuning set. Audit a sample of unflagged releases. Testing only flagged artifacts tells you little about misses. Preserve the original responses so a scorer correction can be evaluated without regenerating them.

### Attribute the gain with matched rebuilds

A registry file may differ from a new conversion in tensor precision, importance weighting and converter revision. Rebuilding the artifact helps identify which change matters. [Patodiya, Figure 3 and Table IV](https://arxiv.org/pdf/2609.05881v3#page=6), reports three particularly useful results for Phi-3.5-mini at the Q2_K setting.

| Build | Passes of 164 |
| --- | --- |
| Plain rebuild with registry tensor mix | 0 |
| Plain rebuild with current mix | 21 |
| Current mix with WikiText importance matrix | 37 |

The second build moved 32 attention projection tensors from Q2_K to Q3_K, taking the storage budget from 2.96 to 3.16 bits per weight. Comparing the first and last rows credits two changes at once. The matched importance-matrix comparison is the last two rows, a gain of $16/164$ or 9.76 percentage points.

A full factorial design needs the missing fourth cell, a build using the registry mix with the same importance procedure. A third party's calibrated build can offer supporting evidence, but its other settings may differ. With all four cells, subtract the two within-mix gains to estimate how tensor precision modifies the calibration effect.

Check the tensor names, shapes, dtypes and payloads by name. Two files can serialize tensors in different orders. Compare tokenizer metadata and graph configuration separately. Reproducing the registry tensors addresses file provenance. A working solution still has to pass the task tests at the required cost.

### Recover the information hidden in paired outcomes

The 21 and 37 passes do not specify how often the models disagree. If $h$ items pass on both, then $g=37-h$ and $l=21-h$. With $h=21$, the candidate wins every disagreement. With $h=0$ it gains 37 passes and loses 21.

For independent item pairs under the null of equally likely directions of discordance, the number of gains conditional on $n=g+l$ is binomial with probability one half. This exact two-sided McNemar calculation is convenient for small counts.

```python
from math import comb

def paired_p(g, lost):
    n = g + lost
    tail = sum(comb(n, k) for k in range(min(g, lost) + 1))
    return min(1., 2 * tail / (1 << n))
```

The two possible overlaps above yield approximately $0.000031$ and $0.04794$. Both produce exactly the same accuracy gap. The paper reports $p=0.007$ for the matched Phi comparison [§IV.B, p. 5](https://arxiv.org/pdf/2609.05881v3#page=5). Recovering a test from the reported pass totals alone would require guessing the overlap.

Report gains and losses beside the effect estimate. A small equality-test probability does not establish a practically important improvement. Conversely, failing to reject equality cannot certify that a candidate stays within a two-point loss budget. That decision calls for a lower confidence bound on the paired difference and a tolerance chosen before testing.

### Put uncertainty on the intended population

An exact count on a fixed test suite needs no sampling interval to describe that suite. Uncertainty enters when extending the result to new prompts, future sampling draws or new quantization runs. State which variation the interval represents.

Suppose deployment will draw new programming problems from the same task families in known proportions. For a paired bootstrap, resample problem IDs with replacement within each family. Carry along every completion, both models' scores and every cost for each selected ID. Recompute family estimates and combine them with the fixed deployment weights. Use the fifth percentile of the resulting differences for an approximate one-sided 95% lower bound. For a two-point tolerance require a lower bound above $-0.02$ on the fraction scale.

Resample related prompts together if several variants come from one underlying problem. With few independent clusters or very rare disagreements the percentile approximation can perform poorly. In particular, no observed losses means no bootstrap replicate can invent a loss. Under independent identical trials, zero losses in 100 prompts still gives a one-sided 95% upper bound of $1-0.05^{1/100}$, about 2.95%, on the probability of losing a pass. Gains also matter for the net comparison.

Repeat fitting on several independent calibration draws to study run variability. If every fit sees the same test set, resample fit IDs and item IDs separately, preserving the crossed design. Show individual fit results when runs are scarce. Keep exploratory task slices distinct from prespecified acceptance tests and account for multiplicity when making simultaneous claims.

### How far can a perplexity proxy travel?

[Jin et al., Table 3](https://arxiv.org/pdf/2402.16775v2#page=7), relates average perplexity on WikiText-2, C4 and PTB to downstream performance across three- and four-bit GPTQ and SpQR models. The reported Pearson correlation is $-0.911$ for GSM8K accuracy and $-0.222$ for XSum ROUGE-L. Even a strong pooled correlation can be uninformative at the precision where a team must choose between two viable artifacts.

Consider four synthetic builds from two base checkpoints. Each pair shares a tokenizer, architecture and evaluation set.

| Base | Build | Perplexity | Accuracy |
| --- | --- | --- | --- |
| A | 1 | 6 | 80% |
| A | 2 | 7 | 81% |
| B | 1 | 16 | 50% |
| B | 2 | 17 | 51% |

Lower perplexity strongly predicts higher accuracy across the four rows. Within each base it picks the worse build. A mixture of model abilities can supply the pooled trend.

For a screening study, define the actual action. If the proxy will discard bad builds, measure the rate at which it discards acceptable ones. If it will select the best of several grids, compare its choice with the best task result on held-out model families. Report the quality penalty, downstream tests avoided and uncertainty across families. Retain a full benchmark for the candidates close enough to the decision boundary that one missed regression would matter.

### Reasoning length changes the cost of success

For a sequential queue let $t_i$ be the cost of each attempt and $b_i$ indicate success. The relevant ratio for a fixed work budget is

$$C=\frac{\sum_i t_i}{\sum_i b_i}.$$

Failures consume resources. Averaging time only among successes drops that cost. For a concurrent service use total device-seconds over the observation interval and count completed successes. Summing overlapping client latencies would double-count shared time.

[Lian et al., Tables 1–2](https://arxiv.org/html/2606.25519v2#S5), as recorded in the [local table extract, row 91](../../research_notes/discovery/reasoning_cost.csv), reports 100 MBPP problems for Qwen3-30B-A3B-Thinking-2507. The BF16 model passed 89 with a mean of 3,330 reasoning tokens. GPTQ INT3 passed 84 with a mean of 5,114.

Assume constant reasoning rates and ignore prefill and final answer tokens for a moment. The speed multipliers needed to break even are

$$s_{\mathrm{attempt}}=\frac{5114}{3330}=1.536,\qquad s_{\mathrm{success}}=s_{\mathrm{attempt}}\frac{89}{84}=1.627.$$

At a hypothetical $1.60\times$ rate, reasoning takes about 4% less time per attempt and 1.7% more per success. These are modeled times based on rounded lengths. A deployment decision needs measured rates.

For a live comparison, record actual elapsed cost, caps, stop reasons and retries. Recompute both sums in every paired resample. If a replicate has zero successes, report that instability. A ratio conditional on at least one success can conceal a severe failure mode.

## Future work

### Can a short screen detect a small regression?

The screen in *Broken on Arrival* targeted near-total failure. A team replacing an already usable release may instead fear a two-point regression concentrated in one language or task. The easiest items can reveal catastrophic failures with very few examples. They may provide almost no information about marginal changes.

Compare three designs at equal scoring cost. Draw a random stratified panel, a panel of easy positive controls, and a panel concentrating on small answer margins in the original model. Estimate margins on separate development problems and freeze the selection policy before evaluating new model families. Include a random audit fraction with known inclusion probabilities in every arm. Otherwise a panel enriched for borderline items cannot directly estimate deployment accuracy.

Use complete benchmarks on held-out families to label actual regressions. Match the false-alarm budget, then compare detection rates, the number of full runs triggered and losses missed by task. Cluster the analysis by base checkpoint. Quantizations of the same checkpoint can share failure patterns. Repeat the evaluation with a changed chat template and with a deliberately tighter decoding cap to identify sensitivity to harness changes.

If small margins capture quantization susceptibility, their advantage should survive the move to new checkpoint families. If gains disappear once task difficulty and prompt length are matched, cheaper stratification may suffice. A panel that detects template errors exceptionally well may still be useful as a runtime check. Measure that use separately from its ability to detect deterioration in the quantized weights.

### Why did the model think longer?

The MBPP totals admit several explanations. Low precision may make successful reasoning less direct. It may produce more failures that run to the cap. Or a small change in stopping-token probability may extend otherwise completed solutions. Each mechanism suggests a different intervention.

For identical prompts, collect paired outcomes and lengths at several declared token limits. Start with a fixed greedy policy, then repeat with matched sampling budgets. Split the observations into both correct, original only, candidate only and neither correct. Report each cell's contribution to total extra tokens. In the jointly correct cell, compare reasoning lengths within prompt. This is a descriptive subset selected by both outcomes. It cannot by itself identify a causal effect on successful reasoning.

Replay common prefixes through both models and record the probability of stopping or closing the reasoning span. Test a modest change to the stopping rule chosen on separate development data. Also try preserving output-head precision at an explicitly charged byte cost. If either intervention shortens the candidate without reducing success, look for stopping behavior as a contributor. If excess length vanishes on jointly solved problems and appears mostly at the cap, quantify how much is due to additional failures.

The cap hides how long an unfinished trajectory would have continued. Extend a random subset of capped runs and score them again. Compare measured device-seconds per success under the original and extended policies. A model that uses more tokens but solves harder items when allowed to finish can change the preferred policy even at the same per-token speed.
