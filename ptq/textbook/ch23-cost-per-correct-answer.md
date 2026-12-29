# Chapter 23. How fast is a correct answer?

A server produces 60% more tokens per second after quantization. On a coding benchmark each response grows from 3,330 reasoning tokens to 5,114. The number of correct answers falls from 89 to 84 per hundred prompts. Is the new system faster?

For this example the isolated reasoning span ends about 4% sooner per request. Yet the time spent per correct answer increases by about 1.7%. The server speed is hypothetical. The lengths and counts are from Qwen3-30B-A3B, GPTQ INT3 on MBPP in [Tables 1 and 2 of the reasoning study](https://arxiv.org/html/2606.25519v2#S5). This chapter develops the calculation and shows what an actual deployment experiment must measure.

[Interactive scenario explorer](../research_opportunities/reasoning/explorer.html) · [All 96 task comparisons](../research_opportunities/reasoning/task_thresholds.csv) · [16 pooled comparisons](../research_opportunities/reasoning/panel_thresholds.csv) · [Source and reading limits](../research_notes/discovery/reasoning-cost.md)

## 1. Decide which clock to use

For one batch of requests, index attempts by $i$. Let $Y_i$ be 1 for an accepted correct response and 0 otherwise. Let $T_i$ be a nonnegative cost such as seconds on an exclusively occupied device. Three useful questions give different formulas.

| Question | Quantity | Cost of failed attempts |
|---|---|---|
| How long is a typical request on average? | $\sum_i T_i/n$ | Included |
| How long are the successful requests on average? | $\sum_i Y_iT_i/\sum_iY_i$ | Excluded |
| How much work was spent per success? | $\sum_i T_i/\sum_iY_i$ | Included |

The last two quantities are undefined when there are no successes. A zero denominator is a substantive result. Report the number of failures and the resource budget. If the workload ran on shared hardware, summing request latencies double-counts time in which requests overlap. Use elapsed wall time for completed good answers per second and occupied device-seconds or measured energy for resource efficiency.

**A numerical check.** Three serial attempts consume 2, 3 and 10 seconds. The first two succeed. Average request latency is 5 seconds, successful requests take 2.5 seconds on average, and the service spends 7.5 seconds per success. These answer three legitimate but different questions about the same trace.

## 2. Solve for the speed needed to break even

Let $L_b,L_q$ be mean reasoning lengths over **all** requests under BF16 and quantization. Let $p_b,p_q$ be success fractions on the same prompt population. The respective reasoning rates are $v$ and $sv$ tokens per second. Assume constant rates and no overhead for now. The ratio of quantized reasoning time to baseline reasoning time per request is

$$
R_{\text{request}}=\frac{L_q}{sL_b}.
$$

Dividing each side’s mean time by its success fraction instead gives

$$
R_{\text{success}}=\frac{L_q p_b}{s L_b p_q}.
$$

The break-even rate multipliers are therefore $s_{\rm request}=L_q/L_b$ and $s_{\rm success}=s_{\rm request}p_b/p_q$. When accuracy drops, any speed in the open interval between those two thresholds wins on request time and loses on cost per success.

This calculation needs aggregate lengths and success counts. It never assumes that short answers and correct answers are independent. Their joint distribution matters for different questions, such as latency among examples answered correctly by both models.

### Reconstruct the opening example

| Quantity | BF16 | GPTQ INT3 |
|---|---:|---:|
| Requests | 100 | 100 |
| Correct answers | 89 | 84 |
| Total reasoning tokens estimated from printed means | 333,000 | 511,400 |
| Tokens spent per correct answer | 3,741.57 | 6,088.10 |

The rate thresholds are $5114/3330=1.5357$ and $(5114/3330)(89/84)=1.6271$. At $s=1.6$ the request-time ratio is $1.5357/1.6=0.9598$ and the resource-per-success ratio is $1.6271/1.6=1.0170$. This uses printed mean lengths. Individual traces and their tails are unavailable here.

## 3. Add overhead in a unit that can be checked

Write fixed common overhead as $f/v$ seconds per attempt. The variable $f$ is the number of tokens the baseline could have decoded in that time. A cost of 1,000 equivalent tokens corresponds to 10 seconds at 100 baseline tokens/s. It need not describe a prompt of length 1,000.

The new parity condition is

$$
\frac{f+L_q/s}{p_q}=\frac{f+L_b}{p_b},\qquad
s_*=\frac{L_q}{(p_q/p_b)(f+L_b)-f}.
$$

For positive $L_q$, a nonpositive denominator means that no finite decode speed can reach parity under this model. Failing more often forces the system to pay fixed costs more times per accepted response.

At $f=1{,}000$ the MBPP threshold rises to 1.657. At $f=4{,}000$ it reaches 1.752. If accuracy is identical, common overhead cancels out of the **threshold**, though it still shrinks the achievable fractional time saving.

On real hardware, prefill time, cache allocation and final answer length can change separately. With measured non-reasoning costs $f_b$ and $f_q$ in the same units, replace the denominator by $(p_q/p_b)(f_b+L_b)-f_q$. When the rate varies by sequence length, measure each token interval or each request’s duration directly. Dividing the average length by an arithmetic average of throughputs need not yield mean latency.

## 4. A sensitivity analysis across 96 published cells

The [source join](../research_notes/discovery/reasoning_cost.csv) covers 16 model, method and bit-width combinations, each evaluated on six tasks. The reported designs use 30 AIME25 questions and 100 items on each of the other five tasks. For each printed percentage the [calculator](../research_opportunities/reasoning/break_even.py) verifies that a unique integer success count is compatible with sample size and display precision. This reconstruction assumes a single binary outcome per sampled item with equal weighting. The script multiplies printed mean reasoning length by the number of attempts, so the totals remain estimates.

For a **hypothetical common** decode speed multiplier and zero overhead, the calculations give these counts.

| Rate multiplier | Slower reasoning per request, out of 96 | Costlier per success, out of 96 | Faster per request yet costlier per success | Costlier after pooling, out of 16 |
|---:|---:|---:|---:|---:|
| 1.25× | 37 | 42 | 9 | 8 |
| 1.50× | 19 | 29 | 11 | 6 |
| 2.00× | 12 | 17 | 5 | 2 |

The third count is computed by checking both inequalities in each row. Subtracting the first two counts would miss cases where the opposite reversal occurs. All counts treat equality as parity. Rates are inputs to a scenario. No hardware measurements are implied. Reuse of tasks and models makes the cells dependent.

### A reversal caused by task weighting

On Qwen3-30B-A3B GPTQ INT3, the equally weighted mean of the six task accuracy changes is about −0.056 points when reconstructed from integer counts. Pooling the 530 prompts gives 390 correct answers compared with 388 for BF16, a gain of +0.377 points. AIME25 has weight $1/6$ in the first calculation and $30/530$ in the second.

The same distinction applies to lengths. The unweighted mean of task-specific length ratios is 1.190. Dividing pooled reasoning tokens gives $3{,}848{,}310/3{,}290{,}810=1.169$. Dividing **pooled tokens per correct answer** yields a threshold of 1.163. These are the same cells that contain the MBPP case needing 1.627. The pooled result can favor a policy that hurts a particular user population.

If the intended traffic distribution is known, use weights $\pi_j$ for request shares. For a given model the estimated resource per success is $\sum_j\pi_j\bar T_j/\sum_j\pi_jp_j$. Taking the weighted mean of per-task cost ratios answers a different question. Use explicit traffic weights, then report the per-task results beside them.

## 5. What can be inferred without paired outputs?

Suppose two systems see the same $n$ items and produce $b$ and $q$ correct answers. Let $J$ be the number correct under both. The four paired outcomes have counts $J,b-J,q-J,n-b-q+J$. All must be nonnegative, which gives sharp integer bounds

$$
\max(0,b+q-n)\leq J\leq\min(b,q).
$$

For MBPP, $73\leq J\leq84$. Between 5 and 16 baseline successes could be lost. Between 0 and 11 failures could become successes. The net difference is always −5. The marginal counts alone cannot establish which scenario occurred.

Even knowing $J$ would leave open the length of the jointly correct responses. For instance, the extra tokens could occur primarily on failed attempts. A direct comparison of reasoning behavior among preserved successes requires item IDs and lengths under both policies. A complete cost assessment must keep the failures too.

### Right censoring and decision rules

A hard generation cap can make an expensive system look economical by stopping long runs. A short reasoning trace followed by no parseable answer consumes resources and returns no accepted result. Log the stop reason, truncation flag, parser outcome and elapsed time for each attempt. If a system retries after a failure, charge all attempts to the same original request. Specify whether a validator is available to trigger retries at deployment.

A pass-at-one comparison, an oracle that chooses a correct result from several samples, and a verifier-selected answer are distinct policies. Holding a nominal number of generated tokens fixed across these policies does not equalize the cost of verifying or choosing outputs.

## 6. Design the end-to-end test

1. **Freeze the workload.** Save prompt IDs, a sampler manifest, generation limits, tokenizer, stop rules, evaluator revision and intended traffic shares. Keep tasks used in tuning separate from the final test.
2. **Measure the two policies twice.** First match batch, arrival trace, device count and implementation where possible. Then permit each policy its best feasible batch under the same memory and latency constraints. See [Chapters 21–22](ch21-22-serving-and-kernels.md).
3. **Retain per-attempt records.** Keep queue arrival, execution start, end of prefill, first visible token and completion timestamps. Store reasoning and final-answer token counts separately. Log retries, cache state and parsing outcomes.
4. **Choose a primary denominator.** Compute accepted answers per wall second for capacity, joules per accepted answer for energy, or occupied accelerator-seconds per accepted answer for resource cost. Report mean and high-percentile request latency alongside them. An aggregate efficiency win can still violate a latency target.
5. **Assess paired uncertainty.** For independent prompts, resample prompt IDs jointly and recompute both numerators and denominators on every draw. For a trace with queue interactions, use complete repeated traces or appropriate time blocks. A single shared run cannot identify between-run variability. Report how often a resample yields zero successes.
6. **Check the mechanism.** Compare all-attempt costs, paired lengths conditional on joint correctness, truncation and accuracy. A rise confined to failed traces suggests a different intervention from a systematic length increase on successful ones.

## Exercises with checks

1. **Equal lengths.** If both modes generate 2,000 tokens and success falls from 0.8 to 0.6, the speed threshold rises from 1 to $4/3$ at zero overhead.
2. **Impossible parity.** With $L_b=32$, $p_b=1$, $p_q=0.5$ and $f=32$, the denominator of $s_*$ is zero. Any positive quantized generation time loses.
3. **The success denominator.** If two workers handle three simultaneous requests in ten seconds, summing their latencies can exceed ten seconds. A service returning two accepted answers in those ten wall seconds delivered 0.2 successes/s. Device utilization remains a separate measurement.
4. **Joint correctness.** When $n=100,b=89,q=84$, construct the two extreme paired tables. At $J=73$, the counts are $(73,16,11,0)$. At $J=84$, they are $(84,5,0,11)$. Both give the same net change.

Run `python -B ptq/research_opportunities/reasoning/break_even.py` and `python -B -m unittest discover -s ptq/research_opportunities/reasoning` from the workspace root. The [tests](../research_opportunities/reasoning/test_break_even.py) check integer recovery, paired bounds, parity, the fixed-cost limit and aggregation. Continue to [Chapter 24](ch24-evaluation.md) for broader evaluation questions.
