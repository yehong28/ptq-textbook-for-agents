# Let the Batch Decide, On- or Off-Policy — Effective Sample Size for RL Post-Training

Coverage | Paper: pp. 1–22 of 22 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=Zch46j3XOj#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=Zch46j3XOj) · [Chair](https://openreview.net/forum?id=Zch46j3XOj&noteId=cW11UUKzf0) · [Reject](https://openreview.net/forum?id=Zch46j3XOj&noteId=yHPmXGiv9C)

## Is the adaptive part ever active?

A freshly sampled trajectory can already be off-policy when training and rollout engines assign different token probabilities. The authors adapt an earlier actor–critic objective, P3O, to group-relative rewards and use recorded rollout probabilities even on fresh tokens. The normalized effective sample size (ESS) is the squared mean of observed probability ratios divided by their mean square. Its detached value caps each score weight. One minus that value controls a regularizer toward the behavior policy (Eqs. 11–12 and Algorithm 2, pp. 5–6, 14).

With FP8 rollouts and BF16 training of Qwen3-8B-Base, GRPO and P3O peak near 0.54 reward at step 16. Only GRPO collapses within the observed window. AMC pass@1 from iterations 15 to 30 falls from 0.499 to 0.029 for GRPO while P3O rises from 0.478 to 0.529 (Fig. 3 and Table 2, pp. 8, 15). Both observations occur inside a 50-step warmup. The P3O log ends at step 35 of 500 configured iterations (p. 16). On Qwen2.5-1.5B neither method collapses.

## Three checks on the causal claim

[7bSw](https://openreview.net/forum?id=Zch46j3XOj&noteId=HEOKVAbs5h) asks for a matched BF16 rollout, clip sweep and ratio, ESS and gradient traces around collapse. This separates an effect of quantization from a failure that might also occur in full precision. The reviewer also asks why both methods fail at temperature 0.6. Page 7 supplies an important qualification. Sampling temperature changes the draw while the denominator records probabilities before scaling. The measured ratio misses the very perturbation under study.

[kvcu](https://openreview.net/forum?id=Zch46j3XOj&noteId=RXZPHIqHJm) counts a single conspicuous failure across six GRPO clip runs, suggests learning-rate tuning and stabilized variants, and rejects an average over clips as the measure of tuned performance. Figure 4 averages at 4k evaluation. Table 4 at 16k shows clip 0.6 beating P3O on all five tasks, though all trained models trail the original. These lengths differ, and Table 3’s promising DAPO run differs in schedule, prompts, hardware split and batch size (pp. 16–17). The most revealing question concerns ESS itself. A nearly constant value near one could leave the algorithm close to a fixed unit cap with negligible regularization.

[KCrN](https://openreview.net/forum?id=Zch46j3XOj&noteId=3rBocbcu4K) asks for sequence, fixed-cap and adaptive quantized-rollout competitors. Appendix A (pp. 14–15) supports the mathematical concern. A batch of ratios all equal to one half has maximal ESS. Reshuffling micro-batches changes the update. At small ratios the sampled regularizer can supply an unbounded derivative despite the cap on the reward term.

## Which comparison buys an explanation?

The [chair](https://openreview.net/forum?id=Zch46j3XOj&noteId=cW11UUKzf0) rejects for unresolved attribution, tuning and novelty. No rebuttal appears. Compare live ESS with a constant chosen from prior runs, then vary the cap and penalty separately. Hold the data partition fixed and repeat with independent seeds. A tuning-cost claim also calls for a preset clip transferred between tasks at equal search cost. The best clip chosen afterward and a uniform average answer different questions.

Page 10 discloses AI help with writing, references, plot formatting and checking results against logs.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [7bSw](https://openreview.net/forum?id=Zch46j3XOj&noteId=HEOKVAbs5h) | 60 | substantive | Links collapse to missing precision controls and asks for time-resolved diagnostics. The temperature question overlooks a logging limitation already stated. |
| [kvcu](https://openreview.net/forum?id=Zch46j3XOj&noteId=RXZPHIqHJm) | 70 | substantive | Counts unstable runs and cross-checks the appendix against the averaged comparison. The best 16k result cannot settle the 4k ranking. |
| [KCrN](https://openreview.net/forum?id=Zch46j3XOj&noteId=3rBocbcu4K) | 60 | substantive | Connects micro-batch grouping and the sampled penalty to limits of the cap. These limits are already documented and their practical severity remains unknown. |

<!-- checked pages=1-22 reviews=all discussion=all -->
