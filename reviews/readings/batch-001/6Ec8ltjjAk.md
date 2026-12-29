# Async-SNN — Efficient Spike-Driven Large Language Models with Asynchronous Computing Paradigm

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author notes including 3 reminders, 1 reviewer follow-up, chair report and decision. Initial substantive replies referenced in discussion are absent

[Manuscript](https://openreview.net/pdf?id=6Ec8ltjjAk#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=6Ec8ltjjAk) · [Chair](https://openreview.net/forum?id=6Ec8ltjjAk&noteId=rYTjVKQJVR) · [Reject](https://openreview.net/forum?id=6Ec8ltjjAk&noteId=PGm6JpamUd)

## An eventual guarantee meets a deadline

For a spiking language model on a limited power supply, the authors want to postpone work without changing the answer. An individual neuron accumulates input charge. Emitting a positive or negative spike changes both the membrane potential and the cumulative count. The premise is that if charge is conserved, a pause can change the timing of spikes while preserving the final total (Eqs. 1–2, p. 3). Elementwise normalization and linear attention remove two global dependencies. Conversion follows 100 billion pretraining tokens and 10 billion tokens of supervised quantization-aware training (pp. 4–6, Appendix A1, p. 14).

The scheduler spends a common budget on early modules first. When demand exceeds the remaining allowance, it changes to proportional limits for the remaining modules (Algorithms 1–2, p. 6). At 16 steps the 1.7B model’s average accuracy changes from 55.95% without a cap to 55.93% with a 10% firing cap. Tighten that cap to 5% and accuracy falls to 42.68% (Table A5, PDF p. 17). Similar accuracy at one deadline can coexist with different outputs.

## What each reviewer tested

- [F9cb](https://openreview.net/forum?id=6Ec8ltjjAk&noteId=F5QklY6WvK) asked what happens internally when a spike is suppressed. If a neuron debits its state for an event that is never delivered, simply zeroing its output loses information. The reviewer also challenged the novelty of combining existing conversion and normalization techniques, large training asymmetries, and the mapping between two different hardware simulators. The [chair](https://openreview.net/forum?id=6Ec8ltjjAk&noteId=rYTjVKQJVR) records a rating increase from 2 to 3. The initial detailed reply is missing.
- [qsYe](https://openreview.net/forum?id=6Ec8ltjjAk&noteId=FYUWP6oEVK) pressed for initialization, sign, scale and stopping conditions, consistent asynchronous attention products, physical power traces and equal-work controls. Table 2 (p. 8) gives greedy scheduling 7.72 billion synaptic operations per token against 3.95 billion for static scheduling at the same cap. This supports better utilization. It leaves the value of prioritizing early layers at matched work unresolved.
- [tiyW](https://openreview.net/forum?id=6Ec8ltjjAk&noteId=pcGNuZLDIm) asked for a stronger comparison with existing conversion methods and harder reasoning and long-context tasks. Table A3 (PDF p. 16) assesses the precursor language model. It cannot establish long-context fidelity after conversion under a cap. The [chair](https://openreview.net/forum?id=6Ec8ltjjAk&noteId=rYTjVKQJVR) records a continued weak rejection.

## Why the follow-up mattered

[qsYe](https://openreview.net/forum?id=6Ec8ltjjAk&noteId=bIekSnxlw9) largely accepted the freezing clarification and requested a direct comparison between the actual cutoff and completed firing under the actual cap. The [authors](https://openreview.net/forum?id=6Ec8ltjjAk&noteId=wDnEpUpC0d) report maximum logit errors of .018 and .014 at step 16 for the smaller and larger models. Both display .000 at step 20. This supports convergence in the tested runs and directly rules out exact agreement at 16. The same reply adds missing spike-generation energy to both simulated arms. Savings rise from 17.50% to 19.90% because the unrestricted model emits more spikes.

The [chair](https://openreview.net/forum?id=6Ec8ltjjAk&noteId=rYTjVKQJVR) still found training balance, novelty and hardware validation inadequate. A count cap, total energy per token and peak power are three distinct outcomes. Separately test preserved state after a pause, output quality at a deadline and compliance with the instantaneous resource limit.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [F9cb](https://openreview.net/forum?id=6Ec8ltjjAk&noteId=F5QklY6WvK) | 70 | substantive | Follows a suppressed spike through the state update, identifying how information could be charged without delivery. Concrete implementation check. |
| [qsYe](https://openreview.net/forum?id=6Ec8ltjjAk&noteId=FYUWP6oEVK) | 70 | substantive | Connects asynchronous products to stopping and equal-work accounting and revisits the contribution after clarification. Physical power remains separate. |
| [tiyW](https://openreview.net/forum?id=6Ec8ltjjAk&noteId=pcGNuZLDIm) | 60 | substantive | Distinguishes conversion quality from challenging downstream performance. Scale requests alone reveal little about the review process. |

<!-- checked pages=1-18 reviews=all discussion=all -->
