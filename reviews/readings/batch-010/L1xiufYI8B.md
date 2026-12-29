# QFast — Fast Quantized Inference for Robotics Vision-Language-Action Models

Coverage | Paper: pp. 1–23, all extracted text including references and appendices | Reviews: 3/3 | Discussion: 3/3 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · L1xiufYI8B](https://openreview.net/pdf?id=L1xiufYI8B) · [Reject](https://openreview.net/forum?id=L1xiufYI8B&noteId=8PyenUd9Om)

## A faster policy can still miss its deadline

QFast aims to make vision-language-action models practical under a sub-100 ms target. [Sections 3.2–3.5, pp. 4–6](https://openreview.net/pdf?id=L1xiufYI8B#page=4) specify offline scales per output channel of weights and dynamic scales per token of activations. This reverses the abstract's description. [Algorithms 1–2, pp. 13–15](https://openreview.net/pdf?id=L1xiufYI8B#page=13) detail a small-row warp kernel, cuBLASLt INT8 multiplication into INT32, then rescaling and bias. Descriptors are cached by shape. Vectorized rescaling is optional and the scalar version is the default for π0.5. This matters when assigning credit to the proposed optimizations.

Read [Table 1, p. 7](https://openreview.net/pdf?id=L1xiufYI8B#page=7) by row. On OpenVLA-OFT, 8 bits buys 1.31× server-side policy speed at 6.4 GB against 12.5 GB. Four bits buys 1.12× at 3.4 GB. On π0.5 the respective speed ratios are 1.22 and 1.18. The conclusion combines 1.31× speed and 3.6× compression across configurations. It also claims preservation within two points despite π0.5 at four bits falling from 96.2% to 93.7% overall and 92% to 86% on Goal. These timers exclude the environment.

## What survives a check of the timing evidence?

[Tables 7–10, pp. 21–22](https://openreview.net/pdf?id=L1xiufYI8B#page=21) give counts and per-operation latencies. Multiplying and summing yields approximately 11.07 to 7.85 ms for prefix matrices and 23.37 to 21.71 ms for action generation. The reported 1.41× and 1.08× stage ratios therefore reproduce from these entries. The prefix is the best source of saved time here. The action stage still consumes more time. Neither ratio alone supplies whole-policy acceleration. The action stage lists M = 50, so these tables cannot demonstrate the benefit of dispatch for M ≤ 4.

The H100 sweeps also show slowdowns. [Tables 3–6, pp. 17–20](https://openreview.net/pdf?id=L1xiufYI8B#page=17) give 0.693× at output width 512, a crossover near 4096 and peak M-axis ratio 1.861×. [Section 4.3, p. 8](https://openreview.net/pdf?id=L1xiufYI8B#page=8) instead cites 0.56×, a threshold around 2048 and 1.91×. Four processes in that section become eight plus extra runs [p. 16](https://openreview.net/pdf?id=L1xiufYI8B#page=16). The LIBERO setup names A800. Keep hardware, shape and protocol attached to every figure.

## What each review still needed

- [ppcA](https://openreview.net/forum?id=L1xiufYI8B&noteId=LhEKjMZboO) appreciated joint timing, memory and task results. They wanted an optimized backend such as FlashRT, absolute edge latency, a plain cuBLASLt baseline, harder tasks and a precise account of W4A4 versus W4A8, native integer instructions and native FP4 alternatives. [The score stood](https://openreview.net/forum?id=L1xiufYI8B&noteId=LrX32ZbTsH).
- [mhKh](https://openreview.net/forum?id=L1xiufYI8B&noteId=YVoWokfOo1) questioned novelty, external validity, timing inconsistencies, uncertainty at 100 episodes per suite and the π0.5 size, citation and generation-mode labels. The reviewer also raised provenance concerns without direct evidence. [After the reviewer recorded no formal rebuttal](https://openreview.net/forum?id=L1xiufYI8B&noteId=NoooZB5W8Q), [the authors](https://openreview.net/forum?id=L1xiufYI8B&noteId=Xrn7P81Bik) denied an automated workflow, pointed to rerun scripts, explained lack of robot access and promised corrections. Their one-task SimplerEnv addition kept 14/20 successes in each arm and reduced mean latency from 194.733 to 174.043 ms. The relative speedup is real in that report and both times exceed the stated target.
- [wtsf](https://openreview.net/forum?id=L1xiufYI8B&noteId=VofuPTdZE4) valued measuring latency but cited prior QVLA speed claims and requested incremental gains, edge tests and behavioral evidence beyond near-ceiling LIBERO. The authors' discussion of public implementations leaves priority and matched comparisons open. The [chair](https://openreview.net/forum?id=L1xiufYI8B&noteId=7G2zotA4p2) records unanimous rejection and no formal rebuttal. The later author comment still belongs in the record.

**Before a deployment claim**, time the plain low-bit backend, enable each optimization separately, then test the combination at observed shape frequencies on the target device. Save exact weight and activation formats, fallback counters, absolute tail latency and paired task outcomes for every row.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ppcA](https://openreview.net/forum?id=L1xiufYI8B&noteId=LhEKjMZboO) | 60 | substantive | Names optimized and simple backend alternatives and asks for actual edge latency. The follow-up records no response. |
| [mhKh](https://openreview.net/forum?id=L1xiufYI8B&noteId=YVoWokfOo1) | 70 | substantive | Checks the model specification and inconsistent timings against the episode denominator. No rebuttal to assess the discrepancies. |
| [wtsf](https://openreview.net/forum?id=L1xiufYI8B&noteId=VofuPTdZE4) | 60 | substantive | Identifies prior speed claims and asks for behavioral evidence outside a nearly saturated task. |

<!-- checked pages=1-23 reviews=all discussion=all -->
