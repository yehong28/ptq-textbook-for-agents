# TEMPO — Temporal and Positional Precision for Diffusion Language Model Agents

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 3 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=cBuI0SFIZL#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=cBuI0SFIZL) · [Chair](https://openreview.net/forum?id=cBuI0SFIZL&noteId=sd6zREdrxn) · [Reject](https://openreview.net/forum?id=cBuI0SFIZL&noteId=BIsUoS6Rix)

## The value of positions that never appear in the answer

In a masked diffusion model every uncommitted token can attend to the space reserved for the longest possible response. For LLaDA on BFCL, truncating that region even at the known answer length drops accuracy from 89% to 73%. Freezing its representations gives 78%. Updating them at low precision gives 86% (Table 7, p. 15). Dream gains ten points by keeping an eight-token buffer after truncation, yet reproduces only 52% of valid original calls (Table 2, p. 8). **Preserving a computation, matching an output and solving the task are distinct goals.**

A confidence-ranked sampler commits predictable filler first. Randomizing the order shrinks the mean filler–content separation from 4.2–6.6 steps to 0.2 (p. 14). TEMPO reads cached top-two logit gaps over likely commitments. If all are filler or confidently predicted it runs the whole pass at low precision. Otherwise it protects the prompt and predicted content plus eight positions (Algorithm 1, p. 16). The simulated Table 1 results (p. 7) give 84% mean fidelity versus 76% with uniform quantization. Accuracy averages 63% versus 62%.

## What would justify an adaptive gate?

[nC4H](https://openreview.net/forum?id=cBuI0SFIZL&noteId=DPjLq7rBke) sought a fixed schedule calibrated once and transferred across tasks, with identical position routing. The [authors](https://openreview.net/forum?id=cBuI0SFIZL&noteId=xRl20iymPx) report that at 32 steps on API-Bank, LLaDA accuracy rises from 57% to 64%. Adaptive gating spends more there and protects less on MetaTool. The [reviewer maintained rejection](https://openreview.net/forum?id=cBuI0SFIZL&noteId=pfo6yazajd). A low-precision step or row still incurs computation, unlike a removed position.

[Cm1g](https://openreview.net/forum?id=cBuI0SFIZL&noteId=NczOn9VUCD) established that even Table 14 (p. 20) compares unlike budgets. The [authors](https://openreview.net/forum?id=cBuI0SFIZL&noteId=2CzXb3gNk8) acknowledge nominal step shares for fixed tails versus measured row shares for TEMPO. They also disclose that 15–20 BFCL calibration items overlapped evaluation and the timing path reused weight-only thresholds. Recalibrating separately on BFCL-live moved reported LLaDA and Dream fidelity by −2.0 to +2.1 points. The [reviewer credited the repair](https://openreview.net/forum?id=cBuI0SFIZL&noteId=UcWgI9yXaL) but still wanted a fixed schedule at matched measured latency.

## The fastest result belongs to a larger system

[qKBW](https://openreview.net/forum?id=cBuI0SFIZL&noteId=IR66SvHOvp) separated a 98.8× combined result from the 1.20–1.45× increment on Spider and API-Bank (pp. 9, 13). The paper simulates weight-only precision for quality at length 128 and times different kernels at 1,024 (pp. 17–18). The [new timed evaluation](https://openreview.net/forum?id=cBuI0SFIZL&noteId=zuLGfI7Bho) uses W8A8 and a two-plane representation for protected rows, with peak LLaDA memory of 24.7–26.5 GiB. On Dream BFCL with parallel decoding and boundary fill, uniform W8A8 gives 63% fidelity in 0.83 seconds versus TEMPO’s 79% in 0.85. On Dream Spider, fidelity is 7% versus 6% with 26% accuracy for both. The decoding changes themselves move the reference substantially.

The [chair](https://openreview.net/forum?id=cBuI0SFIZL&noteId=sd6zREdrxn) cites scope and backbone strength in rejection. Block decoding, output lengths that fill the available space and free-form sampling remain untested. A decisive follow-up would sweep reserved length at fixed output demand and timestamp the same kernels for adaptive and fixed schedules. That tests when a live but cheap tail is valuable and when the gate pays for itself.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [nC4H](https://openreview.net/forum?id=cBuI0SFIZL&noteId=DPjLq7rBke) | 70 | substantive | Requests a transferred fixed schedule under identical routing and revisits what the cross-task response establishes. |
| [Cm1g](https://openreview.net/forum?id=cBuI0SFIZL&noteId=NczOn9VUCD) | 80 | substantive | Rechecks Table 14, distinguishes nominal step shares from actual row shares and insists on a measured latency match after acknowledgment. |
| [qKBW](https://openreview.net/forum?id=cBuI0SFIZL&noteId=IR66SvHOvp) | 70 | substantive | Separates the joint headline speedup from the incremental benefit and examines how the precision path was simulated. |

<!-- checked pages=1-20 reviews=all discussion=all -->
