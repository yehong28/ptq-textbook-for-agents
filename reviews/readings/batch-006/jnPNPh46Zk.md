# The Memory Cost of Context in Block Diffusion Language Models

Coverage | Paper: pp. 1–20, all extracted text including references and appendices. Submission and manuscript titles differ | Reviews: 3/3 | Discussion: 1/1 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · jnPNPh46Zk](https://openreview.net/pdf?id=jnPNPh46Zk) · [Reject](https://openreview.net/forum?id=jnPNPh46Zk&noteId=6qaHb7EWRg)

## The cost of an irreversible choice

The extracted [manuscript, p. 1](https://openreview.net/pdf?id=jnPNPh46Zk#page=1) is titled *MaskAhead — Unifying KV Cache Selection and Eviction in Block Diffusion Language Models*. The heading above follows the archive's submission title. All three reviewers discuss MaskAhead.

[Eq. 1 and §3.2, pp. 3–4](https://openreview.net/pdf?id=jnPNPh46Zk#page=3) separate the prefix a block needs during denoising from the entries worth retaining. [Algorithm 1, p. 5](https://openreview.net/pdf?id=jnPNPh46Zk#page=5) runs the current all-mask step on the live prefix and gathers a temporary read buffer **before** compacting the cache. Every four blocks a no-write probe also looks at three future masked blocks. Pooled attention times distance from a value centroid ranks survivors, with four initial and 64 recent entries protected. Q-MaskAhead scores and attends from stored four-bit KV, with incomplete key groups in BF16. This arrangement answers what happens to the current block. It also exposes a subtler issue. At the next checkpoint the algorithm can reconsider **only survivors**.

## What the evidence narrows down

- [bfK6](https://openreview.net/forum?id=jnPNPh46Zk&noteId=ymC00DCVNd) appreciated the physical distinction between reads and storage and the frank negative results. They asked whether masks matter beyond probe length, what happens after the next checkpoint, how many evictions actually fire, and how competitors fare with the same quantizer, question-aware prefill and compute. [Tables M.1 and N.1, p. 16](https://openreview.net/pdf?id=jnPNPh46Zk#page=16) show 54.6% on MATH-500 for four masked blocks versus 53.6 for random tokens and 51.2 for DapQ-filled blocks. The [paired sign test, p. 15](https://openreview.net/pdf?id=jnPNPh46Zk#page=15) supports masks over DapQ filling, with 28 wins to 11 losses. That contrast leaves a narrower margin over random input unresolved. Value versus mass scoring intervals include zero. [Sections 5 and S, pp. 6 and 18](https://openreview.net/pdf?id=jnPNPh46Zk#page=18) label transfer estimates preliminary, with missing example logs. Equivalent four-bit controls remain open.
- [HnhK](https://openreview.net/forum?id=jnPNPh46Zk&noteId=nDVsf6bsVi) credited the future-position signal and baseline breadth. They wanted the contribution list earlier, and more importantly, a comparison against queries realized **after** intervening tokens are known. [Figure 1, p. 4](https://openreview.net/pdf?id=jnPNPh46Zk#page=4) reports a drop to 62.16% attention coverage after four blocks. New entries have joined the candidate pool and were unavailable to the old set. That graph cannot validate retention rankings on old entries. The 32-token QA ablation and 256-token serving study also leave delayed reuse unclear without actual reasoning lengths, event counts and outcomes by checkpoint.
- [Qkbw](https://openreview.net/forum?id=jnPNPh46Zk&noteId=5ivle8KljC) valued the matched probe comparison and separate memory endpoints. They questioned the incremental advance, whether optimal forecast length tracks the interval, and the gap between exact single-entry deletion in [Eq. 2](https://openreview.net/pdf?id=jnPNPh46Zk#page=4) and pooled, prefix-only rankings in [Eq. 3](https://openreview.net/pdf?id=jnPNPh46Zk#page=5). Hold queries fixed, include current-block attention, actually delete the selected set and measure the output error. Compare quantized DapQ and H2O+CAOTE under matched memory **including** probe cost in the timing. Reconcile implementation names, forecast batch sizes and the [§5.3 recovery arithmetic, p. 8](https://openreview.net/pdf?id=jnPNPh46Zk#page=8). The displayed HotpotQA gap is 38.41 − 36.75 = 1.66. Adding the stated 2.59 to 36.75 would exceed that BF16 reference by 0.93. A remaining 1.08 deficit requires different baselines or a correction.

[The chair's reminder](https://openreview.net/forum?id=jnPNPh46Zk&noteId=XKFbJCA4be) mentions responses generically. [The final report](https://openreview.net/forum?id=jnPNPh46Zk&noteId=xop5ZqzWz2) explicitly records none. There is no author resolution to infer.

## A reusable experiment for deletion policies

At a checkpoint, save the candidate IDs and replay a full-cache reference trajectory. For each later block, rank **those same IDs** with realized queries. Measure the fraction of high-impact entries already lost, by distance past the checkpoint. Separate those first needed after the forecast window. Then restore them against equal-cost donors in free generation. Cross forecast length with eviction frequency, since [Tables G.1 and O.2](https://openreview.net/pdf?id=jnPNPh46Zk#page=14) vary these separately. Finally report how often requests actually pass multiple checkpoints. Keep the supported result narrow. [Table O.1, p. 17](https://openreview.net/pdf?id=jnPNPh46Zk#page=17) gives an 11.6-point gain over H2O at a 128-entry retention floor, shrinking to 0.2 at 512. [Table 6, p. 8](https://openreview.net/pdf?id=jnPNPh46Zk#page=8) likewise shows 0.107 of dense end storage but 0.999 peak for standard HotpotQA. A different prefill policy brings peak to 0.144.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [bfK6](https://openreview.net/forum?id=jnPNPh46Zk&noteId=ymC00DCVNd) | 60 | substantive | Asks whether masks contribute beyond probe length and distinguishes resource endpoints. No independent run visible. |
| [HnhK](https://openreview.net/forum?id=jnPNPh46Zk&noteId=nDVsf6bsVi) | 60 | substantive | Proposes a direct query-based rival for the forecast. The position of the contribution list is incidental. |
| [Qkbw](https://openreview.net/forum?id=jnPNPh46Zk&noteId=5ivle8KljC) | 60 | substantive | Relates useful forecast length to the intervention and questions incremental value. Limited evidence of later checking. |

<!-- checked pages=1-20 reviews=all discussion=all -->
