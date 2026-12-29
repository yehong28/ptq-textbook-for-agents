# REAL-TIME JOINT AUDIO–VIDEO GENERATION BY PARALLEL ADAPTER COMPOSITION

Coverage | Paper: pp. 1–17, all extracted text including references, through Appendix J. New rebuttal tables and revised prose are separate | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · KMXlKKogU0](https://openreview.net/pdf?id=KMXlKKogU0) · [Reject](https://openreview.net/forum?id=KMXlKKogU0&noteId=n40FRMY3UL)

## What can be reused

Could an existing bidirectional four-step adapter accelerate a streaming model without a second distillation? On frozen MiniMax-H3, one new LoRA learns block-causal generation by flow matching with clean earlier chunks and a noisy current chunk. Add the off-the-shelf distillation LoRA only at inference. A sliding window and first-frame anchor permit longer sessions. [§§3–4, pp. 4–6](https://openreview.net/pdf?id=KMXlKKogU0#page=4) and [Appendix J, p. 17](https://openreview.net/pdf?id=KMXlKKogU0#page=17) distinguish training the causal update on distilled weights (DA) from consistency training and distribution matching after causalization (AD).

On 211 held-out examples the composed system nearly matches offline four-step image quality (0.914 vs 0.915), while Sync-C falls from 8.403 to 7.443 and English word error rises from 0.047 to 0.127. AD keeps better sync (8.021) at lower image quality (0.877). Voice similarity falls 41% on 30-second runs, the largest relative decline. [Tables 1–2](https://openreview.net/pdf?id=KMXlKKogU0#page=6), [public sets](https://openreview.net/pdf?id=KMXlKKogU0#page=16) and [Figure 5](https://openreview.net/pdf?id=KMXlKKogU0#page=17) support a useful visual tradeoff. [Appendix A](https://openreview.net/pdf?id=KMXlKKogU0#page=13) also qualifies matched conditioning in teacher comparisons.

## What the objections actually establish

- [jatq](https://openreview.net/forum?id=KMXlKKogU0&noteId=EIZV9fVc5z) wants a compatible non-speech test and a functional measure of interference. [The new 521-clip VABench comparison](https://openreview.net/forum?id=KMXlKKogU0&noteId=C63lurB2pg) extends the domain, with close visual realism but worse text–audio alignment and DeSync. [The coefficient sweep](https://openreview.net/forum?id=KMXlKKogU0&noteId=1UQIDuqGUi) is especially useful. Raising the causal weight from 1 to 1.5 costs 1.30 Sync-C at low distillation weight and 0.31 at high weight. Interdependence remains. Angles between individual velocity shifts omit the joint output. [Table 3](https://openreview.net/pdf?id=KMXlKKogU0#page=9) also shows similar write overlap for DA despite worse image quality.
- [Nzp9](https://openreview.net/forum?id=KMXlKKogU0&noteId=jCEmOuja0i) finds a specific precedent in LongLive-2.0, asks when decoded packets actually arrive and challenges quality preservation. [The authors](https://openreview.net/forum?id=KMXlKKogU0&noteId=fi9jd9mKYs) describe interruption handling and absolute audio positions. Their 0.886 s first packet and 0.571 s median interval use W8A8, extra GPUs and a light decoder. Their reference to 1.6–1.7 s conflicts with [submitted Appendix I](https://openreview.net/pdf?id=KMXlKKogU0#page=17), which reports 4.2–4.3 s to first frame and 26 fps on six GPUs. No matched tail latency follows. [Nzp9 accepts broader coverage](https://openreview.net/forum?id=KMXlKKogU0&noteId=uCAlTZWZSH) while pressing the precedent, objective and blinded comparison. [A video-only adapter swap](https://openreview.net/forum?id=KMXlKKogU0&noteId=Qv4blbmRQN) changes five-second VBench from 84.29 to 84.34, useful evidence for dispensing with causal distillation. Long-run dynamic score drops 66.78 to 60.03 against their own reproduction. [The final reply](https://openreview.net/forum?id=KMXlKKogU0&noteId=x9WLS6rNxC) attributes 0.071 of the 0.080 word-error gap to insertions and deletions. Retest with variable endpoints before attributing these to truncation. No blinded test was conducted.
- [VqkP](https://openreview.net/forum?id=KMXlKKogU0&noteId=0vxyaA3fo0) separates training order from objective and optimization budget, and late artifacts from face identity. No direct reply appears. The final reply to Nzp9 concedes the comparison cannot rank stronger sequential methods. The [chair](https://openreview.net/forum?id=KMXlKKogU0&noteId=K3Ksglm9lL) retains novelty, isolation, duration and generality concerns.

## Correction to a reusable test

[Appendix E](https://openreview.net/pdf?id=KMXlKKogU0#page=15) and the reply incorrectly require Frobenius orthogonality for Hessian orthogonality. For diagonal curvature (1, 2), vectors (1, 1) and (2, −1) have zero curvature product and dot product one. For two PTQ changes, measure the joint loss minus each single-change loss plus baseline on matched inputs, then repeat across scales. A useful composition can survive a failed independence explanation.

[The authors disclose](https://openreview.net/pdf?id=KMXlKKogU0#page=10) AI assistance with interpretation, evaluation code, prose, references and one schematic. This disclosure concerns the manuscript.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer jatq](https://openreview.net/forum?id=KMXlKKogU0&noteId=EIZV9fVc5z) | 60 | substantive | Connects Appendix E to an unmeasured cross-term and selects a benchmark compatible with first-frame conditioning. No independent calculation appears. |
| [Reviewer Nzp9](https://openreview.net/forum?id=KMXlKKogU0&noteId=jCEmOuja0i) | 80 | substantive | Checks a specific appendix version in prior work, updates the scope judgment after new evidence and compares the failed control to a different training objective. No deployment replication. |
| [Reviewer VqkP](https://openreview.net/forum?id=KMXlKKogU0&noteId=0vxyaA3fo0) | 60 | substantive | Connects late artifacts in the sample to what first-frame similarity misses and identifies the training confound. No quantified artifact audit. |

<!-- checked pages=1-17 reviews=all discussion=all -->
