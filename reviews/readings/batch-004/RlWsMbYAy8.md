# TempoQuant · What happens when the common starting point wins?

ICLR 2027 · [Submission](https://openreview.net/pdf?id=RlWsMbYAy8#page=1) · [Reject](https://openreview.net/forum?id=RlWsMbYAy8&noteId=fzUVDcLgxK). All 11 submitted pages and 14 archived notes.

## The prediction, decision and deployment are different experiments

A masked language model repeatedly runs a whole sequence with a changing mixture of visible and masked tokens. The authors want a **single** quantizer that works across those states. [Table 1](https://openreview.net/pdf?id=RlWsMbYAy8#page=3) gives W4A4 error .0114 at a single state, .106 on average and .797 at worst across states. [Page 5](https://openreview.net/pdf?id=RlWsMbYAy8#page=5) clarifies what trajectory means in the method. Four short WinoGrande sources each receive five independent masks at ratios .1 through .9. These 20 constructed inputs differ from recorded iterative rollouts. Other calibrated methods see 128 sources.

After a fixed randomized block Hadamard and initial SmoothQuant scaling, [Equations 4–8](https://openreview.net/pdf?id=RlWsMbYAy8#page=6) measure the relative Frobenius error of one input channel's outer-product contribution, with both operands quantized. The upper quantile over masked and unmasked groups determines how weakly to penalize moving that scale. This is **not** the block-output error described in a review summary. A small outer product can have large relative distortion with little absolute effect, and different channels' errors can cancel. For example two scalar contributions of .001 and 1 with errors .001 and .01 have respective relative errors 100% and 1%, while repairing the latter removes ten times the absolute error.

[Equation 9](https://openreview.net/pdf?id=RlWsMbYAy8#page=7) separately reconstructs a full-precision block target from inputs passed through quantized predecessors. That corrects the *depth* trajectory with every mask held fixed. Whether the resulting choices help the *denoising* trajectory is another question. The same distinction matters in the tail objective. At β = .2 and batch size 4 the largest ⌈.8⌉ = 1 error gets the entire tail term. With coefficient .5 this gives that example .75 weight against .25 for each other example before regularization. The expected minibatch maximum differs from the average worst four of the entire 20-case pool.

[Tables 2–3](https://openreview.net/pdf?id=RlWsMbYAy8#page=8) give seven conditional scoring tasks and a held-out distortion correlation. The W4A4 indicator improves rank correlation from .6152 for temporal variation to .7506. Compared with DLLMQuant++ the method raises the mean from 45.13 to 50.88. C-EVAL alone rises 37.00 to 57.06, contributing 2.87 of the 5.75 points. W8A8 adds .14. The model uses simulated quantization, dequantizes to BF16, and ranks masked candidates in the submission. These measurements leave speed and free generation open.

## Three reviewers expose three different comparisons

* [ore8](https://openreview.net/forum?id=RlWsMbYAy8&noteId=blPn5E3lAT) accepted the empirical problem but recognized the rotation and progressive reconstruction from earlier work. Does a bad channel need *more movement*? The [authors](https://openreview.net/forum?id=RlWsMbYAy8&noteId=9f3K5f3i9J) distinguish permission to move from a prescription to move. Vulnerability correlates −.007 with the size of the actual adjustment. Its .128 correlation with distortion reduction is no larger than the matched uniform control's .142. The new [loss ablation](https://openreview.net/forum?id=RlWsMbYAy8&noteId=h6ucQfdjM9) reports 36.52 without rotation, 50.56 without guided clipping and 51.15 without the tail term. It never lists the rotation-only row that appears in another reviewer’s thread.
* [avU5](https://openreview.net/forum?id=RlWsMbYAy8&noteId=2xEDhOYtEi) liked the direct diagnostic but wanted the same overall regularization spent uniformly and error by masking state. On 1,408 cases the [authors](https://openreview.net/forum?id=RlWsMbYAy8&noteId=GUWLkxGueB) report final-state error .2804 to .2780 and p95 .4373 to .4282 against the matched control. Uniform clipping alone has still lower mean and p95, .2742 and .4202. The unseen-ratio averages tie at .2779. Rotation alone has .2292 there. avU5 [acknowledges progress](https://openreview.net/forum?id=RlWsMbYAy8&noteId=TBwHVkpkP4), followed by [author thanks](https://openreview.net/forum?id=RlWsMbYAy8&noteId=ryXsaVFLIn). No score increase is recorded by the chair.
* [gtWa](https://openreview.net/forum?id=RlWsMbYAy8&noteId=vIt0gFIKTj) wanted individual components, a second model, real generation and denoising states, seed variability and costs. The [expanded ablation](https://openreview.net/forum?id=RlWsMbYAy8&noteId=j6cuMoxDzc) gives the critical missing number. Rotation **alone** reaches 52.06 versus full 50.88, even though removal of rotation from the full system costs 14.36 points. The matched uniform system gives 50.49. The proposed guidance improves an already complicated pipeline by .39, which leaves it 1.18 points behind its own simpler starting point. This table is for calibration seed 42.

The Dream extension scores 38.88 against AWQ 36.44 at four bits, with an 11.99-point TruthfulQA loss. [The second reply to gtWa](https://openreview.net/forum?id=RlWsMbYAy8&noteId=7axFb0qg9s) adds full GSM8K iterative generation on LLaDA. At W4A4 TempoQuant improves on DLLMQuant++ from 4.70 to 24.79 against a 38.21 full-precision reference. Neither new comparison gives the rotation-only row. A strong new endpoint still lacks the comparator that changed the initial interpretation.

Prefix-conditioned rollouts agree .722 with independent masks pooled across channels, falling to .370 within layers. All-mask rollouts give .500 and .198. The three-seed study tests W4A4 reconstruction statistics. It cannot resolve .14 points of W8A8 task score. The A100 fake-quant path takes 508.03 ms versus 492.32 for rotation only and 188.94 full precision. Its 17.04 GB peak exceeds 16.58 GB full precision. A 4.79 GB estimated weight payload is a different quantity. The two calibration times average 14.1 minutes, without corresponding baseline costs.

## Why the favorable response did not carry the result

[ore8's follow-up](https://openreview.net/forum?id=RlWsMbYAy8&noteId=FEuybgRAp0) explicitly uses the simpler baseline disclosed to gtWa, accepts the literature and second-model fixes, and maintains the original rating. The [authors](https://openreview.net/forum?id=RlWsMbYAy8&noteId=gtFTRV9xWT) promise to narrow the claim. The [chair](https://openreview.net/forum?id=RlWsMbYAy8&noteId=qeYE22N9I0) cites the ablations, missing controls on the new endpoints and absence of real low-bit timings.

**Transfer.** Run both subtraction and addition. Removing the familiar step asks whether the rest depends on it. Starting from that step and adding the proposed method asks whether one should buy the rest at all. Carry the winner to every subsequent benchmark, even if it emerged in a different reviewer’s thread.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ore8](https://openreview.net/forum?id=RlWsMbYAy8&noteId=blPn5E3lAT) | 70 | substantive | Questions the direction of the update for a damaged channel and reassesses the efficiency claim after clarification. |
| [avU5](https://openreview.net/forum?id=RlWsMbYAy8&noteId=2xEDhOYtEi) | 70 | substantive | Proposes equal total regularization and conditioning error on mask state. The answer bears directly on the proposed mechanism. |
| [gtWa](https://openreview.net/forum?id=RlWsMbYAy8&noteId=vIt0gFIKTj) | 60 | substantive | Requests components in isolation and actual denoising states. The experiments provide stronger evidence than the breadth of the list. |

<!-- checked pages=1-11 reviews=all discussion=all -->
