# Information Limits and Output Geometry for Quantized Attention
Coverage | Paper: archived extracted text pp. 1–26 of 26 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 4 author responses, 2 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=vy1szamWxJ) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=vy1szamWxJ&noteId=Ij9isljKuM)

## What can one certify before fetching the original keys and values?

The proposal chooses whether to return a quantized answer to one head and one query. The target is the exact real-valued result for that query on the original FP16 cache. A certified return must fit an absolute coordinatewise error budget. Failure sends the reference down a separately checked original-cache path. This is a deterministic decision about a local counterfactual with history held fixed.

In [§§2–3 and Figure 2](https://openreview.net/pdf?id=vy1szamWxJ#page=3), changing keys tilts reconstructed attention probabilities by factors in [1, κ] before renormalization. A centered scalar value Y has support [−a,b] and variance at most v. At an extreme tilt one event of mass t receives weight κ, its complement 1. The positive first moment on that event cannot exceed any of bt, a(1−t) and √(wt(1−t)), with w = min(v,ab). A two-point law realizes the envelope. The variance-only optimizer t = 1/(1+κ) must move into the support-compatible interval. Separately optimizing the constraints can silently posit two different event masses. For (1,25,16,9), the joint bound 5.12 passes a 5.2 budget while 5.333 and 5.882 fail. Sharpness holds over the summary class. The [separate order-n example](https://openreview.net/pdf?id=vy1szamWxJ#page=21) comparing value geometry with total variation already works with range and mean alone.

Two other traps matter. Exact probabilities and probability lower bounds permit different adverse subsets of tokens [§4](https://openreview.net/pdf?id=vy1szamWxJ#page=5). At κ = 9, exact half mass on one of two tokens yields maximum TV .4. A half-mass lower bound permits a 3/4–1/4 split and TV .5. Also, once the key-error term uses reconstructed values, value residuals are weighted by original attention. [Equation 18](https://openreview.net/pdf?id=vy1szamWxJ#page=7) and [Appendix H.3](https://openreview.net/pdf?id=vy1szamWxJ#page=21) allow the mean residual .5 under reconstructed attention to become .9 when its maximum is one and κ = 9. Even separately tight terms may fail to attain their maxima together.

## What changed the decision?

[Tables 1–2](https://openreview.net/pdf?id=vy1szamWxJ#page=8) reuse 144 correlated head and format cases from one GPT-2 prefix at seven budgets. Joint admits 357/1,008 versus 249 for centered TV, 342 for weighted variance, 350 for the union of head-level controls and 352 for choosing the tighter control per coordinate. The five extra admissions all use INT4 keys at .5 or 1 times the value-radius bound. No INT4 case passes at .25 or below. [Appendices H–K](https://openreview.net/pdf?id=vy1szamWxJ#page=22) document the independent arithmetic checks, prior inspection of outcomes and the difference between replay and fresh capture. Keeping eight probability lower bounds still permits unrestricted TV on 69/72 INT4 and 59/72 INT8 slices.

* [Zuo7](https://openreview.net/forum?id=vy1szamWxJ&noteId=LRcPF9iCmZ) pressed for quality-calibrated budgets, prior certificates, current models, generation fallback and total memory. The [first reply](https://openreview.net/forum?id=vy1szamWxJ&noteId=FcjooxaCVf) reports 293/215/216 nominal passes for sharp uniform, Calver and Wei formulas with an extra common residual witness. Joint used different information. [Zuo7 maintained the score](https://openreview.net/forum?id=vy1szamWxJ&noteId=iAkZ7YCrgN) **before** the [expanded experiment](https://openreview.net/forum?id=vy1szamWxJ&noteId=VMGou3vjTU). Four calibration documents on Qwen3.5-0.8B selected .05 using NLL and KL limits. Transferring it to 2B K8/V8 yielded 25 and 38 extra complete groups out of 768 at 4,096 and 8,160 tokens. All query heads sharing a group had to pass. This is a consequential change of evaluation unit. Both rules saw states along Joint's trajectory, with nominal FP64 arithmetic, dense prefill and four documents with 16 teacher-forced tokens per prefix. The reply gives host storage about 1.54× original.
* [8Hx2](https://openreview.net/forum?id=vy1szamWxJ&noteId=Bd7EI6sfEU) asked for a simpler correction argument, clearer probability plots, larger models, GPU applicability and moment costs. The [response](https://openreview.net/forum?id=vy1szamWxJ&noteId=QPCvBv0all) concentrates maximum residual on mass e/H and tilts it maximally, giving κeH/[H+(κ−1)e]. A further O(nd) weighted pass and O(d) rational fields are required by this reference. The [CUDA timings](https://openreview.net/pdf?id=vy1szamWxJ#page=20) cover centered TV only. The revised experiment above expands model scope.
* [CcSF](https://openreview.net/forum?id=vy1szamWxJ&noteId=sSmoZkwlpv) could not identify the contribution or see how occasional transfers could be tolerable. [Authors](https://openreview.net/forum?id=vy1szamWxJ&noteId=4BOwFqPCcx) clarified determinism and fallback, then asked for a faulty proof step. [CcSF](https://openreview.net/forum?id=vy1szamWxJ&noteId=URxPKuc6gR) explained the soundness score reflected unreadability. The [chair](https://openreview.net/forum?id=vy1szamWxJ&noteId=7LSioGI73O) credited the new group result and still recommended rejection over clarity and unresolved net value.

## Textbook correction

Count transfers that can actually be cancelled. Compare Joint, Mix, unconditional compressed attention and dense offload on identical requests, measuring time to construct moments, batched transfers, synchronization, fallback bursts and tail latency at matched quality. Additional group admissions are the candidate saving. Only a timed implementation can price them.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [Zuo7](https://openreview.net/forum?id=vy1szamWxJ&noteId=LRcPF9iCmZ) | 70 | substantive | Counts the additional certified pairs and returns to the operational meaning of the error tolerance. |
| [8Hx2](https://openreview.net/forum?id=vy1szamWxJ&noteId=Bd7EI6sfEU) | 60 | substantive | Suggests a simpler argument and asks for moment costs alongside plotting repairs. Little direct testing. |
| [CcSF](https://openreview.net/forum?id=vy1szamWxJ&noteId=sSmoZkwlpv) | 50 | mixed | Sustains a practical concern about transfers but does not isolate a mathematical flaw in the exchange. |

<!-- checked pages=1-26 reviews=all discussion=all -->
