# On the Critical Batch Size for Low-Precision Training

Coverage | Paper: pp. 1–42, all extracted text including references, through Appendix C. Math typography is degraded in extraction | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · MbcTAEipbc](https://openreview.net/pdf?id=MbcTAEipbc) · [Reject](https://openreview.net/forum?id=MbcTAEipbc&noteId=svX05EJzVE)

## Three meanings of a useful batch

The authors ask how much parallelism remains useful as precision falls. Under a fixed data budget D = BN, doubling batch B halves the number N of updates. The model is one-pass constant-step SGD on Gaussian-sketched linear regression. [§3](https://openreview.net/pdf?id=MbcTAEipbc#page=4) assumes independent unbiased scalar rounding with bounded relative variance and no overflows or underflows. Parameters are rounded once per update. [Eq. 3](https://openreview.net/pdf?id=MbcTAEipbc#page=8) and [Lemma B.7](https://openreview.net/pdf?id=MbcTAEipbc#page=22) retain the resulting cross-example term weighted by (B−1)/B. Treating all noise as independently averaged would discard it.

[Theorem 4.2](https://openreview.net/pdf?id=MbcTAEipbc#page=6) and [Appendix B.7.1](https://openreview.net/pdf?id=MbcTAEipbc#page=38) balance terms in an upper bound on risk under small data, sketch and feature quantization error. In one regime the candidate batch scale is proportional to learning rate times a precision factor times D raised to (b−a)/b, with a and b set by the covariance and target spectra. The fixed exponent prediction is conditional on that regime. A precision-dependent upper bound need not identify the optimum of the actual loss. [§6](https://openreview.net/pdf?id=MbcTAEipbc#page=9) leaves matching lower bounds open.

[§4.3](https://openreview.net/pdf?id=MbcTAEipbc#page=7) uses the largest synthetic batch within 20% of minimum mean risk. In the language model, [Eq. 25](https://openreview.net/pdf?id=MbcTAEipbc#page=41) fits the batch giving 20% extra data to reach a target loss relative to B = 256. These tests tolerate different costs. The second also uses AdamW with exponential weight averaging, blockwise scaling and nearest rounding in the forward pass. Only the output gradients use stochastic rounding in the described UFP4 recipe.

## What the reviews establish

- [vzEy](https://openreview.net/forum?id=MbcTAEipbc&noteId=XijtFU80aA) values the finer rounding model and empirical transfer attempt. The reviewer asks for a common learning rate and tests under warmup-stable-decay or cosine schedules. [Appendix C](https://openreview.net/pdf?id=MbcTAEipbc#page=41) gives 0.00316 BF16 and 0.001 UFP4 after warm-up, the latter chosen for stability. A common stable rate would isolate arithmetic better. Separately tuned rates answer a legitimate engineering question about the two recipes.
- [Zdts](https://openreview.net/forum?id=MbcTAEipbc&noteId=VocCevO0eg) connects that mismatch to the explicit learning-rate factor in the theorem. They point to shifting synthetic slopes at the larger sketch sizes, five closely spaced targets from one model, missing repeats and uncertain transfer to momentum. [Fig. 1](https://openreview.net/pdf?id=MbcTAEipbc#page=7) includes a fitted slope changing from 0.213 to 0.286 against a prediction of 3/11. The reviewer credits shared noise and the sharper smooth-target bias result in [Lemma B.18](https://openreview.net/pdf?id=MbcTAEipbc#page=33), while questioning novelty and whether a roughly 10% change exceeds confounding effects.
- [fmKX](https://openreview.net/forum?id=MbcTAEipbc&noteId=CuaOayXH1i) asks for legible plots, worked cases and the effect of block scaling. The question conflates floating-point exponent bits with the slope of log batch versus log training tokens. A doubling of data at slope 0.402 predicts about 1.32 times the useful batch for either recipe even if the starting values differ. The review gives no substantiation for near-lossless four-bit training or for the ethics flag.

No replies are archived. The [chair](https://openreview.net/forum?id=MbcTAEipbc&noteId=0zBpnBN9b7) cites exposition and limited evidence. The authors disclose AI-assisted writing, formatting and feedback on methods and interpretation on [p. 10](https://openreview.net/pdf?id=MbcTAEipbc#page=10).

## Transfer to PTQ

[Table 2](https://openreview.net/pdf?id=MbcTAEipbc#page=42) places UFP4 above BF16 at all five targets. This descriptive ordering survives. The extracted table omits the corresponding token budgets despite the caption. Since the reference crossing is precision-specific, matched quality need not mean matched tokens. The fitted slopes 0.4021 and 0.4020 alone cannot establish invariance. Release the raw crossings, vary budgets over a wider range and resample independent training runs, preserving the correlation between targets from the same run. For any claim that compression changes only the prefactor, put an equivalence margin on the slope difference and test predictions at held-out budgets.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer vzEy](https://openreview.net/forum?id=MbcTAEipbc&noteId=XijtFU80aA) | 60 | substantive | Identifies the learning-rate confound and proposes a schedule test. No direct link to its coefficient or quantified effect. |
| [Reviewer Zdts](https://openreview.net/forum?id=MbcTAEipbc&noteId=VocCevO0eg) | 70 | substantive | Relates the theorem to an optimizer choice and challenges the fit with specific larger-sketch panels. No raw budget refit. |
| [Reviewer fmKX](https://openreview.net/forum?id=MbcTAEipbc&noteId=CuaOayXH1i) | 50 | mixed | Block scaling and legibility are relevant. The question about exponent bits misses the dependent variable and the ethics flag lacks detail. |

<!-- checked pages=1-42 reviews=all discussion=all -->
