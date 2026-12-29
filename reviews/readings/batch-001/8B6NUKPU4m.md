# QALF — Deployment Error as a Regularizer for Quantization-Aware Low-Rank Factorization

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 7 author replies, 2 reviewer follow-ups, chair report and decision. The revised manuscript is absent. Corrections and new tests come from the linked replies

[Manuscript](https://openreview.net/pdf?id=8B6NUKPU4m#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=8B6NUKPU4m) · [Chair](https://openreview.net/forum?id=8B6NUKPU4m&noteId=ksS9F9fpmw) · [Reject](https://openreview.net/forum?id=8B6NUKPU4m&noteId=vsw9mo7Iy3)

## Why a worse floating-point fit can be worth keeping

A convolution can be replaced by three small factors. Multiplying a column of one factor by two and dividing a corresponding column of another by two leaves the product unchanged, but the grids used to store the factors can change. QALF chooses both the approximation and its representation. It adds each factor’s expected contribution to output error to a reconstruction loss weighted by the input second moment. Bit width fixes the coefficient for the chosen noise model (Eqs. 11–16, p. 5). The single-factor calculation is exact under zero-mean independent noise. The sum omits simultaneous perturbations. The existence result requires normalized interior factors and positive-definite input statistics, and gives no solver guarantee (pp. 6, 13–17).

Table 10 (p. 20) makes the problem concrete. Training the reconstruction-only baseline for 100 sweeps instead of ten raises ResNet-18 FP32 top-1 from 68.59 to 69.03 but drops W4A8 nearest-rounding accuracy from 63.81 to 48.20. The harder control is a tuned norm penalty plus a rescaling chosen after fitting. In the 3× affine weight-only comparison, QALF still leads 66.93 to 66.43 (Table 2, p. 8).

## A reviewer checks one published number

[jqpN](https://openreview.net/forum?id=8B6NUKPU4m&noteId=RmkE6JoY5v) wanted a worked example, clear storage definitions, wider coverage, sensitivity-regularized CP and validation of the reruns. The published CP-ADMM figure exceeded Table 1 by 0.43 points. The [first response](https://openreview.net/forum?id=8B6NUKPU4m&noteId=TYTP71iSkh) explains one layer where QALF raises floating error from 0.48% to 0.59% while reducing realized rounding-inclusive error from 4.30% to 1.06%. The [baseline audit](https://openreview.net/forum?id=8B6NUKPU4m&noteId=EqKiPSI0Cq) found that **the evaluation script rounded already-quantized CP-ADMM factors a second time**. Correcting it raised the 2× W4A8 reproduction from 67.32 to 67.65. QALF’s lead shrank from 0.95 to 0.62 points.

A [second correction](https://openreview.net/forum?id=8B6NUKPU4m&noteId=ksYx8tCqOI) changes the interpretation of Tables 3 and 6 (pp. 9, 19). Matching Llama test and calibration window formatting drops the Llama-3.1-8B baseline from 13.90 ± 3.89 to 9.33 ± 0.03 perplexity, against corrected QALF at 8.76 ± 0.02. Retire the original explanation of inherent seed instability. The [reviewer](https://openreview.net/forum?id=8B6NUKPU4m&noteId=Pjy20aMsWR) credited the revisions but requested fresh scrutiny.

## What else survived?

- [zWK6](https://openreview.net/forum?id=8B6NUKPU4m&noteId=ZfiR1tkJDD) asked about affine grids and whether GPTQ compensation changes the result. The [reply](https://openreview.net/forum?id=8B6NUKPU4m&noteId=bU4NCMbTf3) reports affine margins of 0.51 and 0.57 at 3× and 4×, and says batch-normalization recalibration erased most differences between noise models. It corrects §5.2. Table 2, the storage plot and language-model results used a static compensation model. The reviewer [stayed positive](https://openreview.net/forum?id=8B6NUKPU4m&noteId=6pFhf3yfPx). Their attribution to the penalty alone is too strong given the different solvers and RTN grids on p. 7.
- [2inT](https://openreview.net/forum?id=8B6NUKPU4m&noteId=zpDIIwIid4) requested learned rounding, newer models and harder tasks. [Three learned rounders](https://openreview.net/forum?id=8B6NUKPU4m&noteId=PSzZ38lghR) retained a lead. [Task results](https://openreview.net/forum?id=8B6NUKPU4m&noteId=z3B2FIdLFl) show why relative recovery can mislead. Llama-8B GSM8K improved from 10.6 to 13.8 versus uncompressed 50.6. Factorization alone had already dropped SVD-LLM to 20.2.

The [closing report](https://openreview.net/forum?id=8B6NUKPU4m&noteId=vrAwz99VLU) adds more architectures and all-layer checks. The [chair](https://openreview.net/forum?id=8B6NUKPU4m&noteId=ksS9F9fpmw) wanted another review cycle. Present the corrected comparisons alongside the originals, distinguishing a smaller margin, a changed explanation and a change of evaluated models.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [jqpN](https://openreview.net/forum?id=8B6NUKPU4m&noteId=RmkE6JoY5v) | 70 | substantive | Pursues baseline reproduction and reconsiders whether the experiments have stabilized after the reruns. A material discrepancy motivates the concern. |
| [zWK6](https://openreview.net/forum?id=8B6NUKPU4m&noteId=ZfiR1tkJDD) | 60 | substantive | Tests the robustness of the result to grid choice and compensation. The positive acknowledgment gives little detail on the reassessment. |
| [2inT](https://openreview.net/forum?id=8B6NUKPU4m&noteId=zpDIIwIid4) | 60 | substantive | Requests a stronger rounding alternative and harder downstream tasks. The replies supply the numbers rather than the reviewer. |

<!-- checked pages=1-20 reviews=all discussion=all -->
