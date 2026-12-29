# LoRaQ — Optimized Low Rank Approximated Quantization Error for 4-bit Quantization

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 4 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ECl6HGrMQI#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=ECl6HGrMQI) · [Chair](https://openreview.net/forum?id=ECl6HGrMQI&noteId=aqdz576GOZ) · [Reject](https://openreview.net/forum?id=ECl6HGrMQI&noteId=4V4QXQkOFl)

## What can low precision buy?

Spend 512 nominal bits per factor channel on 128 four-bit values or 32 half-precision values. LoRaQ takes the larger rank, starts from a signed truncated SVD, and shifts a diffusion transformer’s weights with a low-rank product to make the shifted matrix easier to round. Subtracting the shift restores the original target. A rotation inside the two factors preserves their full-precision product while changing the rounding error of each factor (Eqs. 3–7, pp. 3–5). Figure 1 uses the opposite sign convention. Idempotence makes a representable point a fixed point. It does not ensure that a low-rank shift can reach one.

On SANA, MJHQ FID drops from 19.3 with SVDQuant to 16.1. On PixArt-Σ, sDCI FID improves but PSNR slips from 16.5 to 16.2 (Table 1, p. 6). The main comparisons retain FP16 inputs to the auxiliary branch, and both methods use data-dependent smoothing (p. 13). Only the subsequent weight optimization is data-free. Quantized activations on both branches belong to separate experiments (Tables 3–5). With MX formats one scale byte per 32 values adds 32 bits to the nominal 512 for rank 128 even before padding (p. 14).

## How a positive review sharpened the claim

[hyF4](https://openreview.net/forum?id=ECl6HGrMQI&noteId=tBNPATs7M1) requests speed measurements, component ablations and accounting for rotations. The [response](https://openreview.net/forum?id=ECl6HGrMQI&noteId=ESNJTdIqEd) explains offline folding and adds comparisons. Table 5 (p. 9) isolates the stronger gain. At MXFP6 rank 96, optimizing the factors alone reduces LPIPS from 0.358 to 0.308. Adding rotation takes it to 0.305. [hyF4 accepts the efficiency explanation](https://openreview.net/forum?id=ECl6HGrMQI&noteId=YchPF6Ch0P) but asks whether incorporating activations actually degrades accuracy. The [authors retract that implication](https://openreview.net/forum?id=ECl6HGrMQI&noteId=jQD8FAn5Cd). Optimizing factors versus leaving them at initialization answers a different question from choosing between weight and output reconstruction.

[7mZU](https://openreview.net/forum?id=ECl6HGrMQI&noteId=esGbthYJB3) asks how much calibration work disappears and whether gains extend to larger models. The [reply](https://openreview.net/forum?id=ECl6HGrMQI&noteId=BbViVZPiCo) counts SVD calls. End-to-end timing should include 1,000 factor and 500 rotation steps per weight matrix (pp. 13–14). Transfer remains a prediction. [7mZU stays positive](https://openreview.net/forum?id=ECl6HGrMQI&noteId=J6SkdbZyrn). [YVaC](https://openreview.net/forum?id=ECl6HGrMQI&noteId=1sTx5v4sNh) wants clearer artwork and theoretical justification beyond combining existing techniques. [The reply](https://openreview.net/forum?id=ECl6HGrMQI&noteId=FSGjzVCLd4) defends the optimization objective and the format study. [RNYk](https://openreview.net/forum?id=ECl6HGrMQI&noteId=IsivDwsToC) explicitly abstains despite a numeric 10.

The [chair](https://openreview.net/forum?id=ECl6HGrMQI&noteId=aqdz576GOZ) excludes that score, credits potential novelty in Eqs. 3–4 and rejects over originality, breadth and timing. The chair's rank-128 MXFP8 timing example would double the nominal FP16 rank-32 bit budget. Compare rank 64 MXFP8 and rank 128 MXFP4 first, with actual packed sizes and latency including both branches.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [7mZU](https://openreview.net/forum?id=ECl6HGrMQI&noteId=esGbthYJB3) | 60 | mixed | Asks how the calibration saving would be quantified and explicitly accepts a partial answer. Does not press for total time. |
| [RNYk](https://openreview.net/forum?id=ECl6HGrMQI&noteId=IsivDwsToC) | 50 | unclear | An explicit abstention. The score is invalid and the row is only a coverage record. Exclude it from substantive or authorship analyses. |
| [hyF4](https://openreview.net/forum?id=ECl6HGrMQI&noteId=tBNPATs7M1) | 70 | substantive | Distinguishes operator overhead from the calibration objective and secures a correction in the second round. Accepting a hardware rationale leaves actual speed unknown. |
| [YVaC](https://openreview.net/forum?id=ECl6HGrMQI&noteId=1sTx5v4sNh) | 50 | mixed | Asks for an explanation of robustness. Framing the method as generic quantization-aware training overlooks the objective on a shifted residual. |

<!-- checked pages=1-19 reviews=all discussion=all -->
