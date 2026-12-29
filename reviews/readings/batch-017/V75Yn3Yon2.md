# Colinearity Decay — Training Quantization-Friendly Transformers via Decoupled Weight-Space Regularization

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 10 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=V75Yn3Yon2#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=V75Yn3Yon2) · [Chair](https://openreview.net/forum?id=V75Yn3Yon2&noteId=oRD5Selu12) · [Accept](https://openreview.net/forum?id=V75Yn3Yon2&noteId=UGsDu9NO18)

## What makes a familiar penalty worth studying again?

Two matrices of ordinary size can amplify a specific direction when a row of the second aligns with a strong left singular vector of the first. Summing squared projections weighted by squared singular values gives the squared Frobenius norm of their product (Eqs. 1–2, p. 4). Appendix A.1 (pp. 13–14) removes selected singular directions in a pretrained ViT. The first removals reduce extreme activations and improve quantized accuracy. This motivates a training intervention.

Colinearity Decay (CD) updates the downstream matrix of each pair separately from the task gradient. Pairs include normalization scales with projections, value with output projections and feed-forward inputs with outputs. The latter two are proxies where head mixing or nonlinearities intervene (pp. 5–6). In pretraining, CD replaces one fifth of weight decay and matches the first-order change in squared matrix norm. Median ViT-B feed-forward norms remain at 1.00 of baseline while the product norm falls to 0.33 (p. 16). Across three seeds, RepQ-ViT W4A4 rises from 76.286% to 78.615% (Table 6, p. 18). ModernLM gains are less consistent, with AWQ tied at 0.7798 bits per byte at 30B training tokens (Table 3, p. 9).

## What each objection exposed

[mUSi](https://openreview.net/forum?id=V75Yn3Yon2&noteId=D4ycQDMKyl) questions the distinction from TWEO, the evidence for over-suppression and relevance once attention sinks are addressed. Table 1 (p. 7) already shows TWEO reducing ViT-B’s maximum to 19.10 versus CD’s 233.99 while losing W4A4 accuracy. The [reply](https://openreview.net/forum?id=V75Yn3Yon2&noteId=0pfYlpDAkp) adds headwise gated attention. CD lifts its RepQ accuracy from 76.332% to 79.320%. This addresses complementarity, though [mUSi remains unconvinced](https://openreview.net/forum?id=V75Yn3Yon2&noteId=3mnxnJqk7V).

[EekY](https://openreview.net/forum?id=V75Yn3Yon2&noteId=exI0rfOgKZ) supplies the closer precedent. Frobenius Decay and FLAMBé already cover product penalties and decoupling. In the [authors’ comparison](https://openreview.net/forum?id=V75Yn3Yon2&noteId=bXLOmdsMN9), replacing weight decay completely with adapted per-head OV regularization preserves 81.424% full-precision accuracy but gives 0.106% W4A4. Applying CD’s budget and scaling recovers 77.148%, leaving a smaller gap to CD’s 78.712%. The authors also propose falling back to ordinary decay near a zero scaling denominator. Equation 26 (p. 15) cannot ensure matching at zero.

A [later intervention](https://openreview.net/forum?id=V75Yn3Yon2&noteId=6yZykdogcL) localizes the collapse. In block zero, value projection relative error is similar across the two OV variants, yet output-projection error reaches 831.61% with full replacement versus 39.59% with matched budget. The adapted alternative actually wins on output-only logit error. CD helps more broadly at other sites. The parent note for this reply is missing. Only the [authors](https://openreview.net/forum?id=V75Yn3Yon2&noteId=qTo4PXCC2Y) mention a revised rating.

[QVZa](https://openreview.net/forum?id=V75Yn3Yon2&noteId=5gkxfxmTko) catches the normalization change in Table 4(c) and Appendix A.9 (p. 20). [Matching detached scaling](https://openreview.net/forum?id=V75Yn3Yon2&noteId=S0hMuLvFTz) leaves the coupled run at 6.07% accuracy at epoch 100. Equal raw coefficients can have different effects inside AdamW. Detection and fine-tuning use simpler upstream rescaling. ModernLM’s full update including the SwiGLU proxy adds 1.36% step time.

## What survives

The [chair](https://openreview.net/forum?id=V75Yn3Yon2&noteId=oRD5Selu12) favors [acceptance](https://openreview.net/forum?id=V75Yn3Yon2&noteId=UGsDu9NO18) for pairing and allocation in these settings. Recovering the closest baseline turned a catastrophic gap into a comparison of which layers benefit. A general cause of outliers remains unproven.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [mUSi](https://openreview.net/forum?id=V75Yn3Yon2&noteId=D4ycQDMKyl) | 70 | substantive | Cross-checks the over-suppression explanation against TWEO and identifies a remaining gap after repeated replies. |
| [EekY](https://openreview.net/forum?id=V75Yn3Yon2&noteId=exI0rfOgKZ) | 70 | substantive | Supplies two more direct precedents and separates a product penalty from decoupling. |
| [QVZa](https://openreview.net/forum?id=V75Yn3Yon2&noteId=5gkxfxmTko) | 70 | substantive | Locates the normalization change across the table and appendix and asks for a matched run. |

<!-- checked pages=1-20 reviews=all discussion=all -->
