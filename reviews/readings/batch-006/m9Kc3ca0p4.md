# SpecSpin — Spectral Truncation and Rotation for 4-bit Zero-Shot Time-Series Foundation Models

Coverage | Paper: pp. 1–18, all extracted text including references and appendices. Appendix E is discussed in the replies and absent from this PDF | Reviews: 3/3 | Discussion: 8/8 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · m9Kc3ca0p4](https://openreview.net/pdf?id=m9Kc3ca0p4) · [Reject](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=k9zSFcEFhS)

## Why a better forecast can weaken a quantization claim

[§§2.2–2.6](https://openreview.net/pdf?id=m9Kc3ca0p4#page=3) propose two different uses of the discrete cosine transform. Across time, remove high frequencies from pre-softmax scores, which concentrate substantial energy at low frequencies even after centering. Across features, keep high-energy columns wherever they occur, rotate in that subspace, then use NF4. These operations have different interpretations. The rotation preserves the retained projection before rounding. Truncation and filtering can change a full-precision model. [Proposition 1](https://openreview.net/pdf?id=m9Kc3ca0p4#page=5) bounds output change from a row residual. It gives no ordering between forecasts or guarantee of improved autoregressive stability.

[Table 1](https://openreview.net/pdf?id=m9Kc3ca0p4#page=6) reports lower average MSE than BF16 for all three main backbones. But [Table 6](https://openreview.net/pdf?id=m9Kc3ca0p4#page=16) already shows lower mean error without the temporal filter on all three Chronos ablation datasets, and little dependence on spin. [Table 5](https://openreview.net/pdf?id=m9Kc3ca0p4#page=15) includes a fourth architecture, TimesFM, where the complete method trails filtering alone on uniform four-bit weights and both trail BF16.

## The three reviews identify three different counterfactuals

- [cQ4f](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=FN08RbRYsV) judged Moirai promising and questioned whether TimeMoE would survive removal of Exchange. The [authors confirm](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=v5stqhaVC6) a reversal from 5.5% lower MSE to 5.8% higher than BF16. Exchange alone benefited from a dataset-specific filter retaining 40% versus a backbone default of 99%. With the fixed setting across all six, error rises 1.1% versus BF16 while calibrated AWQ lowers it 4%. The review also correctly identified the baseline named AWQ as groupwise rounding. The new experiments match quantized layers, although the claim about including routers conflicts with [Appendix B.1](https://openreview.net/pdf?id=m9Kc3ca0p4#page=13) for the original setup. Preserve these as separate comparisons.
- [mowC](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=ytMhYwaZTy) asked for plain NF4, truncation in BF16, spin under harsher rounding, fixed settings and actual deployment. The [matched grid](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=1SK9nUzFiv) and [full-precision intervention](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=rYosuAZbn9) change the interpretation. For Moirai, NF4 alone gives −5.1% versus BF16 and adding truncation gives −6.6%, while truncating BF16 gives −0.2%. The estimated extra gain specific to quantization is 1.3 percentage points. On Chronos the corresponding effects are −1.0 point on NF4 and −1.2 on BF16. A useful regularizer could explain that result. [Three-bit data](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=JEhbLSIuM9) show spin reducing TimeMoE’s short-horizon excess error from 24.4% to 15.0% in isolation, yet worsening it from 20.6% to 21.6% after truncation and filtering.
- [RfKx](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=D7qFef50Mn) sought stronger PTQ, uncertainty, an actual role for spin, unseen-domain defaults, an edge-device use case and a sounder explanation of compounding. [Shared implementations](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=KSzSw7LlyG) add calibrated AWQ, GPTQ and rotated variants. [Five seeds and paired blocks over overlapping windows](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=SHfaiRx1Xl) put the full method’s relative difference from NF4 at −1.5% on Chronos with interval [−2.8, −0.4], versus −0.1% on Moirai [−1.0, +0.3]. The latter leaves uncertainty despite a promising truncation-only result. [Fixed defaults](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=0hC6TlhFBO) still used some evaluation datasets for selection. The authors narrow compounding to motivation.

## What the stronger experiment invalidated

The [real kernel measurements](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=rYosuAZbn9) distinguish packed memory from the [analytical bit operations](https://openreview.net/pdf?id=m9Kc3ca0p4#page=8). At horizon 96, TimeMoE peak memory is 1291 MB for BF16, 610 for NF4 and 1037 for the full recipe. The last ratio against BF16 is about 1.24×, below the stated 1.5× minimum. Indicative shared-GPU latency goes from 85 to 187 to 359 ms. Chronos and Moirai use FP32 references in this test. The [chair](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=GSzcpK7X9f) credited the work but judged the whole package unnecessary given simpler winners, instability across models and cost.

For each proposed repair, first estimate its effect on the clean model, then the incremental effect on rounded weights under the same grid. Report that interaction with paired uncertainty and leave-one-domain-out means. Select the smallest useful subset on development data and freeze it before evaluating fresh domains. The tested subsets already provide a better scientific lead than the original three-stage claim.

Additional thread records · [Authors 11](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=zoIHD4E2tt)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [RfKx](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=D7qFef50Mn) | 60 | substantive | Requests evidence for the spin component and deployment defaults. General baseline requests give weaker process evidence. |
| [cQ4f](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=FN08RbRYsV) | 80 | substantive | Recalculates the result without Exchange before asking the authors to check it. Their confirmation changes the direction of the claim. |
| [mowC](https://openreview.net/forum?id=m9Kc3ca0p4&noteId=ytMhYwaZTy) | 70 | substantive | Designs the plain NF4 and BF16 truncation comparisons to isolate format choice and a benefit independent of quantization. |

<!-- checked pages=1-18 reviews=all discussion=all -->
