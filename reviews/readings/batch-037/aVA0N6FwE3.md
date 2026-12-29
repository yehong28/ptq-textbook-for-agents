# ParaSketchFM — Joint Continuous–Discrete Flow Matching for Parametric CAD Sketch Generation

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 1 author reply and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=aVA0N6FwE3#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=aVA0N6FwE3) · [Chair](https://openreview.net/forum?id=aVA0N6FwE3&noteId=JQu7Mpt2cu) · [Reject](https://openreview.net/forum?id=aVA0N6FwE3&noteId=XTkiJYCsPs)

## Does the fix repair a general problem or one sampler?

ParaSketchFM generates an unordered set of up to 16 CAD primitives, including construction flags but no constraints. A shared Transformer gradually reveals categorical fields while moving continuous geometry from noise toward clean coordinates. Each type has its own coordinate block. The sampler weights each block by the predicted probability of that type, then uses only the chosen block at decoding (pp. 4–6). A one-sided loss discourages predicted anchor pairs from getting too close. It leaves excessive distances unpenalized.

The strongest result is a reversal. Without the extra loss, joint flow matching loses to the all-continuous version by 23.99 versus 8.18 FID, where lower is better. With coefficient 0.001 it wins by 5.22 versus 8.30. At 0.01 the rate of near-point outputs drops further from 0.49% to 0.10%, yet joint FID deteriorates to 12.58 (Table A2, p. 18). Removing more obvious failures can worsen the overall distribution.

## The missing cells in the comparison

[nb7L](https://openreview.net/forum?id=aVA0N6FwE3&noteId=54hc2eBrcV) asks whether SketchDNN’s normalization alone would prevent contraction in the unregularized joint model. [TzgE](https://openreview.net/forum?id=aVA0N6FwE3&noteId=mEpF6Q2RZo) independently asks for gates crossed with regularization to distinguish a general joint-generation issue from a local repair. Table 3 compares gates on a single regularized checkpoint. Its ablations without gating or terminal denoising also retain an input projection omitted by default. Table A2 varies the loss with one sampler. Neither table supplies the missing interaction.

There is a concrete reason to suspect an interaction. Equation 7 correctly decomposes the mean of a zero-padded block into type probability times conditional mean. But training divides each sketch loss by its active coordinate count. Even before adding the pair penalty, the unrestricted optimum is a reweighted conditional mean. Appendix A, Eqs. 12–13, explicitly derives the discrepancy. A plausible gate can still have a type-dependent scale error.

nb7L also asks why flows beat diffusion, whether small differences in type frequencies are robust, and whether generation can be controlled. The continuous version matches type frequencies slightly better while losing on FID (Table 2). One generation seed in Table A2 cannot establish stability. The reviewer records continued weak support after rebuttal.

## What is the output good for?

[asBd](https://openreview.net/forum?id=aVA0N6FwE3&noteId=EpF5aW68XG) recognizes the common evaluation but questions the contribution beyond SketchDNN, fixed capacity and usability. Empty slots do allow varying counts. Recovering the structure of a target shape is a different task. TzgE’s suggestion to count disconnected endpoints and degenerate primitives would directly test usefulness within the stated scope. Also keep the 19.2× timing gain relative to the retrained 1,999-call diffusion sampler. UniSketch’s port discards unsupported commands and keeps a degenerate constraint target (pp. 15–18).

The [chair](https://openreview.net/forum?id=aVA0N6FwE3&noteId=JQu7Mpt2cu) credits the rebuttal but cites novelty and comparisons in rejecting. Only an [author reminder](https://openreview.net/forum?id=aVA0N6FwE3&noteId=YSzCoi5r4T) survives in the two local note sources. The missing interactions may have been addressed later. Page 10 discloses author AI help with literature discovery, typesetting, condensation and code.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [asBd](https://openreview.net/forum?id=aVA0N6FwE3&noteId=EpF5aW68XG) | 60 | mixed | Separates distribution matching from CAD usability. Recovering a specified shape would broaden the stated unconditional task. |
| [nb7L](https://openreview.net/forum?id=aVA0N6FwE3&noteId=54hc2eBrcV) | 70 | substantive | Targets the specific missing normalized-sampler comparison on the unregularized model and records a post-rebuttal position. The experiments in that exchange are unavailable. |
| [TzgE](https://openreview.net/forum?id=aVA0N6FwE3&noteId=mEpF6Q2RZo) | 60 | substantive | Asks whether the gate creates the problem the loss repairs and names two geometric failure modes. The suggested interaction is still a hypothesis. |

<!-- checked pages=1-19 reviews=all discussion=all -->
