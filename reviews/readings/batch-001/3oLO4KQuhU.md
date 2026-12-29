# UniQ — Modality-Aware Post-Training Quantization for Unified Multimodal Models

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision only. No author replies or reviewer follow-ups are archived. OCR is particularly degraded around Eqs. 7–10 and figures on pp. 2 and 6

[Manuscript](https://openreview.net/pdf?id=3oLO4KQuhU#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=3oLO4KQuhU) · [Chair](https://openreview.net/forum?id=3oLO4KQuhU&noteId=M91CcAP1fE) · [Reject](https://openreview.net/forum?id=3oLO4KQuhU&noteId=iKogZ2f6GC)

## A second architecture can weaken one explanation while strengthening another

BAGEL routes visual understanding tokens and text through a base path. During image generation, prompt text still uses that base path while latent tokens use separate weights. A calibration collection can include examples of both tasks yet give a particular module statistics that misrepresent its traffic. UniQ records only the tokens that visit each module, profiles precision sensitivity separately for each layer and pathway, and chooses sparse within-group rotations by token type. Rotation followed by its inverse preserves the original vector before rounding. The question is how much rounding error changes and what implementing the inverse costs (§3, pp. 4–7).

BAGEL’s reported W3A4 advantage over SVDQuant is large on both MME (2159 against 1570) and GenEval (74.89 against 63.28, Tables 1–2, pp. 7–8). Appendix F (p. 17) extends the result to Janus-Pro and Emu3. A fully shared weight now gets one precision from an aggregate sensitivity measure. On Emu3, the W3A4 GenEval margin is still 11.48 points. This is evidence for portability of the combined procedure. It also makes it harder to explain the original advantage through the ability to assign **separate** precisions to two task pathways.

## Three distinct checks

- [7uD5](https://openreview.net/forum?id=3oLO4KQuhU&noteId=GHAHolEVaz) wanted to distinguish new principles from adapting existing modality-aware PTQ, with stronger baselines, matched data and calibration costs, a scale study, broader tasks and a reproducible assignment rule. Appendix G (pp. 17–18) specifies two images and 32 prompts disjoint from GenEval test prompts. Appendix A says 16 images. It also matters whether the sensitivity is task-score loss (Eq. 6), weighted reconstruction (Fig. 5), or the unspecified perturbation ordering in Appendix G. The final bit map is absent.
- [gdMh](https://openreview.net/forum?id=3oLO4KQuhU&noteId=2r9C1SuLw1) asked how token-specific inverse rotations reach the actual matrix multiply, whether a mixed average and uniform W3 cost the same, which modules stay in high precision and how to reconcile the displayed activation profiles with sparse rotations. A useful independent check reproduces the reviewer’s Table 5 discrepancy (p. 14). Weighting Culture by .40 and each remaining category by .12 gives .4020 for UniQ W3A4 after converting percentages to fractions. The paper reports .420. This checks a proposed aggregation rule, without settling the official score.
- [ukKi](https://openreview.net/forum?id=3oLO4KQuhU&noteId=Z5JBqcKMG7) regarded the results favorably but asked whether small wins exceed benchmark noise, what the rotations cost and which hardware and resolutions support 2.9×. Appendix G gives a maximum of three pairs per group, seven initial angles, 200 refinement steps and three batch-one timing repetitions. Timing repeats cannot establish accuracy variation. It gives weight and activation group sizes of 64 and 32, where Appendix B says group size 64 across methods. Absolute latency and GPU remain missing.

## Transfer

The [chair](https://openreview.net/forum?id=3oLO4KQuhU&noteId=M91CcAP1fE) asked for matched storage, calibration and deployed numerics. Table 4 (p. 9) actually includes all component combinations, beyond the single-component comparisons described by gdMh. Adding rotation to both weight interventions lifts GenEval from 65.17 to 74.89. The missing control is **the same rotation search shared across token types**. Run it under the same packed size and compare timed outputs from the same kernel. Also correct the introductory loss calculation. The drop from 2378 to 227 is about 90.5%, despite the 62.5% stated on p. 2.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [7uD5](https://openreview.net/forum?id=3oLO4KQuhU&noteId=GHAHolEVaz) | 60 | substantive | Questions whether modality adaptation changes the method once calibration data and cost are matched. Much of the rest is a general scope request. |
| [gdMh](https://openreview.net/forum?id=3oLO4KQuhU&noteId=2r9C1SuLw1) | 70 | substantive | Traces token-dependent inverse rotations into the multiply and checks whether average precision buys equal storage. Both affect feasibility. |
| [ukKi](https://openreview.net/forum?id=3oLO4KQuhU&noteId=Z5JBqcKMG7) | 60 | substantive | Relates small margins to benchmark noise and the advertised speedup to hardware and resolution. No direct timing check. |

<!-- checked pages=1-19 reviews=all discussion=all -->
